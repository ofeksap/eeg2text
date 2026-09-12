#!/usr/bin/env python3
"""Frozen EEGNet + two CLIP heads (BERT-L12 768-d, GloVe 300-d).

z = mean-pool(subject-z-scored EEGNet word tokens). EEGNet stays frozen.
Do not construct GAT / Temporal Transformer / Q-Former.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from eegnet import EEGNetWordEncoder, per_trial_zscore
from global_text_split import Recording, as_dataset_tuples
from train_eegnet_probe import WordLockedEegDataset, collate_eeg_batch, extract_eegnet_state_dict

BERT_DIM = 768
GLOVE_DIM = 300
W_GRID = (1.0, 0.75, 0.5, 0.25, 0.0)
LOGIT_SCALE_MAX = 100.0


def mlp_projector(in_dim: int, hidden: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, out_dim),
    )


class DualHeadClipModel(nn.Module):
    """Frozen EEGNet trunk + BERT head + GloVe head + two temperatures."""

    def __init__(
        self,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        eegnet_dropout: float = 0.25,
        per_trial_norm: bool = True,
        subject_zscore: bool = True,
        logit_scale_init: float = 0.07,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.per_trial_norm = per_trial_norm
        self.subject_zscore = subject_zscore
        self.eegnet = EEGNetWordEncoder(
            embed_dim=embed_dim, dropout=eegnet_dropout, normalize=False
        )
        self.head_bert = mlp_projector(embed_dim, hidden_dim, BERT_DIM, dropout)
        self.head_glove = mlp_projector(embed_dim, hidden_dim, GLOVE_DIM, dropout)
        init = float(np.log(1.0 / logit_scale_init))
        self.logit_scale_bert = nn.Parameter(torch.tensor(init, dtype=torch.float32))
        self.logit_scale_glove = nn.Parameter(torch.tensor(init, dtype=torch.float32))
        self._subject_ids: list[str] = []
        self._eegnet_frozen = True
        self._eegnet_last_block_only = False
        self.register_buffer("subject_mean", torch.zeros(1, embed_dim), persistent=True)
        self.register_buffer("subject_std", torch.ones(1, embed_dim), persistent=True)

    def load_eegnet_probe(self, checkpoint_path: str | Path) -> None:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = extract_eegnet_state_dict(payload)
        self.eegnet.load_state_dict(state)

    def load_trained_state(
        self,
        state: dict,
        subject_ids: list[str] | None = None,
    ) -> None:
        """Load a DualHeadClip checkpoint, resizing subject-z buffers first.

        Training calls ``set_subject_stats`` (30 subjects here) before saving.
        A freshly constructed model still has placeholder ``[1, embed_dim]``
        buffers, so ``load_state_dict`` would raise a size mismatch.
        """
        mean = state.get("subject_mean")
        std = state.get("subject_std")
        if mean is not None and std is not None:
            device = self.subject_mean.device
            dtype = self.subject_mean.dtype
            self.register_buffer(
                "subject_mean",
                torch.zeros(
                    int(mean.shape[0]),
                    int(mean.shape[1]),
                    device=device,
                    dtype=dtype,
                ),
                persistent=True,
            )
            self.register_buffer(
                "subject_std",
                torch.ones(
                    int(std.shape[0]),
                    int(std.shape[1]),
                    device=device,
                    dtype=dtype,
                ),
                persistent=True,
            )
        self.load_state_dict(state)
        if subject_ids:
            self._subject_ids = [str(sid).upper() for sid in subject_ids]

    def freeze_eegnet(self) -> None:
        for parameter in self.eegnet.parameters():
            parameter.requires_grad = False
        self._eegnet_frozen = True
        self._eegnet_last_block_only = False
        self.eegnet.eval()

    def unfreeze_eegnet(
        self,
        freeze_batchnorm: bool = True,
        last_block_only: bool = False,
    ) -> None:
        """Train EEGNet conv/proj, or only the later separable block.

        Last block = ``conv_sep_depth`` + ``conv_sep_point`` (not ``proj``,
        not temporal/spatial convs). BatchNorm stays eval with frozen affine
        params either way.
        """
        self._eegnet_frozen = False
        self._eegnet_last_block_only = bool(last_block_only)
        last_roots = {"conv_sep_depth", "conv_sep_point"}
        for name, parameter in self.eegnet.named_parameters():
            root = name.split(".", 1)[0]
            if last_block_only:
                parameter.requires_grad = root in last_roots
            else:
                parameter.requires_grad = True
        if freeze_batchnorm:
            for module in self.eegnet.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
                    for parameter in module.parameters():
                        parameter.requires_grad = False

    def eegnet_trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.eegnet.parameters() if p.requires_grad]

    def train(self, mode: bool = True):
        super().train(mode)
        if self._eegnet_frozen:
            self.eegnet.eval()
        elif self._eegnet_last_block_only:
            self.eegnet.eval()
            if mode:
                self.eegnet.conv_sep_depth.train(True)
                self.eegnet.conv_sep_point.train(True)
                self.eegnet.drop2.train(True)
                self.eegnet.bn_sep.eval()
        elif mode:
            self.eegnet.train(True)
            for module in self.eegnet.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def set_subject_stats(self, stats: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
        if not stats:
            raise ValueError("Empty EEGNet subject stats.")
        norm = {sid.upper(): value for sid, value in stats.items()}
        ids = sorted(norm)
        mean = torch.stack([norm[sid][0].flatten()[: self.embed_dim] for sid in ids], dim=0)
        std = torch.stack([norm[sid][1].flatten()[: self.embed_dim] for sid in ids], dim=0)
        self._subject_ids = ids
        device = self.subject_mean.device
        dtype = self.subject_mean.dtype
        self.register_buffer(
            "subject_mean", mean.to(device=device, dtype=dtype), persistent=True
        )
        self.register_buffer(
            "subject_std",
            std.clamp_min(1e-6).to(device=device, dtype=dtype),
            persistent=True,
        )

    def _apply_subject_zscore(self, word_emb: torch.Tensor, subject_ids: list[str]) -> torch.Tensor:
        if not self.subject_zscore or not self._subject_ids:
            return word_emb
        id_to_row = {sid: i for i, sid in enumerate(self._subject_ids)}
        rows = []
        for sid in subject_ids:
            idx = id_to_row.get(sid.upper())
            if idx is None:
                rows.append(
                    (
                        torch.zeros(self.embed_dim, device=word_emb.device, dtype=word_emb.dtype),
                        torch.ones(self.embed_dim, device=word_emb.device, dtype=word_emb.dtype),
                    )
                )
            else:
                rows.append((self.subject_mean[idx], self.subject_std[idx]))
        subj_mean = torch.stack([r[0] for r in rows], dim=0).to(word_emb)
        subj_std = torch.stack([r[1] for r in rows], dim=0).to(word_emb)
        return (word_emb - subj_mean.unsqueeze(1)) / subj_std.unsqueeze(1)

    def encode_words(
        self,
        eeg: torch.Tensor,
        lengths: torch.Tensor,
        subject_ids: list[str],
        apply_subject_zscore: bool | None = None,
        gaussian_noise: float = 0.0,
        noise_seeds: list[int] | None = None,
    ) -> torch.Tensor:
        batch, t_max, n_ch, n_t = eeg.shape
        flat = eeg.reshape(batch * t_max, n_ch, n_t)
        if self.per_trial_norm:
            flat = per_trial_zscore(flat)
        if gaussian_noise > 0.0:
            valid = (
                torch.arange(t_max, device=eeg.device).unsqueeze(0) < lengths.unsqueeze(1)
            ).reshape(-1)
            noise = torch.zeros_like(flat)
            for i in range(batch):
                n = int(lengths[i].item())
                if n <= 0:
                    continue
                gen = torch.Generator(device=eeg.device)
                seed = 0 if noise_seeds is None else int(noise_seeds[i])
                gen.manual_seed(seed)
                sl = slice(i * t_max, i * t_max + n)
                noise[sl] = torch.randn(
                    n, n_ch, n_t, device=eeg.device, dtype=flat.dtype, generator=gen
                )
            flat = flat + gaussian_noise * noise * valid.unsqueeze(-1).unsqueeze(-1).to(
                dtype=flat.dtype
            )
        word_emb = self.eegnet(flat).reshape(batch, t_max, -1)
        if apply_subject_zscore is None:
            apply_subject_zscore = self.subject_zscore
        if apply_subject_zscore:
            word_emb = self._apply_subject_zscore(word_emb, subject_ids)
        mask = torch.arange(t_max, device=eeg.device).unsqueeze(0) < lengths.unsqueeze(1)
        return word_emb * mask.unsqueeze(-1).to(dtype=word_emb.dtype)

    def encode_z(
        self,
        eeg: torch.Tensor,
        lengths: torch.Tensor,
        subject_ids: list[str],
        apply_subject_zscore: bool | None = None,
        gaussian_noise: float = 0.0,
        noise_seeds: list[int] | None = None,
    ) -> torch.Tensor:
        word_emb = self.encode_words(
            eeg,
            lengths,
            subject_ids,
            apply_subject_zscore,
            gaussian_noise=gaussian_noise,
            noise_seeds=noise_seeds,
        )
        t_max = word_emb.size(1)
        mask = torch.arange(t_max, device=eeg.device).unsqueeze(0) < lengths.unsqueeze(1)
        denom = lengths.clamp(min=1).unsqueeze(1).to(dtype=word_emb.dtype)
        return (word_emb * mask.unsqueeze(-1).to(dtype=word_emb.dtype)).sum(dim=1) / denom

    def forward(
        self,
        eeg: torch.Tensor,
        lengths: torch.Tensor,
        subject_ids: list[str],
        gaussian_noise: float = 0.0,
        noise_seeds: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode_z(
            eeg,
            lengths,
            subject_ids,
            gaussian_noise=gaussian_noise,
            noise_seeds=noise_seeds,
        )
        h_bert = F.normalize(self.head_bert(z), p=2, dim=-1)
        h_glove = F.normalize(self.head_glove(z), p=2, dim=-1)
        return h_bert, h_glove

    @torch.no_grad()
    def fit_subject_stats(
        self,
        dataset: Dataset,
        *,
        batch_size: int = 8,
        device: torch.device | None = None,
    ) -> None:
        device = device or next(self.parameters()).device
        self.eegnet.eval()
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_tagged_batch,
            num_workers=0,
        )
        sums: dict[str, torch.Tensor] = {}
        sqs: dict[str, torch.Tensor] = {}
        counts: dict[str, int] = {}
        for batch in loader:
            eeg = batch["eeg"].to(device)
            lengths = batch["lengths"].to(device)
            word_emb = self.encode_words(
                eeg, lengths, batch["subject_ids"], apply_subject_zscore=False
            )
            for row, subject_id in enumerate(batch["subject_ids"]):
                n = int(lengths[row].item())
                if n <= 0:
                    continue
                tokens = word_emb[row, :n].reshape(-1, word_emb.size(-1))
                sid = subject_id.upper()
                if sid not in sums:
                    sums[sid] = tokens.sum(dim=0)
                    sqs[sid] = tokens.square().sum(dim=0)
                    counts[sid] = int(tokens.size(0))
                else:
                    sums[sid] = sums[sid] + tokens.sum(dim=0)
                    sqs[sid] = sqs[sid] + tokens.square().sum(dim=0)
                    counts[sid] += int(tokens.size(0))
        stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for sid, total in sums.items():
            n = max(counts[sid], 1)
            mean = total / n
            var = (sqs[sid] / n) - mean.square()
            std = var.clamp_min(0).sqrt().clamp_min(1e-6)
            stats[sid] = (mean.cpu(), std.cpu())
        self.set_subject_stats(stats)


class TaggedEegDataset(WordLockedEegDataset):
    """Word-locked EEG with canonical global-split text strings (incl. empty keys)."""

    def __init__(self, recordings: list[Recording], preload: bool = False):
        self._canonical_texts = [r.text for r in recordings]
        self._datasets = [r.dataset for r in recordings]
        super().__init__(as_dataset_tuples(recordings), preload=preload)

    def _read(self, index: int) -> dict:
        sample = super()._read(index)
        sample["sentence_text"] = self._canonical_texts[index]
        sample["dataset"] = self._datasets[index]
        return sample


def collate_tagged_batch(samples: list[dict]) -> dict:
    batch = collate_eeg_batch(samples)
    batch["datasets"] = [s.get("dataset", "") for s in samples]
    return batch


class GroupedTextBatchSampler(Sampler[list[int]]):
    """16 unique text strings × 2 views, resampled like Stage 5–8 CLIP."""

    def __init__(
        self,
        text_to_indices: dict[str, list[int]],
        n_texts: int = 16,
        n_views: int = 2,
        seed: int = 42,
        batches_per_epoch: int | None = None,
    ):
        if n_texts < 2:
            raise ValueError("n_texts must be >= 2.")
        if n_views < 1:
            raise ValueError("n_views must be >= 1.")
        self.usable = {
            text: idxs for text, idxs in text_to_indices.items() if len(idxs) >= n_views
        }
        if len(self.usable) < n_texts:
            raise ValueError(
                f"Need at least {n_texts} texts with {n_views} recordings; "
                f"found {len(self.usable)}."
            )
        self.n_texts = n_texts
        self.n_views = n_views
        self.rng = np.random.default_rng(seed)
        n_recordings = sum(len(idxs) for idxs in self.usable.values())
        self._len = batches_per_epoch or max(1, n_recordings // (n_texts * n_views))

    def __len__(self) -> int:
        return self._len

    def __iter__(self):
        keys = np.asarray(list(self.usable.keys()), dtype=object)
        for _ in range(self._len):
            chosen = self.rng.choice(keys, size=self.n_texts, replace=False)
            batch: list[int] = []
            for text in chosen.tolist():
                idxs = self.usable[str(text)]
                views = self.rng.choice(idxs, size=self.n_views, replace=False)
                batch.extend(int(i) for i in views)
            yield batch


def group_indices_by_text(records: list[Recording]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        grouped[rec.text].append(i)
    return grouped


def unique_text_targets(
    texts: list[str],
    bank: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    order: list[str] = []
    seen: dict[str, int] = {}
    for text in texts:
        if text not in seen:
            seen[text] = len(order)
            order.append(text)
        if text not in bank:
            raise RuntimeError(f"Missing text bank row for {text[:80]!r}")
    brain_to_text = torch.tensor(
        [seen[text] for text in texts], device=device, dtype=torch.long
    )
    unique_emb = torch.stack([bank[text].to(device) for text in order], dim=0)
    return unique_emb, brain_to_text


def l2_normalize_np(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)


def encode_input_text(canonical: str) -> str:
    if canonical.startswith("__empty__:"):
        return ""
    return canonical


@torch.no_grad()
def build_text_banks(
    texts: list[str],
    device: torch.device,
    batch_size: int = 16,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    from text_space_diagnostic import encode_bert_layers, encode_glove

    unique = sorted(set(texts))
    encode_inputs = [encode_input_text(t) for t in unique]
    print(f"Encoding BERT-L12 for {len(unique)} unique texts...")
    bert_mat = encode_bert_layers(encode_inputs, device, (12,), batch_size)[12]
    bert_mat = l2_normalize_np(np.asarray(bert_mat, dtype=np.float32))
    print(f"Encoding GloVe for {len(unique)} unique texts...")
    glove_mat = np.asarray(encode_glove(encode_inputs, device), dtype=np.float32)
    glove_mat = l2_normalize_np(glove_mat)
    if bert_mat.shape[1] != BERT_DIM:
        raise RuntimeError(f"BERT-L12 dim {bert_mat.shape[1]} != {BERT_DIM}")
    if glove_mat.shape[1] != GLOVE_DIM:
        raise RuntimeError(f"GloVe dim {glove_mat.shape[1]} != {GLOVE_DIM}")
    bert_bank = {
        text: torch.from_numpy(bert_mat[i]) for i, text in enumerate(unique)
    }
    glove_bank = {
        text: torch.from_numpy(glove_mat[i]) for i, text in enumerate(unique)
    }
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return bert_bank, glove_bank


def fused_retrieval_metrics(
    sim_bert: torch.Tensor,
    sim_glove: torch.Tensor,
    query_to_gallery: torch.Tensor,
    w: float,
    ks: tuple[int, ...] = (1, 5),
) -> dict[str, float]:
    """Rank from s = w s_B + (1-w) s_G. sim_* are (N, U) cosine matrices."""
    scores = float(w) * sim_bert + (1.0 - float(w)) * sim_glove
    n_query = scores.size(0)
    if n_query == 0:
        metrics = {f"top{k}": 0.0 for k in ks}
        metrics["mrr"] = 0.0
        metrics["n_queries"] = 0
        metrics["n_gallery"] = int(scores.size(1))
        metrics["chance_top1"] = float("nan")
        return metrics
    labels = query_to_gallery.to(device=scores.device, dtype=torch.long)
    order = scores.argsort(dim=1, descending=True)
    matches = order == labels.unsqueeze(1)
    ranks = matches.float().argmax(dim=1) + 1.0
    metrics = {f"top{k}": float((ranks <= float(k)).float().mean().item()) for k in ks}
    metrics["mrr"] = float((1.0 / ranks).mean().item())
    metrics["n_queries"] = int(n_query)
    metrics["n_gallery"] = int(scores.size(1))
    metrics["chance_top1"] = 1.0 / float(scores.size(1)) if scores.size(1) else float("nan")
    metrics["w"] = float(w)
    return metrics
