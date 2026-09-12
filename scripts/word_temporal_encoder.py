#!/usr/bin/env python3
"""Frozen EEGNet + sentence-position Transformer → per-word 768-d BERT space.

First-pass epochs (possibly several per textual word) go through EEGNet, then
equal-mean pool by sentence word_index. Learned positional embeddings use that
textual index, not cache-slot or scanpath order. No sentence pooling.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from eegnet import EEGNetWordEncoder, per_trial_zscore
from global_text_split import Recording
from node_features import N_ELECTRODES
from train_eegnet_probe import extract_eegnet_state_dict
from word_locked_epochs import EEG_LEN

BERT_DIM = 768
LOGIT_SCALE_MAX = 100.0


def _npz_str(value) -> str:
    if isinstance(value, np.ndarray):
        return str(value.item())
    return str(value)


def _npz_str_list(value) -> list[str]:
    arr = np.asarray(value)
    if arr.ndim == 0:
        return [_npz_str(arr)]
    return [str(item) for item in arr.tolist()]


def pool_first_pass_by_word_index(
    word_emb: torch.Tensor,
    word_indices: torch.Tensor,
    epoch_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Equal-mean EEGNet embeddings that share a textual word_index.

    Args:
        word_emb: (B, N, D) first-pass epoch embeddings
        word_indices: (B, N) sentence positions; padded slots ignored by mask
        epoch_mask: (B, N) True for real first-pass epochs

    Returns:
        pooled: (B, T_max, D)
        positions: (B, T_max) textual word_index
        word_mask: (B, T_max) True for real words
    """
    batch, _n_epochs, dim = word_emb.shape
    pooled_rows: list[torch.Tensor] = []
    pos_rows: list[torch.Tensor] = []
    for row in range(batch):
        valid = epoch_mask[row]
        idx = word_indices[row][valid]
        emb = word_emb[row][valid]
        if idx.numel() == 0:
            pooled_rows.append(word_emb.new_zeros(0, dim))
            pos_rows.append(word_indices.new_zeros(0))
            continue
        uniq, inverse = torch.unique(idx, sorted=True, return_inverse=True)
        pooled = torch.zeros(uniq.size(0), dim, device=word_emb.device, dtype=word_emb.dtype)
        counts = torch.zeros(uniq.size(0), 1, device=word_emb.device, dtype=word_emb.dtype)
        pooled.index_add_(0, inverse, emb)
        counts.index_add_(
            0,
            inverse,
            torch.ones(inverse.size(0), 1, device=word_emb.device, dtype=word_emb.dtype),
        )
        pooled_rows.append(pooled / counts.clamp(min=1.0))
        pos_rows.append(uniq)

    t_max = max((row.size(0) for row in pooled_rows), default=0)
    pooled = word_emb.new_zeros(batch, t_max, dim)
    positions = word_indices.new_zeros(batch, t_max)
    word_mask = torch.zeros(batch, t_max, dtype=torch.bool, device=word_emb.device)
    for row, (tokens, pos) in enumerate(zip(pooled_rows, pos_rows, strict=True)):
        n_words = tokens.size(0)
        if n_words == 0:
            continue
        pooled[row, :n_words] = tokens
        positions[row, :n_words] = pos
        word_mask[row, :n_words] = True
    return pooled, positions, word_mask


def shift_valid_tokens(pooled: torch.Tensor, word_mask: torch.Tensor, shift: int) -> torch.Tensor:
    """Circularly roll valid tokens in each row. Padding and positions stay put."""
    if shift == 0:
        return pooled
    out = pooled.clone()
    for row in range(pooled.size(0)):
        keep = word_mask[row]
        n_words = int(keep.sum().item())
        if n_words < 2:
            continue
        tokens = pooled[row, keep]
        out[row, keep] = torch.roll(tokens, shifts=int(shift), dims=0)
    return out


def crop_or_pad_tokens(tokens: torch.Tensor, n_query: int) -> torch.Tensor:
    """Crop or zero-pad a (T, D) token stack to n_query rows."""
    t = int(tokens.size(0))
    if t == n_query:
        return tokens
    if t > n_query:
        return tokens[:n_query]
    pad = tokens.new_zeros(n_query - t, tokens.size(-1))
    return torch.cat([tokens, pad], dim=0)


class WordTemporalEncoder(nn.Module):
    """EEGNet → first-pass mean pool → 128→256 → pos + 1-layer Transformer → 768."""

    def __init__(
        self,
        embed_dim: int = 128,
        d_model: int = 256,
        bert_dim: int = BERT_DIM,
        num_layers: int = 1,
        num_heads: int = 4,
        ffn_dim: int = 1024,
        dropout: float = 0.1,
        eegnet_dropout: float = 0.25,
        max_seq_len: int = 256,
        per_trial_norm: bool = True,
        subject_zscore: bool = True,
        logit_scale_init: float = 0.07,
        use_pos: bool = True,
        use_transformer: bool = True,
        zero_eeg_tokens: bool = False,
        learned_blank: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.d_model = d_model
        self.bert_dim = bert_dim
        self.max_seq_len = max_seq_len
        self.per_trial_norm = per_trial_norm
        self.subject_zscore = subject_zscore
        self.use_pos = bool(use_pos)
        self.use_transformer = bool(use_transformer)
        self.zero_eeg_tokens = bool(zero_eeg_tokens)
        self.learned_blank = bool(learned_blank) and self.zero_eeg_tokens
        self.eegnet = EEGNetWordEncoder(
            embed_dim=embed_dim, dropout=eegnet_dropout, normalize=False
        )
        self.in_proj = nn.Linear(embed_dim, d_model)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.temporal = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.bert_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, bert_dim),
        )
        init = float(np.log(1.0 / logit_scale_init))
        self.logit_scale = nn.Parameter(torch.tensor(init, dtype=torch.float32))
        self._subject_ids: list[str] = []
        self._eegnet_frozen = True
        self._eegnet_last_block_only = False
        self.register_buffer("subject_mean", torch.zeros(1, embed_dim), persistent=True)
        self.register_buffer("subject_std", torch.ones(1, embed_dim), persistent=True)
        if self.zero_eeg_tokens and self.learned_blank:
            self.blank = nn.Parameter(torch.zeros(embed_dim))
        else:
            self.register_parameter("blank", None)

    def load_eegnet_probe(self, checkpoint_path: str | Path) -> None:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = extract_eegnet_state_dict(payload)
        self.eegnet.load_state_dict(state)

    def load_trained_state(
        self,
        state: dict,
        subject_ids: list[str] | None = None,
    ) -> None:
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

    def encode_epochs(
        self,
        eeg: torch.Tensor,
        epoch_lengths: torch.Tensor,
    ) -> torch.Tensor:
        batch, n_max, n_ch, n_t = eeg.shape
        flat = eeg.reshape(batch * n_max, n_ch, n_t)
        if self.per_trial_norm:
            flat = per_trial_zscore(flat)
        word_emb = self.eegnet(flat).reshape(batch, n_max, -1)
        epoch_mask = torch.arange(n_max, device=eeg.device).unsqueeze(0) < epoch_lengths.unsqueeze(1)
        return word_emb * epoch_mask.unsqueeze(-1).to(dtype=word_emb.dtype)

    def encode_pooled_words(
        self,
        eeg: torch.Tensor,
        epoch_lengths: torch.Tensor,
        word_indices: torch.Tensor,
        subject_ids: list[str],
        apply_subject_zscore: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_max = int(word_indices.size(1))
        epoch_mask = torch.arange(n_max, device=word_indices.device).unsqueeze(0) < epoch_lengths.unsqueeze(1)
        if self.zero_eeg_tokens:
            dummy = torch.zeros(
                word_indices.size(0),
                n_max,
                self.embed_dim,
                device=word_indices.device,
                dtype=self.in_proj.weight.dtype,
            )
            dummy = dummy * epoch_mask.unsqueeze(-1).to(dtype=dummy.dtype)
            pooled, positions, word_mask = pool_first_pass_by_word_index(
                dummy, word_indices, epoch_mask
            )
            if self.blank is not None:
                pooled = self.blank.view(1, 1, -1).expand_as(pooled)
            pooled = pooled * word_mask.unsqueeze(-1).to(dtype=pooled.dtype)
            return pooled, positions, word_mask
        word_emb = self.encode_epochs(eeg, epoch_lengths)
        pooled, positions, word_mask = pool_first_pass_by_word_index(
            word_emb, word_indices, epoch_mask
        )
        if apply_subject_zscore is None:
            apply_subject_zscore = self.subject_zscore
        if apply_subject_zscore:
            pooled = self._apply_subject_zscore(pooled, subject_ids)
            pooled = pooled * word_mask.unsqueeze(-1).to(dtype=pooled.dtype)
        return pooled, positions, word_mask

    def decode_from_pooled(
        self,
        pooled: torch.Tensor,
        positions: torch.Tensor,
        word_mask: torch.Tensor,
        *,
        use_pos: bool | None = None,
        use_transformer: bool | None = None,
        shift_tokens: int = 0,
    ) -> torch.Tensor:
        hidden = self.decode_hidden_from_pooled(
            pooled,
            positions,
            word_mask,
            use_pos=use_pos,
            use_transformer=use_transformer,
            shift_tokens=shift_tokens,
        )
        tokens = F.normalize(self.bert_head(hidden), p=2, dim=-1)
        return tokens * word_mask.unsqueeze(-1).to(dtype=tokens.dtype)

    def decode_hidden_from_pooled(
        self,
        pooled: torch.Tensor,
        positions: torch.Tensor,
        word_mask: torch.Tensor,
        *,
        use_pos: bool | None = None,
        use_transformer: bool | None = None,
        shift_tokens: int = 0,
    ) -> torch.Tensor:
        """Return the 256-d representation immediately before ``bert_head``."""
        if use_pos is None:
            use_pos = self.use_pos
        if use_transformer is None:
            use_transformer = self.use_transformer
        if shift_tokens:
            pooled = shift_valid_tokens(pooled, word_mask, shift_tokens)
        projected = self.in_proj(pooled)
        if use_pos:
            pos_ids = positions.clamp(min=0, max=self.max_seq_len - 1)
            hidden = projected + self.pos_embedding(pos_ids)
        else:
            hidden = projected
        padding_mask = ~word_mask
        if use_transformer and bool(word_mask.any()):
            hidden = self.temporal(hidden, src_key_padding_mask=padding_mask)
        return hidden * word_mask.unsqueeze(-1).to(dtype=hidden.dtype)

    def forward(
        self,
        eeg: torch.Tensor,
        epoch_lengths: torch.Tensor,
        word_indices: torch.Tensor,
        subject_ids: list[str],
        *,
        use_pos: bool | None = None,
        use_transformer: bool | None = None,
        shift_tokens: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled, positions, word_mask = self.encode_pooled_words(
            eeg, epoch_lengths, word_indices, subject_ids
        )
        tokens = self.decode_from_pooled(
            pooled,
            positions,
            word_mask,
            use_pos=use_pos,
            use_transformer=use_transformer,
            shift_tokens=shift_tokens,
        )
        return tokens, positions, word_mask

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
            collate_fn=collate_first_pass_batch,
            num_workers=0,
        )
        sums: dict[str, torch.Tensor] = {}
        sqs: dict[str, torch.Tensor] = {}
        counts: dict[str, int] = {}
        for batch in loader:
            pooled, _positions, word_mask = self.encode_pooled_words(
                batch["eeg"].to(device),
                batch["epoch_lengths"].to(device),
                batch["word_indices"].to(device),
                batch["subject_ids"],
                apply_subject_zscore=False,
            )
            for row, subject_id in enumerate(batch["subject_ids"]):
                keep = word_mask[row]
                if not bool(keep.any()):
                    continue
                tokens = pooled[row][keep]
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


class FirstPassEegDataset(Dataset):
    """First-pass word-locked EEG with canonical split texts and sentence positions."""

    def __init__(self, recordings: list[Recording], preload: bool = False):
        self.recordings = recordings
        self._cache: list[dict] | None = None
        if preload:
            self._cache = [self._read(i) for i in range(len(recordings))]

    def __len__(self) -> int:
        return len(self.recordings)

    def _read(self, index: int) -> dict:
        rec = self.recordings[index]
        payload = np.load(rec.path, allow_pickle=False)
        if "all_word_texts" not in payload.files or "word_indices" not in payload.files:
            raise ValueError(
                f"{rec.path} is not a first-pass cache (missing all_word_texts/word_indices)."
            )
        eeg = payload["eeg"].astype(np.float32)
        if eeg.ndim != 3 or eeg.shape[1] != N_ELECTRODES or eeg.shape[2] != EEG_LEN:
            raise ValueError(f"Unexpected eeg shape in {rec.path}: {eeg.shape}")
        return {
            "eeg": eeg,
            "epoch_length": int(eeg.shape[0]),
            "word_indices": payload["word_indices"].astype(np.int64),
            "all_word_texts": _npz_str_list(payload["all_word_texts"]),
            "subject_id": rec.subject_id,
            "sentence_index": rec.sentence_index,
            "sentence_text": rec.text,
            "dataset": rec.dataset,
        }

    def __getitem__(self, index: int) -> dict:
        if self._cache is not None:
            return self._cache[index]
        return self._read(index)


def collate_first_pass_batch(samples: list[dict]) -> dict:
    batch_size = len(samples)
    epoch_lengths = torch.tensor([s["epoch_length"] for s in samples], dtype=torch.long)
    n_max = int(epoch_lengths.max().item())
    eeg = torch.zeros(batch_size, n_max, N_ELECTRODES, EEG_LEN, dtype=torch.float32)
    word_indices = torch.full((batch_size, n_max), -1, dtype=torch.long)
    for i, sample in enumerate(samples):
        n_epochs = sample["epoch_length"]
        eeg[i, :n_epochs] = torch.from_numpy(sample["eeg"])
        word_indices[i, :n_epochs] = torch.from_numpy(np.asarray(sample["word_indices"]))
    return {
        "eeg": eeg,
        "epoch_lengths": epoch_lengths,
        "word_indices": word_indices,
        "all_word_texts": [s["all_word_texts"] for s in samples],
        "sentence_index": torch.tensor(
            [s["sentence_index"] for s in samples], dtype=torch.long
        ),
        "subject_ids": [s["subject_id"] for s in samples],
        "sentence_texts": [s["sentence_text"] for s in samples],
        "datasets": [s.get("dataset", "") for s in samples],
    }


def _self_check() -> None:
    torch.manual_seed(0)
    emb = torch.tensor(
        [
            [[1.0, 0.0], [3.0, 0.0], [5.0, 0.0], [0.0, 0.0]],
            [[2.0, 2.0], [4.0, 4.0], [0.0, 0.0], [0.0, 0.0]],
        ]
    )
    indices = torch.tensor([[0, 0, 4, -1], [2, 5, -1, -1]])
    mask = torch.tensor(
        [[True, True, True, False], [True, True, False, False]]
    )
    pooled, positions, word_mask = pool_first_pass_by_word_index(emb, indices, mask)
    assert tuple(pooled.shape) == (2, 2, 2)
    assert torch.allclose(pooled[0, 0], torch.tensor([2.0, 0.0]))
    assert torch.allclose(pooled[0, 1], torch.tensor([5.0, 0.0]))
    assert torch.equal(positions[0, :2], torch.tensor([0, 4]))
    assert torch.equal(word_mask[0], torch.tensor([True, True]))
    assert torch.equal(positions[1, :2], torch.tensor([2, 5]))

    model = WordTemporalEncoder(subject_zscore=False)
    eeg = torch.randn(2, 4, N_ELECTRODES, EEG_LEN)
    epoch_lengths = torch.tensor([4, 3])
    word_idx = torch.tensor([[0, 0, 2, 5], [1, 3, 7, -1]])
    tokens, pos, wmask = model(eeg, epoch_lengths, word_idx, ["YAC", "YAC"])
    assert tokens.shape[-1] == BERT_DIM
    assert bool(wmask[0].sum() == 3)
    assert bool(wmask[1].sum() == 3)
    assert torch.equal(pos[0, :3], torch.tensor([0, 2, 5]))
    shifted = shift_valid_tokens(tokens, wmask, 1)
    assert torch.allclose(shifted[0, 0], tokens[0, 2])
    assert torch.allclose(shifted[0, 1], tokens[0, 0])
    assert torch.allclose(shifted[0, 2], tokens[0, 1])
    tokens_nopos, _, _ = model(
        eeg, epoch_lengths, word_idx, ["YAC", "YAC"], use_pos=False
    )
    assert tokens_nopos.shape == tokens.shape
    tokens_mlp, _, _ = model(
        eeg, epoch_lengths, word_idx, ["YAC", "YAC"], use_transformer=False
    )
    assert tokens_mlp.shape == tokens.shape
    blank_model = WordTemporalEncoder(subject_zscore=False, zero_eeg_tokens=True)
    blank_tokens, blank_pos, blank_mask = blank_model(
        eeg, epoch_lengths, word_idx, ["YAC", "YAC"]
    )
    assert blank_tokens.shape == tokens.shape
    assert torch.equal(blank_pos[0, :3], torch.tensor([0, 2, 5]))
    assert bool(blank_mask[0].sum() == 3)
    zero_model = WordTemporalEncoder(
        subject_zscore=False, zero_eeg_tokens=True, learned_blank=False
    )
    zero_tokens, zero_pos, zero_mask = zero_model(
        eeg, epoch_lengths, word_idx, ["YAC", "YAC"]
    )
    assert zero_tokens.shape == tokens.shape
    assert torch.equal(zero_pos[0, :3], torch.tensor([0, 2, 5]))
    assert bool(zero_mask[0].sum() == 3)
    assert zero_model.blank is None
    zero_pooled, _, _ = zero_model.encode_pooled_words(
        eeg, epoch_lengths, word_idx, ["YAC", "YAC"]
    )
    assert torch.allclose(zero_pooled, torch.zeros_like(zero_pooled))
    print(
        f"WordTemporalEncoder ok | tokens {tuple(tokens.shape)} | "
        f"params={sum(p.numel() for p in model.parameters()):,}"
    )


if __name__ == "__main__":
    _self_check()
