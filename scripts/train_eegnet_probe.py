#!/usr/bin/env python3
"""Train EEGNet on word-locked (105, 350) epochs, then probe + embed plots.

Default: EEG–EEG supervised contrastive on train sentence indices only
(two recordings per sentence in a batch). Primary gate is z-scored AUROC on
held-out (val+test) sentences.

With --semantic-kl: global mixture-KL. Same-sentence EMA bank prototype is
the strong positive; teacher geometry (--teacher mpnet or bert_l12) over all
train texts supplies weaker positives. With --listnet: ListNet KL of
full-bank teacher softmax vs EEG softmax (no identity mixture). Optional
--eegnet-init warm-starts from a probe checkpoint. Best checkpoint is Pareto
over held-out (rho_reliability, rho_semantic, z-AUROC) vs the same teacher.

Plots: per-subject PCA and t-SNE of sentence embeddings, colored by sentence_index.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from dataset import SampleKey, split_sample_keys
from eegnet import EEGNetWordEncoder, encode_word_locked_batch
from node_features import N_ELECTRODES
from probe_sentence_signal import gate_verdict, l2_normalize, pair_scores, subject_zscore
from word_locked_epochs import EEG_LEN


def _npz_str(value) -> str:
    if isinstance(value, np.ndarray):
        return str(value.item())
    return str(value)


class WordLockedEegDataset(Dataset):
    """Loads only ``eeg`` from word-locked caches (no GAT / bandpowers)."""

    def __init__(self, records: list[tuple[Path, str, int]], preload: bool = False):
        self.records = records
        self._cache: list[dict] | None = None
        if preload:
            self._cache = [
                self._read(i) for i in tqdm(range(len(records)), desc="preload eeg")
            ]

    def __len__(self) -> int:
        return len(self.records)

    def _read(self, index: int) -> dict:
        path, subject_id, sentence_index = self.records[index]
        payload = np.load(path, allow_pickle=False)
        eeg = payload["eeg"].astype(np.float32)
        if eeg.ndim != 3 or eeg.shape[1] != N_ELECTRODES or eeg.shape[2] != EEG_LEN:
            raise ValueError(f"Unexpected eeg shape in {path.name}: {eeg.shape}")
        sentence_text = ""
        if "sentence_text" in payload.files:
            sentence_text = _npz_str(payload["sentence_text"])
        return {
            "eeg": eeg,
            "length": int(eeg.shape[0]),
            "subject_id": subject_id,
            "sentence_index": int(sentence_index),
            "sentence_text": sentence_text,
        }

    def __getitem__(self, index: int) -> dict:
        if self._cache is not None:
            return self._cache[index]
        return self._read(index)


def index_cache(cache_dir: Path) -> list[tuple[Path, str, int]]:
    records: list[tuple[Path, str, int]] = []
    for path in sorted(cache_dir.glob("*.npz")):
        stem = path.stem
        subject_id, _, sent = stem.partition("_")
        records.append((path, subject_id.upper(), int(sent)))
    if not records:
        raise SystemExit(f"No .npz files in {cache_dir}")
    return records


def collate_eeg_batch(samples: list[dict]) -> dict:
    batch_size = len(samples)
    lengths = torch.tensor([s["length"] for s in samples], dtype=torch.long)
    t_max = int(lengths.max().item())
    eeg = torch.zeros(batch_size, t_max, N_ELECTRODES, EEG_LEN, dtype=torch.float32)
    for i, sample in enumerate(samples):
        seq = sample["length"]
        eeg[i, :seq] = torch.from_numpy(sample["eeg"])
    return {
        "eeg": eeg,
        "lengths": lengths,
        "sentence_index": torch.tensor(
            [s["sentence_index"] for s in samples], dtype=torch.long
        ),
        "subject_ids": [s["subject_id"] for s in samples],
        "sentence_texts": [s.get("sentence_text", "") for s in samples],
    }


class TwoViewSentenceSampler(Sampler[list[int]]):
    """Each batch: ``n_sentences`` texts × ``n_views`` recordings (need ≥2 subjects)."""

    def __init__(
        self,
        sentence_to_indices: dict[int, list[int]],
        n_sentences: int = 16,
        n_views: int = 2,
        seed: int = 42,
    ):
        self.usable = {
            sent: idxs
            for sent, idxs in sentence_to_indices.items()
            if len(idxs) >= n_views
        }
        if not self.usable:
            raise SystemExit("No sentence_index has enough recordings for two-view batches.")
        self.n_sentences = min(n_sentences, len(self.usable))
        self.n_views = n_views
        self.rng = np.random.default_rng(seed)
        self.epoch_sentences = list(self.usable.keys())

    def __len__(self) -> int:
        return max(1, len(self.usable) // self.n_sentences)

    def __iter__(self):
        sents = self.epoch_sentences[:]
        self.rng.shuffle(sents)
        for start in range(0, len(sents) - self.n_sentences + 1, self.n_sentences):
            batch: list[int] = []
            for sent in sents[start : start + self.n_sentences]:
                idxs = self.usable[sent]
                chosen = self.rng.choice(idxs, size=self.n_views, replace=False)
                batch.extend(int(i) for i in chosen)
            yield batch


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_scale_max: float = 100.0,
) -> torch.Tensor:
    """SupCon (Khosla et al.): positives = other rows with the same sentence_index."""
    scale = logit_scale.exp().clamp(max=logit_scale_max)
    sim = scale * (embeddings @ embeddings.T)
    batch_size = embeddings.size(0)
    eye = torch.eye(batch_size, device=embeddings.device, dtype=torch.bool)
    pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
    # logits: subtract max for stability
    sim = sim - sim.max(dim=1, keepdim=True).values.detach()
    exp_sim = torch.exp(sim).masked_fill(eye, 0.0)
    log_denom = torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)
    log_prob = sim - log_denom
    pos_count = pos.sum(dim=1)
    loss = -(log_prob.masked_fill(~pos, 0.0).sum(dim=1) / pos_count.clamp(min=1))
    valid = pos_count > 0
    if not bool(valid.any()):
        return embeddings.sum() * 0.0
    return loss[valid].mean()


def offdiag_softmax(sim: torch.Tensor, tau: float) -> torch.Tensor:
    """Row softmax over j ≠ i."""
    n = sim.size(0)
    logits = sim / tau
    eye = torch.eye(n, device=sim.device, dtype=torch.bool)
    return torch.softmax(logits.masked_fill(eye, float("-inf")), dim=-1)


def mean_row_entropy(prob: torch.Tensor) -> torch.Tensor:
    return -(prob * prob.clamp_min(1e-12).log()).sum(dim=-1).mean()


def reshape_views(embeddings: torch.Tensor, n_views: int) -> torch.Tensor:
    """Reshape (S*U, D) → (S, U, D)."""
    batch, dim = embeddings.shape
    if batch % n_views != 0:
        raise RuntimeError(f"Batch size {batch} is not divisible by n_views={n_views}.")
    return embeddings.view(batch // n_views, n_views, dim)


class EegPrototypeBank:
    """EMA memory of one L2-normalized EEG prototype per train text."""

    def __init__(self, prototypes: torch.Tensor, momentum: float = 0.99):
        if prototypes.ndim != 2:
            raise ValueError(f"Bank prototypes must be (N, D), got {tuple(prototypes.shape)}")
        self.momentum = float(momentum)
        self.keys = F.normalize(prototypes.detach().clone(), dim=-1)

    @torch.no_grad()
    def update(self, indices: torch.Tensor, queries: torch.Tensor) -> None:
        queries = F.normalize(queries.detach(), dim=-1)
        unique, inv = torch.unique(indices, return_inverse=True)
        summed = torch.zeros(
            unique.size(0), queries.size(1), device=queries.device, dtype=queries.dtype
        )
        counts = torch.zeros(unique.size(0), 1, device=queries.device, dtype=queries.dtype)
        summed.index_add_(0, inv, queries)
        counts.index_add_(
            0, inv, torch.ones(queries.size(0), 1, device=queries.device, dtype=queries.dtype)
        )
        mean_q = F.normalize(summed / counts.clamp_min(1.0), dim=-1)
        old = self.keys[unique]
        self.keys[unique] = F.normalize(
            self.momentum * old + (1.0 - self.momentum) * mean_q, dim=-1
        )


def global_kl_loss(
    query: torch.Tensor,
    bank: torch.Tensor,
    target: torch.Tensor,
    tau_e: float,
) -> torch.Tensor:
    """KL(q || p) with p = softmax(cos(query, bank) / τ^E) over the full bank."""
    query = F.normalize(query, dim=-1)
    keys = F.normalize(bank.detach(), dim=-1)
    log_p = ((query @ keys.T) / tau_e).log_softmax(dim=-1)
    target = target.detach()
    log_q = target.clamp_min(1e-12).log()
    return (target * (log_q - log_p)).sum(dim=-1).mean()


def cosine_rdm_np(vectors: np.ndarray) -> np.ndarray:
    x = l2_normalize(np.asarray(vectors, dtype=np.float64), axis=1)
    return x @ x.T


def heldout_rsa_metrics(
    vectors: np.ndarray,
    subjects: np.ndarray,
    sentence_indices: np.ndarray,
    text_by_sent: dict[int, str],
    sbert_by_text: dict[str, np.ndarray],
    n_splits: int = 10,
    group_size: int = 9,
    seed: int = 42,
) -> tuple[float, float]:
    """Cheap held-out split-half RSA: mean rho_reliability and rho_semantic."""
    from scipy.stats import spearmanr

    z_lookup: dict[tuple[str, int], np.ndarray] = {}
    sent_subjects: dict[int, set[str]] = defaultdict(set)
    for i, (subject_id, sent) in enumerate(zip(subjects.tolist(), sentence_indices.tolist())):
        sid = str(subject_id)
        sent_idx = int(sent)
        z_lookup[(sid, sent_idx)] = np.asarray(vectors[i], dtype=np.float64)
        sent_subjects[sent_idx].add(sid)
    all_subjects = sorted({str(s) for s in subjects.tolist()})
    size = min(group_size, len(all_subjects) // 2)
    if size < 1 or n_splits < 1:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    rels: list[float] = []
    sems: list[float] = []
    for _ in range(n_splits):
        order = all_subjects[:]
        rng.shuffle(order)
        group_a = set(order[:size])
        group_b = set(order[size : 2 * size])
        gallery: list[int] = []
        texts: list[str] = []
        for sent_idx in sorted(sent_subjects):
            subs = sent_subjects[sent_idx]
            text = text_by_sent.get(sent_idx, "")
            if not (subs & group_a) or not (subs & group_b):
                continue
            if text not in sbert_by_text:
                continue
            gallery.append(sent_idx)
            texts.append(text)
        if len(gallery) < 3:
            continue
        proto_a = np.stack(
            [
                l2_normalize(
                    np.mean(
                        [z_lookup[(sid, sent)] for sid in group_a if (sid, sent) in z_lookup],
                        axis=0,
                        keepdims=True,
                    )
                )[0]
                for sent in gallery
            ]
        )
        proto_b = np.stack(
            [
                l2_normalize(
                    np.mean(
                        [z_lookup[(sid, sent)] for sid in group_b if (sid, sent) in z_lookup],
                        axis=0,
                        keepdims=True,
                    )
                )[0]
                for sent in gallery
            ]
        )
        r_a = cosine_rdm_np(proto_a)
        r_b = cosine_rdm_np(proto_b)
        r_t = cosine_rdm_np(np.stack([sbert_by_text[t] for t in texts]))
        iu = np.triu_indices(len(gallery), k=1)
        rels.append(float(spearmanr(r_a[iu], r_b[iu]).statistic))
        sem_a = float(spearmanr(r_a[iu], r_t[iu]).statistic)
        sem_b = float(spearmanr(r_b[iu], r_t[iu]).statistic)
        sems.append(0.5 * (sem_a + sem_b))
    if not rels:
        return float("nan"), float("nan")
    return float(np.mean(rels)), float(np.mean(sems))


PARETO_KEYS = ("rho_reliability", "rho_semantic", "z_auroc")


def _finite_metric(value: float) -> float:
    return float(value) if np.isfinite(value) else float("-inf")


def dominates(left: dict, right: dict) -> bool:
    ge = all(_finite_metric(left[k]) >= _finite_metric(right[k]) for k in PARETO_KEYS)
    gt = any(_finite_metric(left[k]) > _finite_metric(right[k]) for k in PARETO_KEYS)
    return ge and gt


def pareto_front(points: list[dict]) -> list[dict]:
    return [
        point
        for point in points
        if not any(other is not point and dominates(other, point) for other in points)
    ]


def pick_pareto_best(front: list[dict]) -> dict:
    return max(
        front,
        key=lambda p: (
            _finite_metric(p["z_auroc"]),
            _finite_metric(p["rho_semantic"]),
            _finite_metric(p["rho_reliability"]),
        ),
    )


def inspect_teacher_entropy(
    text_bank: torch.Tensor,
    taus: list[float],
    offdiag: bool = True,
) -> tuple[float, list[dict]]:
    """Pick τ^T whose global teacher entropy is closest to 0.5 * log(K)."""
    n_texts = int(text_bank.size(0))
    n_classes = n_texts - 1 if offdiag else n_texts
    if n_classes < 2:
        raise SystemExit("Need at least 3 unique train texts for the global teacher.")
    target = 0.5 * float(np.log(n_classes))
    uniform = float(np.log(n_classes))
    sim = F.normalize(text_bank, dim=-1) @ F.normalize(text_bank, dim=-1).T
    rows: list[dict] = []
    best_tau = taus[0]
    best_dist = float("inf")
    for tau in taus:
        q = offdiag_softmax(sim, tau) if offdiag else torch.softmax(sim / tau, dim=-1)
        mean_ent = float(mean_row_entropy(q).item())
        rows.append(
            {
                "tau_t": tau,
                "mean_entropy": mean_ent,
                "uniform_entropy": uniform,
                "target_entropy": target,
                "frac_of_uniform": mean_ent / uniform if uniform > 0 else None,
                "n_classes": n_classes,
                "offdiag": offdiag,
            }
        )
        dist = abs(mean_ent - target)
        if dist < best_dist:
            best_dist = dist
            best_tau = tau
    return best_tau, rows


def encode_teacher_embeddings(
    texts: list[str],
    teacher: str,
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    """L2-normalized sentence embeddings for mix-KL / RSA. teacher: mpnet | bert_l12."""
    if teacher == "mpnet":
        from brain_qformer import FrozenSentenceEncoder

        encoder = FrozenSentenceEncoder(device=device)
        return encoder.encode(texts).cpu().numpy().astype(np.float64)
    if teacher == "bert_l12":
        from text_space_diagnostic import encode_bert_layers

        mats = encode_bert_layers(texts, device, layers=(12,), batch_size=batch_size)
        return l2_normalize(mats[12], axis=1)
    raise SystemExit(f"Unknown --teacher {teacher!r}. Use mpnet or bert_l12.")


def unique_sentence_texts(records: list[tuple[Path, str, int]]) -> dict[int, str]:
    texts: dict[int, str] = {}
    for path, _subject_id, sent in records:
        if sent in texts:
            continue
        with np.load(path, allow_pickle=False) as payload:
            texts[int(sent)] = _npz_str(payload["sentence_text"]) if "sentence_text" in payload.files else ""
    return texts


@torch.no_grad()
def init_train_text_bank(
    encoder: EEGNetWordEncoder,
    dataset: WordLockedEegDataset,
    text_by_sent: dict[int, str],
    train_texts: list[str],
    device: torch.device,
) -> torch.Tensor:
    """Mean EEGNet embedding per unique train text, L2-normalized."""
    vec, _subj, sent = encode_dataset(encoder, dataset, device)
    buckets: dict[str, list[np.ndarray]] = {text: [] for text in train_texts}
    for i, sent_idx in enumerate(sent.tolist()):
        text = text_by_sent.get(int(sent_idx), "")
        if text in buckets:
            buckets[text].append(np.asarray(vec[i], dtype=np.float64))
    rows: list[np.ndarray] = []
    for text in train_texts:
        if not buckets[text]:
            raise RuntimeError(f"No train EEG for text: {text[:80]!r}")
        rows.append(
            l2_normalize(np.mean(np.stack(buckets[text], axis=0), axis=0, keepdims=True))[0]
        )
    return torch.from_numpy(np.stack(rows, axis=0).astype(np.float32))


@torch.no_grad()
def encode_dataset(
    encoder: EEGNetWordEncoder,
    dataset: WordLockedEegDataset,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    encoder.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_eeg_batch,
        num_workers=0,
    )
    vectors: list[np.ndarray] = []
    subjects: list[str] = []
    sentences: list[int] = []
    for batch in loader:
        emb = encode_word_locked_batch(
            encoder, batch["eeg"].to(device), batch["lengths"].to(device)
        )
        vectors.append(emb.cpu().numpy())
        subjects.extend(batch["subject_ids"])
        sentences.extend(batch["sentence_index"].tolist())
    return (
        np.concatenate(vectors, axis=0),
        np.asarray(subjects),
        np.asarray(sentences, dtype=np.int64),
    )


def sentence_color(sentence_index: int) -> tuple[float, float, float, float]:
    hue = (int(sentence_index) * 0.618033988749895) % 1.0
    return plt.cm.hsv(hue)


def _scatter_subject(
    ax,
    xy: np.ndarray,
    sentence_indices: np.ndarray,
    *,
    highlight: set[int] | None = None,
    s: float = 12,
) -> None:
    if highlight is None:
        colors = [sentence_color(int(s_idx)) for s_idx in sentence_indices]
        ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=s, linewidths=0, alpha=0.85)
        return
    gray = sentence_indices
    rest = ~np.isin(gray, list(highlight))
    if rest.any():
        ax.scatter(xy[rest, 0], xy[rest, 1], c="#c8c8c8", s=s * 0.7, linewidths=0, alpha=0.35)
    for s_idx in sorted(highlight):
        mask = sentence_indices == s_idx
        if not mask.any():
            continue
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            c=[sentence_color(s_idx)],
            s=s * 1.4,
            linewidths=0.3,
            edgecolors="k",
            label=str(s_idx),
            alpha=0.95,
        )


def fit_pca(vectors: np.ndarray) -> np.ndarray:
    x = vectors - vectors.mean(axis=0, keepdims=True)
    _u, _s, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:2].T


def fit_tsne(vectors: np.ndarray, seed: int = 42) -> np.ndarray:
    from sklearn.manifold import TSNE

    n = vectors.shape[0]
    perp = max(5, min(30, (n - 1) // 4))
    return TSNE(
        n_components=2,
        perplexity=float(perp),
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(vectors)


def plot_subject_grid(
    xy_by_subject: dict[str, np.ndarray],
    sent_by_subject: dict[str, np.ndarray],
    out_path: Path,
    title: str,
) -> None:
    subjects = sorted(xy_by_subject)
    n = len(subjects)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), squeeze=False)
    for ax, subject_id in zip(axes.ravel(), subjects):
        _scatter_subject(ax, xy_by_subject[subject_id], sent_by_subject[subject_id])
        ax.set_title(subject_id, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(
        title
        + "\nEach panel = one subject; color = sentence_index (hashed HSV). "
        "Nearby points = similar embeddings, not similar colors.",
        fontsize=11,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_highlight_subject(
    xy: np.ndarray,
    sentence_indices: np.ndarray,
    subject_id: str,
    highlight: list[int],
    out_path: Path,
    method: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    _scatter_subject(ax, xy, sentence_indices, highlight=set(highlight), s=18)
    ax.legend(title="sentence_index", fontsize=8, loc="best", frameon=False, ncol=2)
    ax.set_title(f"{subject_id} {method}: 8 sentences highlighted, others gray")
    ax.set_xlabel(f"{method} 1")
    ax.set_ylabel(f"{method} 2")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_embedding_plots(
    vectors: np.ndarray,
    subjects: np.ndarray,
    sentence_indices: np.ndarray,
    plot_dir: Path,
    seed: int,
) -> dict[str, str]:
    plot_dir.mkdir(parents=True, exist_ok=True)
    by_subj_vec: dict[str, np.ndarray] = {}
    by_subj_sent: dict[str, np.ndarray] = {}
    for subject_id in np.unique(subjects):
        mask = subjects == subject_id
        by_subj_vec[str(subject_id)] = vectors[mask]
        by_subj_sent[str(subject_id)] = sentence_indices[mask]

    pca_xy = {sid: fit_pca(vec) for sid, vec in by_subj_vec.items()}
    pca_grid = plot_dir / "pca_per_subject.png"
    plot_subject_grid(
        pca_xy,
        by_subj_sent,
        pca_grid,
        "EEGNet sentence embeddings — PCA per subject",
    )

    tsne_xy: dict[str, np.ndarray] = {}
    for sid, vec in by_subj_vec.items():
        if vec.shape[0] < 8:
            tsne_xy[sid] = fit_pca(vec)
        else:
            tsne_xy[sid] = fit_tsne(vec, seed=seed)
    tsne_grid = plot_dir / "tsne_per_subject.png"
    plot_subject_grid(
        tsne_xy,
        by_subj_sent,
        tsne_grid,
        "EEGNet sentence embeddings — t-SNE per subject",
    )

    counts = defaultdict(int)
    for s_idx in sentence_indices.tolist():
        counts[int(s_idx)] += 1
    highlight = [s for s, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:8]]
    example_subject = max(by_subj_sent, key=lambda sid: len(by_subj_sent[sid]))
    hl_pca = plot_dir / f"pca_highlight_{example_subject}.png"
    hl_tsne = plot_dir / f"tsne_highlight_{example_subject}.png"
    plot_highlight_subject(
        pca_xy[example_subject],
        by_subj_sent[example_subject],
        example_subject,
        highlight,
        hl_pca,
        "PCA",
    )
    plot_highlight_subject(
        tsne_xy[example_subject],
        by_subj_sent[example_subject],
        example_subject,
        highlight,
        hl_tsne,
        "t-SNE",
    )
    return {
        "pca_grid": str(pca_grid),
        "tsne_grid": str(tsne_grid),
        "pca_highlight": str(hl_pca),
        "tsne_highlight": str(hl_tsne),
        "highlight_sentences": highlight,
        "highlight_subject": example_subject,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EEGNet word-locked EEG–EEG probe (no CLIP).",
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--plot-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--n-sentences", type=int, default=16)
    parser.add_argument("--n-views", type=int, default=2)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--preload",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep train/held-out EEG in RAM (default on; needs ~20 GB).",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Load weights and only probe + plot (no EEG–EEG training).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="EEGNet weights to probe: probe file (key 'encoder') or CLIP "
        "BrainRetrievalModel file (keys 'model' / 'eegnet_encoder.*'). "
        "Implies --skip-train. Default: checkpoint-dir/best.pt.",
    )
    parser.add_argument(
        "--eegnet-init",
        type=Path,
        default=None,
        help="Warm-start EEGNet weights (probe or CLIP file). Does not skip training.",
    )
    parser.add_argument(
        "--semantic-kl",
        action="store_true",
        help="Global mixture-KL vs EMA EEG bank: (1-α) same-sentence + α teacher. "
        "Best checkpoint is Pareto over held-out (rho_rel, rho_sem, z-AUROC).",
    )
    parser.add_argument(
        "--listnet",
        action="store_true",
        help="ListNet: KL(softmax teacher || softmax EEG) over the global EMA bank. "
        "Mutually exclusive with --semantic-kl.",
    )
    parser.add_argument(
        "--teacher",
        type=str,
        default="mpnet",
        choices=["mpnet", "bert_l12"],
        help="Frozen text geometry for mix-KL / ListNet and the Pareto ρ_sem gate.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.25,
        help="Mixture weight on teacher off-diagonal mass (1-α stays on same sentence).",
    )
    parser.add_argument(
        "--ema-momentum",
        type=float,
        default=0.99,
        help="EMA momentum β for the train-text EEG prototype bank.",
    )
    parser.add_argument(
        "--n-gate-splits",
        type=int,
        default=10,
        help="Held-out 9/9 splits for the Pareto RSA gate.",
    )
    parser.add_argument(
        "--tau-e",
        type=float,
        default=0.07,
        help="EEG softmax temperature for mixture KL (CLIP default 0.07).",
    )
    parser.add_argument(
        "--tau-t",
        type=float,
        default=None,
        help="Teacher temperature. Default: auto-pick from entropy scan (do not hardcode).",
    )
    parser.add_argument(
        "--tau-t-candidates",
        type=str,
        default="0.05,0.1,0.2,0.5",
        help="Comma-separated τ^T values to inspect when --tau-t is unset.",
    )
    args = parser.parse_args()
    if args.checkpoint is not None:
        args.skip_train = True
    if args.semantic_kl and args.listnet:
        raise SystemExit("Use only one of --semantic-kl and --listnet.")
    return args


def extract_eegnet_state_dict(payload: object) -> dict:
    """Load EEGNet weights from a probe checkpoint or a CLIP BrainRetrievalModel file."""
    if not isinstance(payload, dict):
        raise SystemExit("Checkpoint is not a dict.")
    if "encoder" in payload and isinstance(payload["encoder"], dict):
        return payload["encoder"]
    model = payload.get("model")
    if isinstance(model, dict):
        prefix = "eegnet_encoder."
        stripped = {
            key[len(prefix) :]: value
            for key, value in model.items()
            if key.startswith(prefix)
        }
        if stripped:
            return stripped
    raise SystemExit(
        "No EEGNet weights found. Expected key 'encoder' (probe) or "
        "'model' with 'eegnet_encoder.*' (CLIP)."
    )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    records = index_cache(args.cache_dir)
    keys = [SampleKey(subject_id, sent) for _, subject_id, sent in records]
    train_keys, val_keys, test_keys = split_sample_keys(
        keys,
        split="within_subject",
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    train_set, val_set, test_set = set(train_keys), set(val_keys), set(test_keys)

    def subset(key_set: set[SampleKey]) -> list[tuple[Path, str, int]]:
        return [r for r in records if SampleKey(r[1], r[2]) in key_set]

    train_records = subset(train_set)
    val_records = subset(val_set)
    test_records = subset(test_set)
    heldout_records = val_records + test_records
    print(
        f"Cache {args.cache_dir} | all={len(records)} "
        f"train={len(train_records)} val={len(val_records)} test={len(test_records)}"
    )

    train_ds = WordLockedEegDataset(train_records, preload=args.preload)
    heldout_ds = WordLockedEegDataset(heldout_records, preload=args.preload)
    all_ds = WordLockedEegDataset(records, preload=False)
    sent_to_idx: dict[int, list[int]] = defaultdict(list)
    for i, rec in enumerate(train_records):
        sent_to_idx[rec[2]].append(i)

    encoder = EEGNetWordEncoder(
        embed_dim=args.embed_dim, dropout=args.dropout, normalize=True
    ).to(device)
    if args.eegnet_init is not None:
        if not args.eegnet_init.exists():
            raise SystemExit(f"EEGNet init not found: {args.eegnet_init}")
        init_payload = torch.load(args.eegnet_init, map_location=device, weights_only=False)
        encoder.load_state_dict(extract_eegnet_state_dict(init_payload))
        print(f"Loaded EEGNet init: {args.eegnet_init}")
    logit_scale = torch.nn.Parameter(
        torch.tensor(np.log(1.0 / 0.07), dtype=torch.float32, device=device)
    )
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"EEGNet params={n_params:,} | embed_dim={args.embed_dim}")

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.checkpoint or (args.checkpoint_dir / "best.pt")
    semantic_meta: dict = {}
    sbert_by_text: dict[str, np.ndarray] = {}
    text_by_sent: dict[int, str] = {}
    if args.semantic_kl or args.listnet:
        text_by_sent = unique_sentence_texts(records)
        unique_texts = sorted(set(text_by_sent.values()) - {""})
        teacher_mat = encode_teacher_embeddings(
            unique_texts, args.teacher, device, batch_size=16
        )
        for text, row in zip(unique_texts, teacher_mat):
            sbert_by_text[text] = np.asarray(row, dtype=np.float64)
        print(
            f"Teacher bank ({args.teacher}): {len(unique_texts)} unique texts "
            f"dim={teacher_mat.shape[1]}"
        )

    if not args.skip_train:
        sampler = TwoViewSentenceSampler(
            sent_to_idx,
            n_sentences=args.n_sentences,
            n_views=args.n_views,
            seed=args.seed,
        )
        loader = DataLoader(
            train_ds,
            batch_sampler=sampler,
            collate_fn=collate_eeg_batch,
            num_workers=0,
        )
        if args.semantic_kl or args.listnet:
            train_texts = sorted(
                {text_by_sent[sent] for sent in sent_to_idx if text_by_sent.get(sent, "")}
            )
            train_bank = torch.stack(
                [torch.from_numpy(sbert_by_text[t]) for t in train_texts], dim=0
            ).to(device=device, dtype=torch.float32)
            train_bank = F.normalize(train_bank, dim=-1)
            text_to_idx = {text: i for i, text in enumerate(train_texts)}
            tau_candidates = [float(x) for x in args.tau_t_candidates.split(",") if x.strip()]
            picked_tau, entropy_rows = inspect_teacher_entropy(
                train_bank,
                taus=tau_candidates,
                offdiag=bool(args.semantic_kl),
            )
            tau_t = float(args.tau_t) if args.tau_t is not None else float(picked_tau)
            sim_t = train_bank @ train_bank.T
            q_sem = offdiag_softmax(sim_t, tau_t).detach()
            q_full = torch.softmax(sim_t / tau_t, dim=-1).detach()
            print("Teacher entropy scan (global N-way q_i):")
            for row in entropy_rows:
                mark = " <--" if abs(row["tau_t"] - picked_tau) < 1e-12 else ""
                print(
                    f"  τ^T={row['tau_t']:.3f}  mean H={row['mean_entropy']:.3f}  "
                    f"uniform={row['uniform_entropy']:.3f}  "
                    f"frac={row['frac_of_uniform']:.3f}{mark}"
                )
            mode = "mix-KL" if args.semantic_kl else "listnet"
            extra = f"  α={args.alpha:.3f}" if args.semantic_kl else ""
            print(
                f"Using {mode}  N={len(train_texts)}  τ^T={tau_t:.3f}  "
                f"τ^E={args.tau_e:.3f}  β={args.ema_momentum:.3f}{extra}"
            )
            print("Initializing EMA EEG bank from current encoder (train texts)...")
            init_proto = init_train_text_bank(
                encoder, train_ds, text_by_sent, train_texts, device
            ).to(device=device, dtype=torch.float32)
            bank = EegPrototypeBank(init_proto, momentum=args.ema_momentum)
            print(f"EEG bank {tuple(bank.keys.shape)}")
            optimizer = torch.optim.AdamW(
                encoder.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            semantic_meta = {
                "mode": mode,
                "teacher": args.teacher,
                "tau_t": tau_t,
                "tau_e": args.tau_e,
                "alpha": args.alpha if args.semantic_kl else None,
                "ema_momentum": args.ema_momentum,
                "n_bank": len(train_texts),
                "tau_t_auto": args.tau_t is None,
                "tau_t_entropy": entropy_rows,
                "eegnet_init": str(args.eegnet_init) if args.eegnet_init else None,
                "n_gate_splits": args.n_gate_splits,
            }
            pareto_points: list[dict] = []
            best_epoch = 0

            def evaluate_heldout() -> dict[str, float]:
                val_vec, val_subj, val_sent = encode_dataset(encoder, heldout_ds, device)
                z_val = subject_zscore(val_vec, val_subj)
                val_stats = pair_scores(
                    z_val, val_subj, val_sent, max_neg_pairs=200_000, seed=args.seed
                )
                rho_rel, rho_sem = heldout_rsa_metrics(
                    z_val,
                    val_subj,
                    val_sent,
                    text_by_sent,
                    sbert_by_text,
                    n_splits=args.n_gate_splits,
                    seed=args.seed,
                )
                return {
                    "z_auroc": float(val_stats["auroc_same_vs_diff_sentence"]),
                    "rho_reliability": float(rho_rel),
                    "rho_semantic": float(rho_sem),
                }

            def consider_pareto(epoch: int, metrics: dict[str, float]) -> None:
                nonlocal best_epoch
                point = {"epoch": epoch, **metrics}
                pareto_points.append(point)
                front = pareto_front(pareto_points)
                chosen = pick_pareto_best(front)
                front_epochs = [int(p["epoch"]) for p in front]
                print(
                    f"Pareto front epochs={front_epochs} | "
                    f"chosen epoch {int(chosen['epoch'])} "
                    f"z-AUROC {chosen['z_auroc']:.4f} "
                    f"rel {chosen['rho_reliability']:.4f} "
                    f"sem {chosen['rho_semantic']:.4f}"
                )
                if int(chosen["epoch"]) != epoch:
                    return
                best_epoch = epoch
                torch.save(
                    {
                        "encoder": encoder.state_dict(),
                        "epoch": epoch,
                        "val_auroc": metrics["z_auroc"],
                        "rho_reliability": metrics["rho_reliability"],
                        "rho_semantic": metrics["rho_semantic"],
                        "embed_dim": args.embed_dim,
                        "dropout": args.dropout,
                        "semantic_kl": bool(args.semantic_kl),
                        "listnet": bool(args.listnet),
                        **semantic_meta,
                    },
                    best_path,
                )
                print(f"Saved best checkpoint: {best_path}")

            metrics0 = evaluate_heldout()
            print(
                f"Epoch 000 | init held-out z-AUROC {metrics0['z_auroc']:.4f} | "
                f"rho_rel {metrics0['rho_reliability']:.4f} | "
                f"rho_sem {metrics0['rho_semantic']:.4f}"
            )
            consider_pareto(0, metrics0)

            n_bank = len(train_texts)
            for epoch in range(1, args.epochs + 1):
                encoder.train()
                losses: list[float] = []
                for batch in loader:
                    optimizer.zero_grad(set_to_none=True)
                    emb = encode_word_locked_batch(
                        encoder, batch["eeg"].to(device), batch["lengths"].to(device)
                    )
                    views = reshape_views(emb, args.n_views)
                    zbar = F.normalize(views.mean(dim=1), dim=-1)
                    sent_texts = batch["sentence_texts"][:: args.n_views]
                    missing = [t for t in sent_texts if t not in text_to_idx]
                    if missing:
                        raise RuntimeError(f"Missing bank index for {len(missing)} batch texts.")
                    idx = torch.tensor(
                        [text_to_idx[t] for t in sent_texts],
                        device=device,
                        dtype=torch.long,
                    )
                    if args.semantic_kl:
                        eye = F.one_hot(idx, num_classes=n_bank).to(dtype=zbar.dtype)
                        target = (1.0 - args.alpha) * eye + args.alpha * q_sem[idx]
                    else:
                        target = q_full[idx]
                    loss = global_kl_loss(zbar, bank.keys, target, args.tau_e)
                    loss.backward()
                    optimizer.step()
                    bank.update(idx, zbar)
                    losses.append(float(loss.item()))
                metrics = evaluate_heldout()
                mean_loss = float(np.mean(losses)) if losses else float("nan")
                print(
                    f"Epoch {epoch:03d} | train {mode} {mean_loss:.4f} | "
                    f"held-out z-AUROC {metrics['z_auroc']:.4f} | "
                    f"rho_rel {metrics['rho_reliability']:.4f} | "
                    f"rho_sem {metrics['rho_semantic']:.4f}"
                )
                consider_pareto(epoch, metrics)
            semantic_meta["pareto_points"] = [
                {k: v for k, v in p.items()} for p in pareto_points
            ]
            print(f"Best Pareto checkpoint at epoch {best_epoch}")
        else:
            optimizer = torch.optim.AdamW(
                list(encoder.parameters()) + [logit_scale],
                lr=args.lr,
                weight_decay=args.weight_decay,
            )
            best_val_auroc = -1.0
            best_epoch = 0
            for epoch in range(1, args.epochs + 1):
                encoder.train()
                losses: list[float] = []
                for batch in loader:
                    optimizer.zero_grad(set_to_none=True)
                    emb = encode_word_locked_batch(
                        encoder, batch["eeg"].to(device), batch["lengths"].to(device)
                    )
                    loss = supervised_contrastive_loss(
                        emb, batch["sentence_index"].to(device), logit_scale
                    )
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.item()))
                val_vec, val_subj, val_sent = encode_dataset(encoder, heldout_ds, device)
                z_val = subject_zscore(val_vec, val_subj)
                val_stats = pair_scores(z_val, val_subj, val_sent, max_neg_pairs=200_000, seed=args.seed)
                val_auroc = float(val_stats["auroc_same_vs_diff_sentence"])
                mean_loss = float(np.mean(losses)) if losses else float("nan")
                print(
                    f"Epoch {epoch:03d} | train supcon {mean_loss:.4f} | "
                    f"held-out z-AUROC {val_auroc:.4f} | tau {float(logit_scale.exp()):.3f}"
                )
                if val_auroc > best_val_auroc:
                    best_val_auroc = val_auroc
                    best_epoch = epoch
                    torch.save(
                        {
                            "encoder": encoder.state_dict(),
                            "logit_scale": logit_scale.detach().cpu(),
                            "epoch": epoch,
                            "val_auroc": val_auroc,
                            "embed_dim": args.embed_dim,
                            "dropout": args.dropout,
                        },
                        best_path,
                    )
                    print(f"Saved best checkpoint: {best_path}")
            print(f"Best held-out z-AUROC {best_val_auroc:.4f} at epoch {best_epoch}")
    elif not best_path.is_file():
        raise SystemExit(f"--skip-train but missing {best_path}")

    payload = torch.load(best_path, map_location=device, weights_only=False)
    encoder.load_state_dict(extract_eegnet_state_dict(payload))
    print(
        f"Loaded {best_path} (epoch {payload.get('epoch')}, "
        f"val_auroc={payload.get('val_auroc')}, "
        f"keys={'encoder' if 'encoder' in payload else 'model.eegnet_encoder'})"
    )

    def probe_split(name: str, recs: list[tuple[Path, str, int]], ds: WordLockedEegDataset | None = None) -> dict:
        vec, subj, sent = encode_dataset(
            encoder, ds if ds is not None else WordLockedEegDataset(recs), device
        )
        raw = pair_scores(vec, subj, sent, max_neg_pairs=200_000, seed=args.seed)
        z_vec = subject_zscore(vec, subj)
        z_stats = pair_scores(z_vec, subj, sent, max_neg_pairs=200_000, seed=args.seed)
        verdict = gate_verdict(
            float(z_stats["auroc_same_vs_diff_sentence"]),
            float(z_stats["cross_subject_nn_retrieval_top1"]),
            float(z_stats["cross_subject_nn_chance"]),
        )
        print(f"\n===== {name} (n={len(recs)}) =====")
        print(
            f"raw AUROC {raw['auroc_same_vs_diff_sentence']:.4f} | "
            f"z-AUROC {z_stats['auroc_same_vs_diff_sentence']:.4f} | {verdict}"
        )
        return {
            "n": len(recs),
            "raw": raw,
            "subject_zscore": z_stats,
            "gate_verdict_subject_zscore": verdict,
        }

    split_stats = {
        "train": probe_split("train sentences", train_records, train_ds),
        "heldout_val_test": probe_split("held-out val+test sentences", heldout_records, heldout_ds),
        "all": probe_split("all recordings", records, all_ds),
    }
    primary = split_stats["heldout_val_test"]
    print("\n=== Decision ===")
    print(
        "Primary gate = subject-z-scored AUROC on held-out sentence texts "
        "(EEGNet never trained on those indices). "
        "PASS => CLIP on word-locked EEGNet is justified. "
        "FAIL => do not run CLIP; change task/data."
    )
    print("Primary:", primary["gate_verdict_subject_zscore"])

    all_vec, all_subj, all_sent = encode_dataset(encoder, all_ds, device)
    emb_path = args.plot_dir / "embeddings.npz"
    args.plot_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        emb_path,
        vectors=all_vec.astype(np.float32),
        subjects=all_subj,
        sentence_indices=all_sent,
    )
    print(f"Wrote {emb_path}")
    plot_paths = write_embedding_plots(
        all_vec, all_subj, all_sent, args.plot_dir, seed=args.seed
    )
    print("Plots:", json.dumps(plot_paths, indent=2))

    summary = {
        "cache_dir": str(args.cache_dir.resolve()),
        "checkpoint": str(best_path.resolve()),
        "primary_split": "heldout_val_test",
        "primary_view": "eegnet_mean_pool_words",
        "feature_dim": int(all_vec.shape[1]),
        "semantic_kl": bool(args.semantic_kl),
        "listnet": bool(args.listnet),
        "semantic_kl_meta": semantic_meta or None,
        "raw": primary["raw"],
        "subject_zscore": primary["subject_zscore"],
        "gate_verdict_subject_zscore": primary["gate_verdict_subject_zscore"],
        "splits": split_stats,
        "plots": plot_paths,
        "embeddings": str(emb_path.resolve()),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
