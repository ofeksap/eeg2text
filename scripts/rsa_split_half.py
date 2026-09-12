#!/usr/bin/env python3
"""Split-half RSA: EEGNet group prototypes vs SBERT sentence geometry.

Gallery = unique sentence *texts* among indices present for every subject.
Duplicate strings under different sentence_index values are merged into one
EEG item (mean z per subject). EEGNet mean-pool 128-d is subject-z-scored,
then averaged within each random 9/9 subject group.

Reports Spearman (primary) and Pearson of upper-triangle RDMs over 50 splits
for the full gallery and for train-only / held-out-only submatrices, plus a
5,000 sentence-label permutation test of the mean rhos on each gallery.

Does not train CLIP. Frozen EEGNet weights only.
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
from scipy.stats import pearsonr, spearmanr, t as student_t

from dataset import SampleKey, split_sample_keys
from eegnet import EEGNetWordEncoder
from probe_sentence_signal import l2_normalize, subject_zscore
from train_eegnet_probe import WordLockedEegDataset, encode_dataset, extract_eegnet_state_dict, index_cache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split-half RSA of EEGNet sentence prototypes vs SBERT.",
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--eegnet-init",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "checkpoints" / "eegnet_probe" / "best.pt",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "reports" / "rsa_split_half.json",
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "reports" / "rsa_split_half",
    )
    parser.add_argument("--n-splits", type=int, default=50)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=0,
        help="Split s uses RNG seed split_seed + s.",
    )
    parser.add_argument("--n-permutations", type=int, default=5000)
    parser.add_argument("--perm-seed", type=int, default=0)
    parser.add_argument("--group-size", type=int, default=9)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument(
        "--eegnet-split-seed",
        type=int,
        default=42,
        help="within_subject seed used when EEGNet was trained (train vs held-out breakdown).",
    )
    parser.add_argument("--encode-batch-size", type=int, default=8)
    parser.add_argument("--text-batch-size", type=int, default=16)
    parser.add_argument(
        "--teachers",
        type=str,
        default="mpnet",
        help="Comma-separated text spaces for R^t: mpnet and/or bert_l12. "
        "EEG is encoded once; each teacher gets its own ρ_sem and perms.",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _npz_str(value) -> str:
    if isinstance(value, np.ndarray):
        return str(value.item())
    return str(value)


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        val = float(value)
        if not np.isfinite(val):
            return None
        return val
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None:
        return None
    return value


def cosine_rdm(vectors: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity matrix. Input is L2-normalized."""
    x = l2_normalize(np.asarray(vectors, dtype=np.float64), axis=1)
    return x @ x.T


def upper_tri(rdm: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(rdm.shape[0], k=1)
    return np.asarray(rdm, dtype=np.float64)[iu]


def rankdata(values: np.ndarray) -> np.ndarray:
    """Average ranks; Spearman via Pearson of these ranks."""
    x = np.asarray(values, dtype=np.float64).ravel()
    sorter = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[sorter] = np.arange(1, x.size + 1, dtype=np.float64)
    _unique, starts, counts = np.unique(x[sorter], return_index=True, return_counts=True)
    if np.any(counts > 1):
        for start, count in zip(starts, counts):
            if count == 1:
                continue
            avg = 0.5 * (start + 1 + start + count)
            ranks[sorter[start : start + count]] = avg
    return ranks


def spearman_fast(a: np.ndarray, b: np.ndarray) -> float:
    ra = rankdata(a)
    rb = rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
    if denom < 1e-12:
        return float("nan")
    return float(np.dot(ra, rb) / denom)


def correlate(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 3 or b.size < 3:
        return {
            "spearman": float("nan"),
            "spearman_p": float("nan"),
            "pearson": float("nan"),
            "pearson_p": float("nan"),
            "n_pairs": int(a.size),
        }
    sp = spearmanr(a, b)
    pe = pearsonr(a, b)
    return {
        "spearman": float(sp.statistic),
        "spearman_p": float(sp.pvalue),
        "pearson": float(pe.statistic),
        "pearson_p": float(pe.pvalue),
        "n_pairs": int(a.size),
    }


def summarize(values: list[float] | np.ndarray) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95_lo": None, "ci95_hi": None}
    mean = float(arr.mean())
    if n == 1:
        return {"n": n, "mean": mean, "sd": 0.0, "ci95_lo": mean, "ci95_hi": mean}
    sd = float(arr.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(student_t.ppf(0.975, df=n - 1))
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95_lo": mean - tcrit * se,
        "ci95_hi": mean + tcrit * se,
    }


def fmt_summary(stats: dict[str, float | int | None]) -> str:
    mean, sd = stats["mean"], stats["sd"]
    lo, hi = stats["ci95_lo"], stats["ci95_hi"]
    if mean is None:
        return "n/a"
    return f"{mean:.4f} ± {sd:.4f}  [95% CI {lo:.4f}, {hi:.4f}]"


def onesided_perm_p(observed: float, null_means: np.ndarray) -> float:
    null = np.asarray(null_means, dtype=np.float64)
    null = null[np.isfinite(null)]
    if not np.isfinite(observed) or null.size == 0:
        return float("nan")
    return float((1.0 + np.sum(null >= observed)) / (1.0 + null.size))


def load_sentence_text(path: Path) -> str:
    with np.load(path, allow_pickle=False) as payload:
        return _npz_str(payload["sentence_text"])


def sentence_prototypes(
    n_items: int,
    group: list[str],
    z_lookup: dict[tuple[str, int], np.ndarray],
) -> np.ndarray:
    dim = next(iter(z_lookup.values())).shape[0]
    proto = np.zeros((n_items, dim), dtype=np.float64)
    for i in range(n_items):
        rows = [z_lookup[(subject_id, i)] for subject_id in group]
        proto[i] = np.mean(np.stack(rows, axis=0), axis=0)
    return l2_normalize(proto, axis=1)


def rdm_subset_vec(rdm: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    n = int(mask.sum())
    if n < 3:
        return None
    sub = rdm[np.ix_(mask, mask)]
    return upper_tri(sub)


def rsa_triple(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    vec_t: np.ndarray,
) -> dict[str, dict[str, float]]:
    return {
        "rho_reliability": correlate(vec_a, vec_b),
        "rho_semantic_A": correlate(vec_a, vec_t),
        "rho_semantic_B": correlate(vec_b, vec_t),
    }


def merge_gallery_by_text(
    full_indices: list[int],
    path_for_sent: dict[int, Path],
    z_lookup_index: dict[tuple[str, int], np.ndarray],
    all_subjects: list[str],
    train_sents: set[int],
    heldout_sents: set[int],
) -> tuple[list[str], dict[tuple[str, int], np.ndarray], list[dict], np.ndarray, np.ndarray]:
    """Collapse identical strings among all-18 indices into one EEG item per text."""
    text_to_indices: dict[str, list[int]] = defaultdict(list)
    for sent in full_indices:
        text_to_indices[load_sentence_text(path_for_sent[sent])].append(int(sent))

    gallery_texts = sorted(text_to_indices)
    merged: list[dict] = []
    z_item: dict[tuple[str, int], np.ndarray] = {}
    train_mask = np.zeros(len(gallery_texts), dtype=bool)
    held_mask = np.zeros(len(gallery_texts), dtype=bool)
    for item_i, text in enumerate(gallery_texts):
        indices = sorted(text_to_indices[text])
        all_train = all(idx in train_sents for idx in indices)
        all_held = all(idx in heldout_sents for idx in indices)
        split = "train" if all_train else ("held_out" if all_held else "mixed")
        train_mask[item_i] = all_train
        held_mask[item_i] = all_held
        merged.append({"text": text, "sentence_indices": indices, "split": split})
        for subject_id in all_subjects:
            rows = [z_lookup_index[(subject_id, idx)] for idx in indices]
            z_item[(subject_id, item_i)] = np.mean(np.stack(rows, axis=0), axis=0)
    return gallery_texts, z_item, merged, train_mask, held_mask


def plot_rho_distributions(
    reliability: np.ndarray,
    semantic_a: np.ndarray,
    semantic_b: np.ndarray,
    path: Path,
    title: str = "Split-half RSA over 50 subject partitions",
) -> None:
    labels = [r"$\rho$ reliability", r"$\rho$ semantic A", r"$\rho$ semantic B"]
    series = [reliability, semantic_a, semantic_b]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.boxplot(series, tick_labels=labels, showfliers=False, widths=0.45)
    rng = np.random.default_rng(0)
    for i, ys in enumerate(series, start=1):
        x = rng.normal(i, 0.06, size=len(ys))
        ax.scatter(x, ys, s=14, alpha=0.55, color="0.25", zorder=3)
    ax.axhline(0.0, color="0.7", linewidth=0.8)
    ax.set_ylabel("Spearman correlation")
    ax.set_title(title)
    ax.set_ylim(-1.05, 1.05)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_train_vs_heldout(
    train_rel: np.ndarray,
    train_sem_a: np.ndarray,
    train_sem_b: np.ndarray,
    held_rel: np.ndarray,
    held_sem_a: np.ndarray,
    held_sem_b: np.ndarray,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.0), sharey=True)
    panels = [
        (r"$\rho$ reliability", train_rel, held_rel),
        (r"$\rho$ semantic A", train_sem_a, held_sem_a),
        (r"$\rho$ semantic B", train_sem_b, held_sem_b),
    ]
    rng = np.random.default_rng(0)
    for ax, (title, train_y, held_y) in zip(axes, panels):
        series = [train_y, held_y]
        ax.boxplot(series, tick_labels=["train", "held-out"], showfliers=False, widths=0.45)
        for i, ys in enumerate(series, start=1):
            x = rng.normal(i, 0.06, size=len(ys))
            ax.scatter(x, ys, s=14, alpha=0.55, color="0.25", zorder=3)
        ax.axhline(0.0, color="0.7", linewidth=0.8)
        ax.set_title(title)
        ax.set_ylim(-1.05, 1.05)
    axes[0].set_ylabel("Spearman correlation")
    fig.suptitle("Train-only vs held-out-only gallery RSA (50 subject partitions)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_example_rdms(
    r_a: np.ndarray,
    r_b: np.ndarray,
    r_t: np.ndarray,
    path: Path,
    text_label: str = "text",
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for ax, mat, title in (
        (axes[0], r_a, r"$R^A$ EEG group A"),
        (axes[1], r_b, r"$R^B$ EEG group B"),
        (axes[2], r_t, rf"$R^t$ {text_label}"),
    ):
        im = ax.imshow(mat, vmin=-1.0, vmax=1.0, cmap="coolwarm", interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    fig.suptitle("Example split 0 cosine RDMs (gallery order)")
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_perm_null(
    observed: dict[str, float],
    nulls: dict[str, np.ndarray],
    path: Path,
) -> None:
    titles = [
        (r"$\rho$ reliability", "rho_reliability"),
        (r"$\rho$ semantic A", "rho_semantic_A"),
        (r"$\rho$ semantic B", "rho_semantic_B"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.4))
    for ax, (title, key) in zip(axes, titles):
        ax.hist(nulls[key], bins=40, color="0.75", edgecolor="0.4")
        ax.axvline(observed[key], color="0.1", linewidth=1.4)
        ax.set_title(title)
        ax.set_xlabel("mean Spearman (5000 perms)")
        ax.set_ylabel("count")
    fig.suptitle("Sentence-label permutation null vs observed mean (black line)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def masked_rdm_list(rdms: list[np.ndarray], mask: np.ndarray) -> list[np.ndarray]:
    idx = np.where(mask)[0]
    return [rdm[np.ix_(idx, idx)] for rdm in rdms]


def masked_rdm(rdm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    idx = np.where(mask)[0]
    return rdm[np.ix_(idx, idx)]


def permutation_null_means(
    r_a_list: list[np.ndarray],
    r_b_list: list[np.ndarray],
    r_t: np.ndarray,
    n_perm: int,
    seed: int,
    label: str = "",
) -> dict[str, np.ndarray]:
    n_items = r_t.shape[0]
    iu = np.triu_indices(n_items, k=1)
    rank_a = [rankdata(rdm[iu]) for rdm in r_a_list]
    rank_b = [rankdata(rdm[iu]) for rdm in r_b_list]
    rank_a_c = [ra - ra.mean() for ra in rank_a]
    rank_b_c = [rb - rb.mean() for rb in rank_b]
    norm_a = [float(np.linalg.norm(ra)) for ra in rank_a_c]
    norm_b = [float(np.linalg.norm(rb)) for rb in rank_b_c]

    rel = np.empty(n_perm, dtype=np.float64)
    sem_a = np.empty(n_perm, dtype=np.float64)
    sem_b = np.empty(n_perm, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_splits = len(r_a_list)
    prefix = f"{label} " if label else ""
    for p in range(n_perm):
        perm = rng.permutation(n_items)
        r_t_p = r_t[np.ix_(perm, perm)]
        rank_t = rankdata(r_t_p[iu])
        rank_t = rank_t - rank_t.mean()
        norm_t = float(np.linalg.norm(rank_t))
        rel_acc = 0.0
        sa_acc = 0.0
        sb_acc = 0.0
        for i, r_b in enumerate(r_b_list):
            rank_bp = rankdata(r_b[np.ix_(perm, perm)][iu])
            rank_bp = rank_bp - rank_bp.mean()
            denom_rel = norm_a[i] * float(np.linalg.norm(rank_bp))
            denom_a = norm_a[i] * norm_t
            denom_b = norm_b[i] * norm_t
            rel_acc += float(np.dot(rank_a_c[i], rank_bp) / denom_rel) if denom_rel > 1e-12 else 0.0
            sa_acc += float(np.dot(rank_a_c[i], rank_t) / denom_a) if denom_a > 1e-12 else 0.0
            sb_acc += float(np.dot(rank_b_c[i], rank_t) / denom_b) if denom_b > 1e-12 else 0.0
        rel[p] = rel_acc / n_splits
        sem_a[p] = sa_acc / n_splits
        sem_b[p] = sb_acc / n_splits
        if (p + 1) % 500 == 0 or p == 0:
            print(f"{prefix}permutation {p + 1}/{n_perm}")
    return {
        "rho_reliability": rel,
        "rho_semantic_A": sem_a,
        "rho_semantic_B": sem_b,
    }


def perm_report_from_nulls(
    summary: dict,
    nulls: dict[str, np.ndarray],
    n_perm: int,
    seed: int,
) -> dict:
    observed_means = {
        "rho_reliability": float(summary["rho_reliability"]["mean"]),
        "rho_semantic_A": float(summary["rho_semantic_A"]["mean"]),
        "rho_semantic_B": float(summary["rho_semantic_B"]["mean"]),
    }
    return {
        "n_permutations": n_perm,
        "perm_seed": seed,
        "observed_mean": observed_means,
        "p_onesided": {
            key: onesided_perm_p(observed_means[key], nulls[key]) for key in observed_means
        },
        "null_mean": {key: float(nulls[key].mean()) for key in nulls},
        "null_sd": {key: float(nulls[key].std(ddof=1)) for key in nulls},
    }


def print_rsa_block(title: str, stats: dict) -> None:
    extra = ""
    n_sent = stats.get("n_sentences")
    if n_sent is not None:
        extra = f"  n_sent={n_sent}"
    print(f"\n=== {title}{extra} ===")
    print(f"rho_reliability   {fmt_summary(stats['rho_reliability'])}")
    print(f"rho_semantic_A    {fmt_summary(stats['rho_semantic_A'])}")
    print(f"rho_semantic_B    {fmt_summary(stats['rho_semantic_B'])}")


def parse_rsa_teachers(raw: str) -> list[str]:
    allowed = {"mpnet", "bert_l12"}
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        raise SystemExit("--teachers is empty")
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise SystemExit(f"Unknown --teachers {unknown}. Use mpnet and/or bert_l12.")
    seen: list[str] = []
    for name in names:
        if name not in seen:
            seen.append(name)
    return seen


def encode_teacher_matrix(
    texts: list[str],
    teacher: str,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    from train_eegnet_probe import encode_teacher_embeddings

    return encode_teacher_embeddings(texts, teacher, device, batch_size=batch_size)


def score_teacher_rsa(
    r_a_list: list[np.ndarray],
    r_b_list: list[np.ndarray],
    r_t: np.ndarray,
    train_mask: np.ndarray,
    held_mask: np.ndarray,
    n_perm: int,
    perm_seed: int,
    label: str,
) -> dict:
    rel_sp: list[float] = []
    sem_a_sp: list[float] = []
    sem_b_sp: list[float] = []
    train_rel: list[float] = []
    train_sem_a: list[float] = []
    train_sem_b: list[float] = []
    held_rel: list[float] = []
    held_sem_a: list[float] = []
    held_sem_b: list[float] = []
    per_split: list[dict] = []
    vec_t = upper_tri(r_t)
    for split_i, (r_a, r_b) in enumerate(zip(r_a_list, r_b_list)):
        rhos = rsa_triple(upper_tri(r_a), upper_tri(r_b), vec_t)
        rel_sp.append(rhos["rho_reliability"]["spearman"])
        sem_a_sp.append(rhos["rho_semantic_A"]["spearman"])
        sem_b_sp.append(rhos["rho_semantic_B"]["spearman"])
        train_rhos = None
        held_rhos = None
        vec_a_tr = rdm_subset_vec(r_a, train_mask)
        vec_b_tr = rdm_subset_vec(r_b, train_mask)
        vec_t_tr = rdm_subset_vec(r_t, train_mask)
        if vec_a_tr is not None and vec_b_tr is not None and vec_t_tr is not None:
            train_rhos = rsa_triple(vec_a_tr, vec_b_tr, vec_t_tr)
            train_rel.append(train_rhos["rho_reliability"]["spearman"])
            train_sem_a.append(train_rhos["rho_semantic_A"]["spearman"])
            train_sem_b.append(train_rhos["rho_semantic_B"]["spearman"])
        vec_a_h = rdm_subset_vec(r_a, held_mask)
        vec_b_h = rdm_subset_vec(r_b, held_mask)
        vec_t_h = rdm_subset_vec(r_t, held_mask)
        if vec_a_h is not None and vec_b_h is not None and vec_t_h is not None:
            held_rhos = rsa_triple(vec_a_h, vec_b_h, vec_t_h)
            held_rel.append(held_rhos["rho_reliability"]["spearman"])
            held_sem_a.append(held_rhos["rho_semantic_A"]["spearman"])
            held_sem_b.append(held_rhos["rho_semantic_B"]["spearman"])
        per_split.append(
            {
                "split": split_i,
                **rhos,
                "train_subset": train_rhos,
                "held_out_subset": held_rhos,
            }
        )
    summary = {
        "rho_reliability": summarize(rel_sp),
        "rho_semantic_A": summarize(sem_a_sp),
        "rho_semantic_B": summarize(sem_b_sp),
    }
    train_summary = {
        "rho_reliability": summarize(train_rel),
        "rho_semantic_A": summarize(train_sem_a),
        "rho_semantic_B": summarize(train_sem_b),
        "n_sentences": int(train_mask.sum()),
    }
    held_summary = {
        "rho_reliability": summarize(held_rel),
        "rho_semantic_A": summarize(held_sem_a),
        "rho_semantic_B": summarize(held_sem_b),
        "n_sentences": int(held_mask.sum()),
    }
    perm_report = perm_report_train = perm_report_held = None
    nulls = None
    if n_perm > 0:
        print(f"\n[{label}] {n_perm} sentence-label permutations (all-gallery)...")
        nulls = permutation_null_means(
            r_a_list, r_b_list, r_t, n_perm, perm_seed, label=f"{label} all"
        )
        perm_report = perm_report_from_nulls(summary, nulls, n_perm, perm_seed)
        print(f"[{label}] permutation p, all-gallery:")
        for key, pval in perm_report["p_onesided"].items():
            print(f"  {key:18s} p={pval:.4g}")
        if int(train_mask.sum()) >= 3:
            print(f"[{label}] {n_perm} permutations (train-only)...")
            perm_report_train = perm_report_from_nulls(
                train_summary,
                permutation_null_means(
                    masked_rdm_list(r_a_list, train_mask),
                    masked_rdm_list(r_b_list, train_mask),
                    masked_rdm(r_t, train_mask),
                    n_perm,
                    perm_seed + 1,
                    label=f"{label} train",
                ),
                n_perm,
                perm_seed + 1,
            )
            print(f"[{label}] permutation p, train-only:")
            for key, pval in perm_report_train["p_onesided"].items():
                print(f"  {key:18s} p={pval:.4g}")
        if int(held_mask.sum()) >= 3:
            print(f"[{label}] {n_perm} permutations (held-out-only)...")
            perm_report_held = perm_report_from_nulls(
                held_summary,
                permutation_null_means(
                    masked_rdm_list(r_a_list, held_mask),
                    masked_rdm_list(r_b_list, held_mask),
                    masked_rdm(r_t, held_mask),
                    n_perm,
                    perm_seed + 2,
                    label=f"{label} held-out",
                ),
                n_perm,
                perm_seed + 2,
            )
            print(f"[{label}] permutation p, held-out-only:")
            for key, pval in perm_report_held["p_onesided"].items():
                print(f"  {key:18s} p={pval:.4g}")
    return {
        "summary": summary,
        "train_summary": train_summary,
        "held_summary": held_summary,
        "per_split": per_split,
        "rel_sp": rel_sp,
        "sem_a_sp": sem_a_sp,
        "sem_b_sp": sem_b_sp,
        "train_rel": train_rel,
        "train_sem_a": train_sem_a,
        "train_sem_b": train_sem_b,
        "held_rel": held_rel,
        "held_sem_a": held_sem_a,
        "held_sem_b": held_sem_b,
        "permutation_test": perm_report,
        "permutation_test_train": perm_report_train,
        "permutation_test_held_out": perm_report_held,
        "nulls": nulls,
        "r_t": r_t,
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    if not args.eegnet_init.exists():
        raise SystemExit(f"EEGNet checkpoint not found: {args.eegnet_init}")
    if args.n_splits < 1:
        raise SystemExit("--n-splits must be >= 1")
    if args.group_size < 1:
        raise SystemExit("--group-size must be >= 1")

    records = index_cache(args.cache_dir)
    keys = [SampleKey(subject_id, sent) for _, subject_id, sent in records]
    print(f"Cache {args.cache_dir} | recordings={len(records)}")

    encoder = EEGNetWordEncoder(embed_dim=128, dropout=0.25, normalize=True).to(device)
    payload = torch.load(args.eegnet_init, map_location=device, weights_only=False)
    encoder.load_state_dict(extract_eegnet_state_dict(payload))
    encoder.eval()
    print(f"Loaded EEGNet: {args.eegnet_init}")

    all_ds = WordLockedEegDataset(records, preload=False)
    vectors, subjects, sentences = encode_dataset(
        encoder, all_ds, device, batch_size=args.encode_batch_size
    )
    z_vectors = subject_zscore(vectors, subjects)
    print(f"Encoded {vectors.shape[0]} recordings, dim={vectors.shape[1]}")

    z_lookup_index: dict[tuple[str, int], np.ndarray] = {}
    subjects_per_sent: dict[int, set[str]] = defaultdict(set)
    path_for_sent: dict[int, Path] = {}
    for rec, z, subject_id, sent in zip(records, z_vectors, subjects, sentences):
        sid = str(subject_id)
        sent_idx = int(sent)
        z_lookup_index[(sid, sent_idx)] = np.asarray(z, dtype=np.float64)
        subjects_per_sent[sent_idx].add(sid)
        path_for_sent.setdefault(sent_idx, rec[0])

    all_subjects = sorted({str(s) for s in subjects.tolist()})
    n_subjects = len(all_subjects)
    if n_subjects != 2 * args.group_size:
        raise SystemExit(
            f"Need {2 * args.group_size} subjects for a {args.group_size}/{args.group_size} "
            f"split, found {n_subjects}: {all_subjects}"
        )
    print(f"Subjects ({n_subjects}): {', '.join(all_subjects)}")

    full_indices = sorted(
        sent for sent, subs in subjects_per_sent.items() if len(subs) == n_subjects
    )
    if len(full_indices) < 3:
        raise SystemExit(
            f"All-subject index gallery has {len(full_indices)} sentences; need at least 3."
        )

    train_keys, val_keys, test_keys = split_sample_keys(
        keys,
        split="within_subject",
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.eegnet_split_seed,
    )
    train_sents = {k.sentence_index for k in train_keys}
    heldout_sents = {k.sentence_index for k in val_keys} | {k.sentence_index for k in test_keys}

    gallery_texts, z_lookup, merged, train_mask, held_mask = merge_gallery_by_text(
        full_indices,
        path_for_sent,
        z_lookup_index,
        all_subjects,
        train_sents,
        heldout_sents,
    )
    n_gallery = len(gallery_texts)
    n_merged = sum(1 for item in merged if len(item["sentence_indices"]) > 1)
    n_pairs = n_gallery * (n_gallery - 1) // 2
    if n_gallery < 3:
        raise SystemExit(f"Merged unique-text gallery has {n_gallery} items; need at least 3.")
    print(
        f"Gallery: {len(full_indices)} all-{n_subjects} indices → {n_gallery} unique texts "
        f"({n_merged} merged duplicate strings, {n_pairs} pairs)"
    )
    for item in merged:
        if len(item["sentence_indices"]) > 1:
            print(f"  merged indices {item['sentence_indices']} split={item['split']}")
    print(
        f"EEGNet within_subject seed={args.eegnet_split_seed}: "
        f"gallery train={int(train_mask.sum())} held-out={int(held_mask.sum())} "
        f"mixed={int((~train_mask & ~held_mask).sum())}"
    )

    teachers = parse_rsa_teachers(args.teachers)
    print(f"Teachers: {', '.join(teachers)}")

    r_a_list: list[np.ndarray] = []
    r_b_list: list[np.ndarray] = []
    split_meta: list[dict] = []
    for split_i in range(args.n_splits):
        rng = np.random.default_rng(args.split_seed + split_i)
        order = all_subjects[:]
        rng.shuffle(order)
        group_a = sorted(order[: args.group_size])
        group_b = sorted(order[args.group_size :])
        proto_a = sentence_prototypes(n_gallery, group_a, z_lookup)
        proto_b = sentence_prototypes(n_gallery, group_b, z_lookup)
        r_a = cosine_rdm(proto_a)
        r_b = cosine_rdm(proto_b)
        r_a_list.append(r_a)
        r_b_list.append(r_b)
        rel = spearman_fast(upper_tri(r_a), upper_tri(r_b))
        split_meta.append(
            {
                "split": split_i,
                "seed": args.split_seed + split_i,
                "group_a": group_a,
                "group_b": group_b,
                "rho_reliability": rel,
            }
        )
        print(f"split {split_i:02d}  rel={rel:+.4f}")

    by_teacher: dict[str, dict] = {}
    primary = teachers[0]
    args.plot_dir.mkdir(parents=True, exist_ok=True)
    for ti, teacher in enumerate(teachers):
        print(f"\n===== Teacher {teacher} =====")
        emb = encode_teacher_matrix(
            gallery_texts, teacher, device, batch_size=args.text_batch_size
        )
        r_t = cosine_rdm(emb)
        scored = score_teacher_rsa(
            r_a_list,
            r_b_list,
            r_t,
            train_mask,
            held_mask,
            args.n_permutations,
            args.perm_seed + 100 * ti,
            label=teacher,
        )
        print_rsa_block(
            f"Split-half RSA all-gallery vs {teacher} (n={args.n_splits}, Spearman)",
            scored["summary"],
        )
        print_rsa_block(f"Train-only gallery vs {teacher}", scored["train_summary"])
        print_rsa_block(f"Held-out-only gallery vs {teacher}", scored["held_summary"])
        suffix = "" if len(teachers) == 1 else f"_{teacher}"
        dist_path = args.plot_dir / f"rhos_over_splits{suffix}.png"
        plot_rho_distributions(
            np.asarray(scored["rel_sp"]),
            np.asarray(scored["sem_a_sp"]),
            np.asarray(scored["sem_b_sp"]),
            dist_path,
            title=f"All-gallery split-half RSA vs {teacher}",
        )
        print(f"Wrote {dist_path}")
        split_path = args.plot_dir / f"rhos_train_vs_heldout{suffix}.png"
        plot_train_vs_heldout(
            np.asarray(scored["train_rel"]),
            np.asarray(scored["train_sem_a"]),
            np.asarray(scored["train_sem_b"]),
            np.asarray(scored["held_rel"]),
            np.asarray(scored["held_sem_a"]),
            np.asarray(scored["held_sem_b"]),
            split_path,
        )
        print(f"Wrote {split_path}")
        rdm_path = args.plot_dir / f"rdm_example_split0{suffix}.png"
        plot_example_rdms(r_a_list[0], r_b_list[0], r_t, rdm_path, text_label=teacher)
        print(f"Wrote {rdm_path}")
        if scored["permutation_test"] is not None and scored["nulls"] is not None:
            perm_path = args.plot_dir / f"perm_null{suffix}.png"
            plot_perm_null(scored["permutation_test"]["observed_mean"], scored["nulls"], perm_path)
            print(f"Wrote {perm_path}")
        by_teacher[teacher] = {
            "summary_spearman": scored["summary"],
            "permutation_test": scored["permutation_test"],
            "permutation_test_train": scored["permutation_test_train"],
            "permutation_test_held_out": scored["permutation_test_held_out"],
            "train_subset": scored["train_summary"],
            "held_out_subset": scored["held_summary"],
            "splits": scored["per_split"],
        }

    primary_block = by_teacher[primary]
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "eegnet_init": str(args.eegnet_init),
        "cache_dir": str(args.cache_dir),
        "teachers": teachers,
        "primary_teacher": primary,
        "n_recordings": int(vectors.shape[0]),
        "embed_dim": int(vectors.shape[1]),
        "subjects": all_subjects,
        "n_subjects": n_subjects,
        "group_size": args.group_size,
        "n_splits": args.n_splits,
        "split_seed": args.split_seed,
        "gallery_n_all18_indices": len(full_indices),
        "gallery_n_sentences": n_gallery,
        "gallery_n_unique_texts": n_gallery,
        "gallery_n_merged_duplicate_strings": n_merged,
        "gallery_n_pairs": n_pairs,
        "gallery_sentence_indices": full_indices,
        "gallery_merged": [
            {"sentence_indices": item["sentence_indices"], "split": item["split"]}
            for item in merged
        ],
        "correlation_primary": "spearman",
        "summary_spearman": primary_block["summary_spearman"],
        "permutation_test": primary_block["permutation_test"],
        "permutation_test_train": primary_block["permutation_test_train"],
        "permutation_test_held_out": primary_block["permutation_test_held_out"],
        "eegnet_within_subject": {
            "val_fraction": args.val_fraction,
            "test_fraction": args.test_fraction,
            "split_seed": args.eegnet_split_seed,
            "train_subset": primary_block["train_subset"],
            "held_out_subset": primary_block["held_out_subset"],
        },
        "splits": split_meta,
        "by_teacher": by_teacher,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(jsonable(report), indent=2), encoding="utf-8")
    print(f"\nWrote {args.output_json}")


if __name__ == "__main__":
    main()
