#!/usr/bin/env python3
"""Diagnostic gate: does cached EEG carry sentence identity?

Builds one vector per (subject, sentence) by mean-pooling node features over
electrodes then over fixations. Then reports:

  - mean cosine: same sentence / diff sentence (with and without subject z-score)
  - AUROC: can cosine rank same-sentence pairs above different-sentence pairs?
  - cross-subject nearest-neighbor retrieval@1 by sentence_index (+ chance)

Success bar (from Stage-3 plan): subject-z-scored AUROC >= ~0.65 and/or
cross-subject NN@1 clearly above chance. Near 0.5 / chance => features are
sentence-blind; do not keep training CLIP on this cache.

Examples:
  python probe_sentence_signal.py --cache-dir ../datasets/cache \\
      --output-json ../reports/probe_36d.json
  python probe_sentence_signal.py --cache-dir ../datasets/cache_bandpowers \\
      --output-json ../reports/probe_bandpowers.json
  python probe_sentence_signal.py --cache-dir ../datasets/cache_raw \\
      --checkpoint ../checkpoints/stage_3/best.pt \\
      --output-json ../reports/probe_stage_3_trained.json
  python probe_sentence_signal.py --cache-dir ../datasets/cache_word_locked \\
      --output-json ../reports/probe_word_locked.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Same-sentence diagnostic probe on cached node features.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
        help="Directory of {subject}_{sentence:04d}.npz files.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="If set, treat --cache-dir as Stage-3 raw cache (eeg+bandpowers) and "
        "build node features with the trained CNN. Does not write a new cache.",
    )
    parser.add_argument(
        "--raw-epochs",
        action="store_true",
        help="Pool raw eeg/bandpowers (no CNN). Auto-enabled if .npz has eeg but "
        "no node_features and --checkpoint is unset.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for --checkpoint CNN forward (default: cuda if available).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="within_subject",
        choices=["within_subject", "mixed_subject", "loso"],
        help="Split used to fit train-only bandpower z-score when --checkpoint is set.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--held-out-subject", type=str, default=None)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--max-sentences-per-subject", type=int, default=None)
    parser.add_argument(
        "--max-neg-pairs",
        type=int,
        default=200_000,
        help="Subsample different-sentence pairs for AUROC if denser than this.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional JSON summary path.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _npz_str(value: np.ndarray | str) -> str:
    if isinstance(value, np.ndarray):
        return str(value.item())
    return str(value)


def sentence_vector_from_npz(node_features: np.ndarray) -> np.ndarray:
    """(T, electrodes, F) -> (F,) electrode-mean then fixation-mean."""
    if node_features.ndim != 3:
        raise ValueError(f"Expected (T, electrodes, F), got {node_features.shape}")
    return node_features.mean(axis=1).mean(axis=0).astype(np.float64)


def _n400_slice() -> slice:
    from word_locked_epochs import ONSET_INDEX, ms_to_samples

    start = ONSET_INDEX + ms_to_samples(300)
    stop = ONSET_INDEX + ms_to_samples(500)
    return slice(start, stop)


def pool_n400_topography(eeg: np.ndarray) -> np.ndarray:
    """Mean amplitude 300–500 ms after first landing, then mean over words → (105,)."""
    if eeg.ndim != 3:
        raise ValueError(f"Expected (T, electrodes, L), got {eeg.shape}")
    window = eeg[:, :, _n400_slice()]
    return window.mean(axis=(0, 2)).astype(np.float64)


def pool_full_epoch_erp(eeg: np.ndarray) -> np.ndarray:
    """Mean over words and electrodes → (L,) average ERP."""
    if eeg.ndim != 3:
        raise ValueError(f"Expected (T, electrodes, L), got {eeg.shape}")
    return eeg.mean(axis=(0, 1)).astype(np.float64)


def pool_bandpowers_sentence(bandpowers: np.ndarray) -> np.ndarray:
    """Mean over words and electrodes → (4,)."""
    if bandpowers.ndim != 3:
        raise ValueError(f"Expected (T, electrodes, 4), got {bandpowers.shape}")
    return bandpowers.mean(axis=(0, 1)).astype(np.float64)


def peek_cache_has_raw_eeg(cache_dir: Path) -> bool:
    path = next(cache_dir.glob("*.npz"), None)
    if path is None:
        return False
    payload = np.load(path, allow_pickle=False)
    return "eeg" in payload and "node_features" not in payload


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, eps)


def subject_zscore(vectors: np.ndarray, subjects: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score each feature dim within each subject."""
    out = vectors.copy()
    for subject_id in np.unique(subjects):
        mask = subjects == subject_id
        block = out[mask]
        mean = block.mean(axis=0, keepdims=True)
        std = block.std(axis=0, keepdims=True)
        out[mask] = (block - mean) / np.maximum(std, eps)
    return out


def binary_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """
    AUROC via Mann–Whitney U (no sklearn).

    Equivalent to P(score_pos > score_neg) + 0.5 P(equal).
    """
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        return float("nan")

    all_scores = np.concatenate([pos, neg])
    order = np.argsort(all_scores, kind="mergesort")
    sorted_scores = all_scores[order]
    ranks = np.empty(len(all_scores), dtype=np.float64)

    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        # Ranks are 1-based: positions i..j-1 -> ranks (i+1)..j
        avg = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg
        i = j

    n_pos = float(pos.size)
    n_neg = float(neg.size)
    pos_rank_sum = float(ranks[: pos.size].sum())
    u = pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0
    return float(u / (n_pos * n_neg))


def load_sentence_matrix(
    cache_dir: Path,
    max_subjects: int | None,
    max_sentences_per_subject: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Returns:
        vectors (N, F), subjects (N,), sentence_indices (N,), feature_dim
    """
    paths = sorted(cache_dir.glob("*.npz"))
    if not paths:
        raise SystemExit(f"No .npz files in {cache_dir}")

    by_subject: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        by_subject[path.name.split("_", 1)[0]].append(path)

    subject_ids = sorted(by_subject.keys())
    if max_subjects is not None:
        subject_ids = subject_ids[:max_subjects]

    vectors: list[np.ndarray] = []
    subjects: list[str] = []
    sentence_indices: list[int] = []
    feature_dim: int | None = None

    for subject_id in tqdm(subject_ids, desc="Loading"):
        sentence_paths = sorted(by_subject[subject_id])
        if max_sentences_per_subject is not None:
            sentence_paths = sentence_paths[:max_sentences_per_subject]
        for path in sentence_paths:
            payload = np.load(path, allow_pickle=False)
            vec = sentence_vector_from_npz(payload["node_features"].astype(np.float32))
            if feature_dim is None:
                feature_dim = int(vec.shape[0])
            elif vec.shape[0] != feature_dim:
                raise ValueError(f"Dim mismatch in {path.name}")
            vectors.append(vec)
            subjects.append(_npz_str(payload["subject_id"]).upper())
            sentence_indices.append(int(payload["sentence_index"]))

    if feature_dim is None or not vectors:
        raise SystemExit("No samples loaded.")

    return (
        np.stack(vectors, axis=0),
        np.asarray(subjects),
        np.asarray(sentence_indices, dtype=np.int64),
        feature_dim,
    )


def load_raw_epoch_views(
    cache_dir: Path,
    max_subjects: int | None,
    max_sentences_per_subject: int | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """
    Pool word-locked (or any raw eeg+bandpowers) caches without a CNN.

    Returns:
        subjects (N,), sentence_indices (N,), views {name: (N, F)}
    """
    paths = sorted(cache_dir.glob("*.npz"))
    if not paths:
        raise SystemExit(f"No .npz files in {cache_dir}")

    by_subject: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        by_subject[path.name.split("_", 1)[0]].append(path)

    subject_ids = sorted(by_subject.keys())
    if max_subjects is not None:
        subject_ids = subject_ids[:max_subjects]

    subjects: list[str] = []
    sentence_indices: list[int] = []
    n400: list[np.ndarray] = []
    full_erp: list[np.ndarray] = []
    bands_pool: list[np.ndarray] = []

    n400_sl = _n400_slice()
    print(
        f"Raw-epoch probe (no CNN) | N400 samples [{n400_sl.start}:{n400_sl.stop}] "
        f"(300–500 ms after first landing)"
    )

    for subject_id in tqdm(subject_ids, desc="Loading raw epochs"):
        sentence_paths = sorted(by_subject[subject_id])
        if max_sentences_per_subject is not None:
            sentence_paths = sentence_paths[:max_sentences_per_subject]
        for path in sentence_paths:
            payload = np.load(path, allow_pickle=False)
            if "eeg" not in payload:
                raise SystemExit(
                    f"{path.name} has no eeg array. "
                    "Point --cache-dir at datasets/cache_word_locked (or cache_raw)."
                )
            eeg = payload["eeg"].astype(np.float32)
            n400.append(pool_n400_topography(eeg))
            full_erp.append(pool_full_epoch_erp(eeg))
            if "bandpowers" in payload:
                bands_pool.append(pool_bandpowers_sentence(payload["bandpowers"].astype(np.float32)))
            subjects.append(_npz_str(payload["subject_id"]).upper())
            sentence_indices.append(int(payload["sentence_index"]))

    if not n400:
        raise SystemExit("No samples loaded.")

    views = {
        "n400_mean_amplitude": np.stack(n400, axis=0),
        "full_epoch_erp": np.stack(full_erp, axis=0),
    }
    if len(bands_pool) == len(n400):
        views["bandpowers_pool"] = np.stack(bands_pool, axis=0)
    return (
        np.asarray(subjects),
        np.asarray(sentence_indices, dtype=np.int64),
        views,
    )


def _fit_train_bandpower_stats(
    paths: list[Path],
    train_keys: set,
    eps: float = 1e-8,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-subject mean/std of bandpowers on train keys only (matches Stage-3 training)."""
    from dataset import SampleKey

    by_subject: dict[str, list[np.ndarray]] = {}
    for path in tqdm(paths, desc="Bandpower stats (train)"):
        payload = np.load(path, allow_pickle=False)
        if "bandpowers" not in payload:
            continue
        subject_id = _npz_str(payload["subject_id"]).upper()
        sent_idx = int(payload["sentence_index"])
        if SampleKey(subject_id, sent_idx) not in train_keys:
            continue
        bands = payload["bandpowers"].astype(np.float32)
        by_subject.setdefault(subject_id, []).append(bands.reshape(-1, bands.shape[-1]))

    stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for subject_id, chunks in by_subject.items():
        stacked = np.concatenate(chunks, axis=0)
        mean = stacked.mean(axis=0).astype(np.float32)
        std = np.maximum(stacked.std(axis=0).astype(np.float32), eps)
        stats[subject_id] = (mean, std)
    if not stats:
        raise SystemExit("Could not fit train bandpower stats (empty train split?).")
    return stats


def load_trained_sentence_matrix(
    cache_dir: Path,
    checkpoint: Path,
    *,
    device: torch.device,
    max_subjects: int | None,
    max_sentences_per_subject: int | None,
    split: str,
    val_fraction: float,
    test_fraction: float,
    split_seed: int,
    held_out_subject: str | None,
    cnn_chunk: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Forward the trained CNN on cache_raw in memory.

    Node features = concat(train-only subject_z(bandpowers), CNN(eeg)).
    Pooled to one vector per (subject, sentence). No new files are written.
    """
    import torch

    from dataset import SampleKey, split_sample_keys
    from evaluate import load_brain_model

    paths = sorted(cache_dir.glob("*.npz"))
    if not paths:
        raise SystemExit(f"No .npz files in {cache_dir}")

    by_subject: dict[str, list[Path]] = defaultdict(list)
    keys: list[SampleKey] = []
    for path in paths:
        subject_id = path.name.split("_", 1)[0].upper()
        by_subject[subject_id].append(path)
        sent_idx = int(path.stem.split("_")[1])
        keys.append(SampleKey(subject_id, sent_idx))

    subject_ids = sorted(by_subject.keys())
    if max_subjects is not None:
        allowed = set(subject_ids[:max_subjects])
        keys = [k for k in keys if k.subject_id in allowed]
        subject_ids = subject_ids[:max_subjects]
        paths = [p for p in paths if p.name.split("_", 1)[0].upper() in allowed]

    held_out = (held_out_subject or "").upper() or None
    train_keys, _, _ = split_sample_keys(
        keys,
        split=split,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=split_seed,
        held_out_subject=held_out,
    )
    print(
        f"Train-only bandpower z-score: split={split} "
        f"train_keys={len(train_keys)} / {len(keys)}"
    )
    band_stats = _fit_train_bandpower_stats(paths, set(train_keys))

    model = load_brain_model(checkpoint, feature_dim=36, device=device)
    if not model.config.use_cnn_frontend or model.cnn_encoder is None:
        raise SystemExit(f"Checkpoint has no CNN frontend: {checkpoint}")
    model.eval()

    vectors: list[np.ndarray] = []
    subjects: list[str] = []
    sentence_indices: list[int] = []
    feature_dim: int | None = None

    encode_paths: list[Path] = []
    for subject_id in subject_ids:
        sentence_paths = sorted(by_subject[subject_id])
        if max_sentences_per_subject is not None:
            sentence_paths = sentence_paths[:max_sentences_per_subject]
        encode_paths.extend(sentence_paths)

    for path in tqdm(encode_paths, desc="CNN node features"):
        payload = np.load(path, allow_pickle=False)
        if "eeg" not in payload or "bandpowers" not in payload:
            raise SystemExit(
                f"{path.name} is not a raw cache file (need eeg + bandpowers). "
                "Point --cache-dir at datasets/cache_raw when using --checkpoint."
            )
        subject_id = _npz_str(payload["subject_id"]).upper()
        eeg = payload["eeg"].astype(np.float32)
        bands = payload["bandpowers"].astype(np.float32)
        if subject_id in band_stats:
            mean, std = band_stats[subject_id]
            bands = (bands - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)

        parts: list[np.ndarray] = []
        n_fix = int(eeg.shape[0])
        with torch.no_grad():
            for start in range(0, n_fix, cnn_chunk):
                sl = slice(start, min(start + cnn_chunk, n_fix))
                eeg_t = torch.from_numpy(eeg[sl]).to(device)
                band_t = torch.from_numpy(bands[sl]).to(device)
                nodes = model.build_node_features(eeg_t, band_t)
                parts.append(nodes.cpu().numpy())
        node_features = np.concatenate(parts, axis=0)
        vec = sentence_vector_from_npz(node_features)
        if feature_dim is None:
            feature_dim = int(vec.shape[0])
        elif vec.shape[0] != feature_dim:
            raise ValueError(f"Dim mismatch in {path.name}")
        vectors.append(vec)
        subjects.append(subject_id)
        sentence_indices.append(int(payload["sentence_index"]))

    if feature_dim is None or not vectors:
        raise SystemExit("No samples encoded.")
    return (
        np.stack(vectors, axis=0),
        np.asarray(subjects),
        np.asarray(sentence_indices, dtype=np.int64),
        feature_dim,
    )


def pair_scores(
    vectors: np.ndarray,
    subjects: np.ndarray,
    sentence_indices: np.ndarray,
    max_neg_pairs: int,
    seed: int,
) -> dict[str, float | int]:
    """Cosine pair stats + AUROC for same-sentence (diff-subject) vs diff-sentence."""
    x = l2_normalize(vectors, axis=1)
    n = x.shape[0]
    sims = x @ x.T
    iu = np.triu_indices(n, k=1)
    i0, i1 = iu[0], iu[1]

    same_subject = subjects[i0] == subjects[i1]
    same_sentence = sentence_indices[i0] == sentence_indices[i1]

    mask_same_sent = same_sentence & ~same_subject
    mask_diff_sent_same_subj = ~same_sentence & same_subject
    mask_diff_sent_diff_subj = ~same_sentence & ~same_subject
    mask_diff_sent = ~same_sentence

    pair_sims = sims[iu]
    pos = pair_sims[mask_same_sent]
    neg_all = pair_sims[mask_diff_sent]

    rng = np.random.default_rng(seed)
    if neg_all.size > max_neg_pairs:
        neg = neg_all[rng.choice(neg_all.size, size=max_neg_pairs, replace=False)]
    else:
        neg = neg_all

    # Cross-subject NN@1
    correct = 0
    total = 0
    unique_sentences = len(set(sentence_indices.tolist()))
    for q in range(n):
        other = np.where(subjects != subjects[q])[0]
        if other.size == 0:
            continue
        nn = other[int(np.argmax(sims[q, other]))]
        total += 1
        if sentence_indices[nn] == sentence_indices[q]:
            correct += 1

    return {
        "n_samples": n,
        "n_unique_sentences": unique_sentences,
        "n_same_sentence_diff_subject_pairs": int(mask_same_sent.sum()),
        "n_diff_sentence_same_subject_pairs": int(mask_diff_sent_same_subj.sum()),
        "n_diff_sentence_diff_subject_pairs": int(mask_diff_sent_diff_subj.sum()),
        "mean_cosine_same_sentence_diff_subject": (
            float(pos.mean()) if pos.size else float("nan")
        ),
        "mean_cosine_diff_sentence_same_subject": (
            float(pair_sims[mask_diff_sent_same_subj].mean())
            if mask_diff_sent_same_subj.any()
            else float("nan")
        ),
        "mean_cosine_diff_sentence_diff_subject": (
            float(pair_sims[mask_diff_sent_diff_subj].mean())
            if mask_diff_sent_diff_subj.any()
            else float("nan")
        ),
        "auroc_same_vs_diff_sentence": binary_auroc(pos, neg),
        "cross_subject_nn_retrieval_top1": correct / total if total else float("nan"),
        "cross_subject_nn_chance": 1.0 / unique_sentences if unique_sentences else float("nan"),
        "cross_subject_nn_n": total,
        "delta_same_minus_diff_cross": (
            float(pos.mean() - pair_sims[mask_diff_sent_diff_subj].mean())
            if pos.size and mask_diff_sent_diff_subj.any()
            else float("nan")
        ),
    }


def gate_verdict(auroc: float, nn_top1: float, nn_chance: float) -> str:
    """Primary gate is AUROC; NN@1 is supporting evidence only."""
    if np.isnan(auroc):
        return "inconclusive (empty pairs)"
    nn_lift = nn_top1 / nn_chance if nn_chance > 0 else float("nan")
    if auroc >= 0.65 and (np.isnan(nn_lift) or nn_lift >= 2.0):
        return (
            "PASS — sentence signal detectable; "
            "proceed to multi-positive CLIP / better front-end"
        )
    if auroc >= 0.55:
        return (
            "WEAK — some pairwise sentence signal; "
            "try multi-positive + subject-norm before big recache"
        )
    if auroc < 0.55 and not np.isnan(nn_lift) and nn_lift >= 2.0:
        return (
            "WEAK/MIXED — AUROC near chance but NN@1 > 2× chance; "
            "re-check on full cache before deciding"
        )
    return (
        "FAIL — near chance; do not keep CLIP on this representation; "
        "change features/task"
    )


def print_block(title: str, stats: dict[str, float | int]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"Samples: {stats['n_samples']} | "
        f"unique sentences: {stats['n_unique_sentences']}"
    )
    print(
        f"Same sentence, diff subject:  mean cos={stats['mean_cosine_same_sentence_diff_subject']:.4f} "
        f"(pairs={stats['n_same_sentence_diff_subject_pairs']})"
    )
    print(
        f"Diff  sentence, same subject: mean cos={stats['mean_cosine_diff_sentence_same_subject']:.4f} "
        f"(pairs={stats['n_diff_sentence_same_subject_pairs']})"
    )
    print(
        f"Diff  sentence, diff subject: mean cos={stats['mean_cosine_diff_sentence_diff_subject']:.4f} "
        f"(pairs={stats['n_diff_sentence_diff_subject_pairs']})"
    )
    print(
        f"Δ (same − diff cross):        {stats['delta_same_minus_diff_cross']:.4f}"
    )
    print(f"AUROC (same vs diff sentence): {stats['auroc_same_vs_diff_sentence']:.4f}")
    print(
        f"Cross-subject NN retrieval@1: {stats['cross_subject_nn_retrieval_top1']:.4f} "
        f"(chance≈{stats['cross_subject_nn_chance']:.4f}, n={stats['cross_subject_nn_n']})"
    )
    print(
        "Gate: "
        + gate_verdict(
            float(stats["auroc_same_vs_diff_sentence"]),
            float(stats["cross_subject_nn_retrieval_top1"]),
            float(stats["cross_subject_nn_chance"]),
        )
    )


def run_probe_on_vectors(
    vectors: np.ndarray,
    subjects: np.ndarray,
    sentence_indices: np.ndarray,
    *,
    max_neg_pairs: int,
    seed: int,
    view_name: str | None = None,
) -> tuple[dict[str, float | int], dict[str, float | int]]:
    prefix = f"{view_name} / " if view_name else ""
    raw_stats = pair_scores(
        vectors, subjects, sentence_indices, max_neg_pairs=max_neg_pairs, seed=seed
    )
    print_block(f"{prefix}Raw pooled features (no subject norm)", raw_stats)
    z_vectors = subject_zscore(vectors, subjects)
    z_stats = pair_scores(
        z_vectors, subjects, sentence_indices, max_neg_pairs=max_neg_pairs, seed=seed
    )
    print_block(f"{prefix}Subject z-scored features (diagnostic gate)", z_stats)
    return raw_stats, z_stats


def main() -> None:
    args = parse_args()
    if not args.cache_dir.is_dir():
        raise SystemExit(f"Not a directory: {args.cache_dir}")

    use_raw_epochs = bool(args.raw_epochs)
    if args.checkpoint is None and not use_raw_epochs and peek_cache_has_raw_eeg(args.cache_dir):
        use_raw_epochs = True
        print("Detected raw eeg cache without node_features; pooling epochs (no CNN).")

    if args.checkpoint is not None:
        import torch

        if not args.checkpoint.is_file():
            raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
        device = torch.device(
            args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"Device: {device}")
        print(f"Checkpoint: {args.checkpoint.resolve()}")
        vectors, subjects, sentence_indices, feature_dim = load_trained_sentence_matrix(
            args.cache_dir,
            args.checkpoint,
            device=device,
            max_subjects=args.max_subjects,
            max_sentences_per_subject=args.max_sentences_per_subject,
            split=args.split,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            split_seed=args.split_seed,
            held_out_subject=args.held_out_subject,
        )
        source = (
            f"trained CNN + train-only z(bandpowers) from {args.cache_dir.resolve()} "
            f"(not written to disk)"
        )
        print(f"Source: {source}")
        print(f"Feature dim: {feature_dim}")
        raw_stats, z_stats = run_probe_on_vectors(
            vectors,
            subjects,
            sentence_indices,
            max_neg_pairs=args.max_neg_pairs,
            seed=args.seed,
        )
        views_payload = None
        primary_z = z_stats
        primary_name = "cnn_nodes"
    elif use_raw_epochs:
        subjects, sentence_indices, views = load_raw_epoch_views(
            args.cache_dir,
            args.max_subjects,
            args.max_sentences_per_subject,
        )
        source = f"raw-epoch pooling (no CNN) from {args.cache_dir.resolve()}"
        print(f"Source: {source}")
        views_payload = {}
        primary_z = None
        primary_name = "n400_mean_amplitude"
        for name, matrix in views.items():
            print(f"\n----- view: {name}  dim={matrix.shape[1]} -----")
            raw_stats, z_stats = run_probe_on_vectors(
                matrix,
                subjects,
                sentence_indices,
                max_neg_pairs=args.max_neg_pairs,
                seed=args.seed,
                view_name=name,
            )
            views_payload[name] = {
                "feature_dim": int(matrix.shape[1]),
                "raw": raw_stats,
                "subject_zscore": z_stats,
                "gate_verdict_subject_zscore": gate_verdict(
                    float(z_stats["auroc_same_vs_diff_sentence"]),
                    float(z_stats["cross_subject_nn_retrieval_top1"]),
                    float(z_stats["cross_subject_nn_chance"]),
                ),
            }
            if name == primary_name:
                primary_z = z_stats
        if primary_z is None:
            first = next(iter(views_payload))
            primary_name = first
            primary_z = views_payload[first]["subject_zscore"]
        raw_stats = views_payload[primary_name]["raw"]
        z_stats = primary_z
        feature_dim = int(views[primary_name].shape[1])
    else:
        vectors, subjects, sentence_indices, feature_dim = load_sentence_matrix(
            args.cache_dir,
            args.max_subjects,
            args.max_sentences_per_subject,
        )
        source = str(args.cache_dir.resolve())
        print(f"Source: {source}")
        print(f"Feature dim: {feature_dim}")
        raw_stats, z_stats = run_probe_on_vectors(
            vectors,
            subjects,
            sentence_indices,
            max_neg_pairs=args.max_neg_pairs,
            seed=args.seed,
        )
        views_payload = None
        primary_z = z_stats
        primary_name = "node_features"

    print("\n=== Decision ===")
    if use_raw_epochs and args.checkpoint is None:
        print(
            f"Primary gate is subject-z-scored **{primary_name}** "
            "(300–500 ms mean amplitude). "
            "PASS => train CLIP on this word-locked cache. "
            "FAIL => do not run sbatch_train.sh; change windows/encoder/task."
        )
    else:
        print(
            "Primary gate uses the subject z-scored block. "
            "PASS => multi-positive training is justified. "
            "FAIL => recache raw EEG + trainable CNN (or change task), not more CLIP epochs."
        )

    if args.output_json is not None:
        payload = {
            "cache_dir": str(args.cache_dir.resolve()),
            "checkpoint": None if args.checkpoint is None else str(args.checkpoint.resolve()),
            "source": source,
            "primary_view": primary_name,
            "feature_dim": feature_dim,
            "raw": raw_stats,
            "subject_zscore": z_stats,
            "gate_verdict_subject_zscore": gate_verdict(
                float(primary_z["auroc_same_vs_diff_sentence"]),
                float(primary_z["cross_subject_nn_retrieval_top1"]),
                float(primary_z["cross_subject_nn_chance"]),
            ),
        }
        if views_payload is not None:
            payload["views"] = views_payload
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote {args.output_json}")


if __name__ == "__main__":
    main()
