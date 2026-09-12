#!/usr/bin/env python3
"""Inspect cosine similarity of cached fixation-graph node features.

Each fixation is summarized by mean-pooling node features over electrodes:
    node_features[t]: (n_electrodes, F) -> vector (F,)
Each sentence sample is summarized by mean-pooling those fixation vectors:
    (T, F) -> sentence vector (F,)

Reports:
  Fixation-level (subject structure):
    - per-subject mean pairwise cosine among fixations
    - between-subject centroid cosine matrix
    - optional cross-subject pairwise cosine

  Sentence-level (retrieval feasibility on raw pooled features):
    - same sentence_index, different subjects (should be HIGH if sentence ID is in the features)
    - different sentence_index, same subject
    - different sentence_index, different subjects
    - cross-subject nearest-neighbor retrieval@1 by sentence_index

Works with any cache whose .npz files match dataset.py's layout, e.g.
  --cache-dir ../datasets/cache
  --cache-dir ../datasets/cache_bandpowers
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm


@dataclass
class SentenceRecord:
    subject_id: str
    sentence_index: int
    fixation_vectors: np.ndarray  # (T, F)
    sentence_vector: np.ndarray  # (F,)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cosine-similarity inspection of cached fixation/sentence graphs.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
        help="Directory of {subject}_{sentence:04d}.npz files.",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Optional cap on number of subjects (sorted by id).",
    )
    parser.add_argument(
        "--max-sentences-per-subject",
        type=int,
        default=None,
        help="Optional cap on sentences loaded per subject.",
    )
    parser.add_argument(
        "--cross-pairwise",
        action="store_true",
        help="Also compute mean pairwise cosine across different subjects' fixations.",
    )
    parser.add_argument(
        "--max-fixations-for-cross",
        type=int,
        default=5000,
        help="If --cross-pairwise, subsample this many fixations total.",
    )
    parser.add_argument(
        "--skip-fixation",
        action="store_true",
        help="Skip fixation/subject section; only run sentence-level analysis.",
    )
    parser.add_argument(
        "--skip-sentence",
        action="store_true",
        help="Skip sentence-level analysis.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write a JSON summary.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _npz_str(value: np.ndarray | str) -> str:
    if isinstance(value, np.ndarray):
        return str(value.item())
    return str(value)


def fixation_vectors_from_sample(node_features: np.ndarray) -> np.ndarray:
    """(T, electrodes, F) -> (T, F) mean over electrodes."""
    if node_features.ndim != 3:
        raise ValueError(f"Expected (T, electrodes, F), got {node_features.shape}")
    return node_features.mean(axis=1).astype(np.float64)


def l2_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, eps)


def mean_pairwise_cosine(vectors: np.ndarray) -> float:
    n = vectors.shape[0]
    if n < 2:
        return float("nan")
    x = l2_normalize(vectors, axis=1)
    sims = x @ x.T
    iu = np.triu_indices(n, k=1)
    return float(sims[iu].mean())


def load_sentence_records(
    cache_dir: Path,
    max_subjects: int | None,
    max_sentences_per_subject: int | None,
) -> tuple[list[SentenceRecord], int]:
    paths = sorted(cache_dir.glob("*.npz"))
    if not paths:
        raise SystemExit(f"No .npz files in {cache_dir}")

    by_subject_paths: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        by_subject_paths[path.name.split("_", 1)[0]].append(path)

    subject_ids = sorted(by_subject_paths.keys())
    if max_subjects is not None:
        subject_ids = subject_ids[:max_subjects]

    records: list[SentenceRecord] = []
    feature_dim: int | None = None

    for subject_id in tqdm(subject_ids, desc="Loading cache"):
        sentence_paths = sorted(by_subject_paths[subject_id])
        if max_sentences_per_subject is not None:
            sentence_paths = sentence_paths[:max_sentences_per_subject]

        for path in sentence_paths:
            payload = np.load(path, allow_pickle=False)
            node_features = payload["node_features"].astype(np.float32)
            fix_vecs = fixation_vectors_from_sample(node_features)
            if fix_vecs.shape[0] < 1:
                continue
            if feature_dim is None:
                feature_dim = int(fix_vecs.shape[1])
            elif fix_vecs.shape[1] != feature_dim:
                raise ValueError(
                    f"Feature dim mismatch in {path.name}: "
                    f"{fix_vecs.shape[1]} vs {feature_dim}"
                )
            records.append(
                SentenceRecord(
                    subject_id=_npz_str(payload["subject_id"]).upper(),
                    sentence_index=int(payload["sentence_index"]),
                    fixation_vectors=fix_vecs,
                    sentence_vector=fix_vecs.mean(axis=0),
                )
            )

    if feature_dim is None or not records:
        raise SystemExit("No samples loaded.")
    return records, feature_dim


def records_to_subject_fixations(
    records: list[SentenceRecord],
) -> dict[str, np.ndarray]:
    by_subject: dict[str, list[np.ndarray]] = defaultdict(list)
    for rec in records:
        by_subject[rec.subject_id].append(rec.fixation_vectors)
    return {s: np.concatenate(chunks, axis=0) for s, chunks in by_subject.items()}


def between_subject_centroid_matrix(
    subject_vectors: dict[str, np.ndarray],
) -> tuple[list[str], np.ndarray]:
    subjects = sorted(subject_vectors.keys())
    centroids = np.stack([subject_vectors[s].mean(axis=0) for s in subjects], axis=0)
    centroids = l2_normalize(centroids, axis=1)
    return subjects, centroids @ centroids.T


def mean_cross_subject_pairwise(
    subject_vectors: dict[str, np.ndarray],
    max_fixations: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    subjects = sorted(subject_vectors.keys())
    if len(subjects) < 2:
        return float("nan")

    per = max(1, max_fixations // len(subjects))
    sampled: list[np.ndarray] = []
    labels: list[int] = []
    for idx, subject_id in enumerate(subjects):
        vecs = subject_vectors[subject_id]
        take = min(per, vecs.shape[0])
        choice = rng.choice(vecs.shape[0], size=take, replace=False)
        sampled.append(vecs[choice])
        labels.extend([idx] * take)

    x = l2_normalize(np.concatenate(sampled, axis=0), axis=1)
    y = np.asarray(labels, dtype=np.int64)
    sims = x @ x.T
    iu = np.triu_indices(x.shape[0], k=1)
    vals = sims[iu][y[iu[0]] != y[iu[1]]]
    return float(vals.mean()) if vals.size else float("nan")


def analyze_sentences(records: list[SentenceRecord]) -> dict:
    subjects = np.array([r.subject_id for r in records])
    sent_ids = np.array([r.sentence_index for r in records], dtype=np.int64)
    vectors = l2_normalize(np.stack([r.sentence_vector for r in records], axis=0), axis=1)
    n = vectors.shape[0]
    sims = vectors @ vectors.T
    iu = np.triu_indices(n, k=1)
    i0, i1 = iu[0], iu[1]

    same_subject = subjects[i0] == subjects[i1]
    same_sentence = sent_ids[i0] == sent_ids[i1]

    # Same sentence ⇒ different subject almost always (one sample per subject/sentence).
    mask_same_sent_diff_subj = same_sentence & ~same_subject
    mask_diff_sent_same_subj = ~same_sentence & same_subject
    mask_diff_sent_diff_subj = ~same_sentence & ~same_subject

    def _mean(mask: np.ndarray) -> float:
        vals = sims[iu][mask]
        return float(vals.mean()) if vals.size else float("nan")

    same_sent = _mean(mask_same_sent_diff_subj)
    diff_sent_same_subj = _mean(mask_diff_sent_same_subj)
    diff_sent_diff_subj = _mean(mask_diff_sent_diff_subj)

    # Cross-subject NN retrieval: for each query, nearest other-subject sentence embedding.
    # Correct if that neighbor shares sentence_index.
    correct = 0
    total = 0
    for q in range(n):
        other = np.where(subjects != subjects[q])[0]
        if other.size == 0:
            continue
        nn = other[np.argmax(sims[q, other])]
        total += 1
        if sent_ids[nn] == sent_ids[q]:
            correct += 1
    retrieval_top1 = correct / total if total else float("nan")
    chance = 1.0 / len(set(sent_ids.tolist())) if total else float("nan")

    # Per sentence_index: mean pairwise cosine across subjects that have it.
    by_sent: dict[int, list[np.ndarray]] = defaultdict(list)
    for rec in records:
        by_sent[rec.sentence_index].append(rec.sentence_vector)
    per_sentence_same: list[float] = []
    for _sid, vecs in by_sent.items():
        if len(vecs) < 2:
            continue
        per_sentence_same.append(mean_pairwise_cosine(np.stack(vecs, axis=0)))

    return {
        "n_sentence_samples": n,
        "n_unique_sentence_indices": int(len(set(sent_ids.tolist()))),
        "n_same_sentence_diff_subject_pairs": int(mask_same_sent_diff_subj.sum()),
        "n_diff_sentence_same_subject_pairs": int(mask_diff_sent_same_subj.sum()),
        "n_diff_sentence_diff_subject_pairs": int(mask_diff_sent_diff_subj.sum()),
        "mean_cosine_same_sentence_diff_subject": same_sent,
        "mean_cosine_diff_sentence_same_subject": diff_sent_same_subj,
        "mean_cosine_diff_sentence_diff_subject": diff_sent_diff_subj,
        "mean_cosine_same_sentence_per_index": (
            float(np.mean(per_sentence_same)) if per_sentence_same else float("nan")
        ),
        "cross_subject_sentence_retrieval_top1": retrieval_top1,
        "cross_subject_sentence_retrieval_chance": chance,
        "cross_subject_nn_evaluated": total,
    }


def main() -> None:
    args = parse_args()
    if not args.cache_dir.is_dir():
        raise SystemExit(f"Not a directory: {args.cache_dir}")

    records, feature_dim = load_sentence_records(
        args.cache_dir,
        max_subjects=args.max_subjects,
        max_sentences_per_subject=args.max_sentences_per_subject,
    )
    print(f"Cache: {args.cache_dir.resolve()}")
    print(f"Feature dim (electrode mean-pool): {feature_dim}")
    print(f"Sentence samples loaded: {len(records)}")

    payload: dict = {
        "cache_dir": str(args.cache_dir.resolve()),
        "feature_dim": feature_dim,
        "n_sentence_samples": len(records),
    }

    if not args.skip_fixation:
        subject_vectors = records_to_subject_fixations(records)
        print(f"Subjects: {len(subject_vectors)}")

        within: dict[str, dict[str, float | int]] = {}
        within_values: list[float] = []
        print("\n=== Within-subject mean pairwise cosine (fixation vs fixation) ===")
        print(f"{'subject':>8} | {'n_fix':>8} | {'mean_cos':>10}")
        print("-" * 34)
        for subject_id in sorted(subject_vectors.keys()):
            vecs = subject_vectors[subject_id]
            mean_cos = mean_pairwise_cosine(vecs)
            within[subject_id] = {
                "n_fixations": int(vecs.shape[0]),
                "mean_pairwise_cosine": mean_cos,
            }
            if not np.isnan(mean_cos):
                within_values.append(mean_cos)
            print(f"{subject_id:>8} | {vecs.shape[0]:8d} | {mean_cos:10.4f}")

        within_mean = float(np.mean(within_values)) if within_values else float("nan")
        print(f"\nAverage across subjects: {within_mean:.4f}")

        subjects, sim_mat = between_subject_centroid_matrix(subject_vectors)
        print("\n=== Between-subject cosine (subject centroid vs centroid) ===")
        header = "        " + " ".join(f"{s:>6}" for s in subjects)
        print(header)
        for i, subject_id in enumerate(subjects):
            row = " ".join(f"{sim_mat[i, j]:6.3f}" for j in range(len(subjects)))
            print(f"{subject_id:>6}  {row}")

        iu = np.triu_indices(len(subjects), k=1)
        between_centroid_mean = (
            float(sim_mat[iu].mean()) if len(subjects) >= 2 else float("nan")
        )
        print(f"\nMean off-diagonal centroid cosine: {between_centroid_mean:.4f}")

        cross_pairwise: float | None = None
        if args.cross_pairwise:
            print("\n=== Cross-subject mean pairwise cosine (subsampled fixations) ===")
            cross_pairwise = mean_cross_subject_pairwise(
                subject_vectors,
                max_fixations=args.max_fixations_for_cross,
                seed=args.seed,
            )
            print(f"Mean cross-subject pairwise cosine: {cross_pairwise:.4f}")

        print("\n=== Subject-structure summary ===")
        print(f"Within-subject mean pairwise:     {within_mean:.4f}")
        print(f"Between-subject centroid mean:    {between_centroid_mean:.4f}")
        if cross_pairwise is not None:
            print(f"Between-subject pairwise (sub):   {cross_pairwise:.4f}")
        print(
            "If within ≈ cross, subject identity is weak in these pooled features."
        )

        payload.update(
            {
                "within_subject": within,
                "within_subject_mean": within_mean,
                "between_subject_ids": subjects,
                "between_subject_centroid_matrix": sim_mat.tolist(),
                "between_subject_centroid_mean": between_centroid_mean,
                "cross_subject_pairwise_mean": cross_pairwise,
            }
        )

    if not args.skip_sentence:
        sent = analyze_sentences(records)
        print("\n=== Sentence-level cosine (mean-pooled fixations per sample) ===")
        print(
            f"Samples: {sent['n_sentence_samples']} | "
            f"unique sentence_index: {sent['n_unique_sentence_indices']}"
        )
        print(
            f"Same sentence, different subject:  "
            f"{sent['mean_cosine_same_sentence_diff_subject']:.4f}  "
            f"(pairs={sent['n_same_sentence_diff_subject_pairs']})"
        )
        print(
            f"Diff  sentence, same subject:      "
            f"{sent['mean_cosine_diff_sentence_same_subject']:.4f}  "
            f"(pairs={sent['n_diff_sentence_same_subject_pairs']})"
        )
        print(
            f"Diff  sentence, different subject: "
            f"{sent['mean_cosine_diff_sentence_diff_subject']:.4f}  "
            f"(pairs={sent['n_diff_sentence_diff_subject_pairs']})"
        )
        print(
            f"Per-sentence_index mean (multi-subj): "
            f"{sent['mean_cosine_same_sentence_per_index']:.4f}"
        )
        print("\n=== Cross-subject sentence retrieval proxy (raw features) ===")
        print(
            f"NN retrieval@1 by sentence_index: "
            f"{sent['cross_subject_sentence_retrieval_top1']:.4f}  "
            f"(chance≈{sent['cross_subject_sentence_retrieval_chance']:.4f}, "
            f"n={sent['cross_subject_nn_evaluated']})"
        )
        print(
            "Interpretation: if same-sentence ≫ diff-sentence, sentence identity is "
            "present in these embeddings; if they are ≈ equal, retrieving the sentence "
            "from pooled node features alone will be hard (matches Stages 1–2)."
        )
        payload["sentence_analysis"] = sent

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote {args.output_json}")


if __name__ == "__main__":
    main()
