"""One-time preprocessing: cache fixation graph features for ZuCo 2.0 NR."""

from __future__ import annotations

import argparse
from pathlib import Path

from dataset import MultiSubjectZuCoDataset, discover_mat_files, parse_subject_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Precompute and cache (node_features, adjacency) .npz files "
            "for each (subject, sentence) pair."
        )
    )
    parser.add_argument(
        "--mat-dir",
        type=Path,
        default=None,
        help="Directory containing resultsY*_NR.mat files.",
    )
    parser.add_argument(
        "--mat-path",
        type=Path,
        default=None,
        help="Optional single .mat file (in addition to --mat-dir).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
        help="Output directory for {subject}_{sentence:04d}.npz files.",
    )
    parser.add_argument("--min-fixations", type=int, default=2)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--max-sentences-per-subject", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mat_dir is None and args.mat_path is None:
        raise SystemExit("Provide --mat-dir and/or --mat-path.")

    mat_paths = discover_mat_files(
        mat_dir=args.mat_dir,
        mat_path=args.mat_path,
        max_subjects=args.max_subjects,
    )
    subjects = [parse_subject_id(path) for path in mat_paths]
    print(f"Subjects ({len(subjects)}): {', '.join(subjects)}")
    print(f"Cache dir: {args.cache_dir}")

    dataset = MultiSubjectZuCoDataset(
        mat_paths=mat_paths,
        min_fixations=args.min_fixations,
        max_subjects=args.max_subjects,
        max_sentences_per_subject=args.max_sentences_per_subject,
        cache_dir=args.cache_dir,
        write_cache=True,
        device=args.device,
    )
    print(
        f"Cached {len(dataset)} valid (subject, sentence) samples "
        f"under {args.cache_dir}"
    )


if __name__ == "__main__":
    main()
