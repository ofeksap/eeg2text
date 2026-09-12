#!/usr/bin/env python3
"""Create a bandpowers-only cache by slicing the first 4 feature dims.

Existing caches store node_features as [bandpowers (4) | CNN (32)].
This script copies each .npz from --src-dir to --dst-dir with
node_features truncated to [..., :4], leaving adjacency and metadata unchanged.

Equality with the source bandpowers is guaranteed by construction; use
--verify to assert it after writing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

N_BANDPOWERS = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Slice cached node_features to bandpowers-only (first 4 dims).",
    )
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets" / "cache",
        help="Directory of full (36-d) .npz caches.",
    )
    parser.add_argument(
        "--dst-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets" / "cache_bandpowers",
        help="Output directory for bandpowers-only .npz caches.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="After writing each file, assert equality with src[..., :4].",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in --dst-dir.",
    )
    return parser.parse_args()


def slice_one(src_path: Path, dst_path: Path, *, verify: bool, overwrite: bool) -> None:
    if dst_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite {dst_path}. Pass --overwrite or choose a new --dst-dir."
        )

    payload = np.load(src_path, allow_pickle=False)
    node_features = payload["node_features"].astype(np.float32)
    if node_features.ndim != 3:
        raise ValueError(
            f"{src_path.name}: expected node_features ndim=3 (T, electrodes, F), "
            f"got shape {node_features.shape}"
        )
    if node_features.shape[-1] < N_BANDPOWERS:
        raise ValueError(
            f"{src_path.name}: feature dim {node_features.shape[-1]} < {N_BANDPOWERS}"
        )

    bandpowers = node_features[..., :N_BANDPOWERS].copy()
    adjacency = payload["adjacency"].astype(np.float32)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dst_path,
        subject_id=payload["subject_id"],
        sentence_index=payload["sentence_index"],
        sentence_text=payload["sentence_text"],
        node_features=bandpowers,
        adjacency=adjacency,
        length=payload["length"],
    )

    if verify:
        check = np.load(dst_path, allow_pickle=False)
        np.testing.assert_array_equal(check["node_features"], node_features[..., :N_BANDPOWERS])
        np.testing.assert_array_equal(check["adjacency"], adjacency)
        assert int(check["length"]) == int(payload["length"])
        assert int(check["sentence_index"]) == int(payload["sentence_index"])


def main() -> None:
    args = parse_args()
    src_files = sorted(args.src_dir.glob("*.npz"))
    if not src_files:
        raise SystemExit(f"No .npz files found in {args.src_dir}")

    print(f"Source: {args.src_dir} ({len(src_files)} files)")
    print(f"Dest:   {args.dst_dir}")
    print(f"Keeping first {N_BANDPOWERS} feature dims (bandpowers)")

    for src_path in tqdm(src_files, desc="Slicing"):
        slice_one(
            src_path,
            args.dst_dir / src_path.name,
            verify=args.verify,
            overwrite=args.overwrite,
        )

    print(f"Done. Wrote {len(src_files)} files to {args.dst_dir}")


if __name__ == "__main__":
    main()
