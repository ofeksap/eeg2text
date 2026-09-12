#!/usr/bin/env python3
"""Join ZuCo word surface strings onto word-locked caches (no EEG recompute).

Each cache already has ``word_indices`` into the sentence's word array.
This script writes a parallel ``word_texts`` array of the same length.

Works for ZuCo 2.0 HDF5 and ZuCo 1.0 MATLAB v7 NR files.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from dataset import discover_mat_files, parse_subject_id
from zuco_mat import open_sentence_data


def texts_for_indices(contents: list[str], word_indices: np.ndarray) -> list[str]:
    texts: list[str] = []
    n = len(contents)
    for raw_idx in word_indices.tolist():
        idx = int(raw_idx)
        if idx < 0 or idx >= n:
            raise IndexError(f"word_index {idx} out of range for {n} sentence words")
        texts.append(contents[idx])
    return texts


def update_npz_word_texts(path: Path, word_texts: list[str], *, overwrite: bool) -> str:
    with np.load(path, allow_pickle=False) as payload:
        if "word_texts" in payload.files and not overwrite:
            return "skip"
        data = {key: payload[key] for key in payload.files}
    data["word_texts"] = np.asarray(word_texts)
    tmp = path.with_name(f".{path.name}.tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
    return "wrote"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Attach ZuCo word_texts to word-locked .npz caches.",
    )
    parser.add_argument("--mat-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mat_paths = discover_mat_files(mat_dir=args.mat_dir)
    mats = {parse_subject_id(path): path for path in mat_paths}
    cache_files = sorted(
        path
        for path in args.cache_dir.glob("*.npz")
        if path.name.endswith(".npz")
        and ".tmp." not in path.name
        and not path.name.startswith(".")
        and "_" in path.stem
        and path.stem.split("_")[-1].isdigit()
    )
    if not cache_files:
        raise SystemExit(f"No .npz files in {args.cache_dir}")

    by_subject: dict[str, list[Path]] = defaultdict(list)
    for path in cache_files:
        subject_id = path.stem.partition("_")[0].upper()
        by_subject[subject_id].append(path)

    wrote = skipped = 0
    for subject_id, paths in by_subject.items():
        if subject_id not in mats:
            raise SystemExit(f"No .mat for subject {subject_id} ({paths[0].name})")
        with open_sentence_data(mats[subject_id]) as sentence_data:
            content_cache: dict[int, list[str]] = {}
            for path in tqdm(paths, desc=subject_id):
                sentence_index = int(path.stem.partition("_")[2])
                with np.load(path, allow_pickle=False) as payload:
                    if "word_texts" in payload.files and not args.overwrite:
                        skipped += 1
                        continue
                    if "word_indices" not in payload.files:
                        raise SystemExit(f"{path.name} has no word_indices")
                    word_indices = payload["word_indices"].astype(np.int32)
                    n_words = int(payload["length"])
                if word_indices.shape[0] != n_words:
                    raise SystemExit(
                        f"{path.name}: word_indices {word_indices.shape[0]} != eeg {n_words}"
                    )
                if sentence_index not in content_cache:
                    content_cache[sentence_index] = sentence_data.word_contents_for_sentence(
                        sentence_index
                    )
                word_texts = texts_for_indices(content_cache[sentence_index], word_indices)
                status = update_npz_word_texts(path, word_texts, overwrite=True)
                if status == "wrote":
                    wrote += 1
                else:
                    skipped += 1

    print(f"Attached word_texts in {args.cache_dir}: wrote={wrote} skipped={skipped}")


if __name__ == "__main__":
    main()
