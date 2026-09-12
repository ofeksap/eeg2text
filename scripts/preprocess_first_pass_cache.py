#!/usr/bin/env python3
"""Precompute first-pass word-locked EEG caches (does not touch first-landing caches).

Each .npz is one (subject, sentence) with N first-pass fixation epochs, possibly
several per textual word. Pooling across those epochs happens after EEGNet.

  eeg:               (N, 105, 350) first-pass epochs, sentence word_index order
  word_indices:      (N,) textual position of each epoch (repeats for refixations)
  all_word_texts:    (T_text,) full ZuCo word array (skipped words included)
  n_visits, n_first_pass, n_first_pass_epochs, total_duration_ms,
  first_pass_duration_ms, revisited: (T_text,) metadata, not used by the net
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from dataset import discover_mat_files, parse_subject_id
from import_dataset import EEG_SAMPLE_RATE_HZ
from preprocess_word_locked_cache import features_for_epoch
from word_locked_epochs import (
    EEG_LEN,
    POST_MS,
    PRE_MS,
    build_first_pass_epochs,
)
from zuco_mat import h5_group, open_sentence_data, sentence_count


def extract_first_pass_sample(
    sentence_data,
    subject_id: str,
    sentence_index: int,
    *,
    min_words: int,
) -> dict[str, np.ndarray | str | int] | None:
    try:
        built = build_first_pass_epochs(
            sentence_data,
            sentence_index,
            min_words=min_words,
        )
    except (AttributeError, KeyError, OSError, ValueError, TypeError):
        return None
    if built is None:
        return None

    eeg_list: list[np.ndarray] = []
    eeg_lengths: list[int] = []
    band_list: list[np.ndarray] = []
    adj_list: list[np.ndarray] = []
    word_indices: list[int] = []
    word_texts: list[str] = []
    n_pre: list[int] = []
    n_post: list[int] = []
    baseline_corrected: list[int] = []

    for epoch in built.epochs:
        feats = features_for_epoch(epoch)
        if feats is None:
            continue
        bands, adjacency = feats
        eeg_list.append(epoch.eeg.astype(np.float32, copy=False))
        eeg_lengths.append(int(epoch.n_pre + epoch.n_post))
        band_list.append(bands)
        adj_list.append(adjacency)
        word_indices.append(int(epoch.word_index))
        word_texts.append(str(epoch.word_text))
        n_pre.append(int(epoch.n_pre))
        n_post.append(int(epoch.n_post))
        baseline_corrected.append(int(epoch.baseline_corrected))

    n_unique = len(set(word_indices))
    if n_unique < min_words:
        return None

    n_sentence_words = len(built.all_word_texts)
    n_first_pass_epochs = np.zeros(n_sentence_words, dtype=np.int32)
    for word_index in word_indices:
        if 0 <= word_index < n_sentence_words:
            n_first_pass_epochs[word_index] += 1

    return {
        "subject_id": subject_id,
        "sentence_index": int(sentence_index),
        "sentence_text": built.sentence_text,
        "eeg": np.stack(eeg_list, axis=0).astype(np.float32),
        "eeg_lengths": np.asarray(eeg_lengths, dtype=np.int32),
        "bandpowers": np.stack(band_list, axis=0).astype(np.float32),
        "adjacency": np.stack(adj_list, axis=0).astype(np.float32),
        "length": int(len(eeg_list)),
        "word_indices": np.asarray(word_indices, dtype=np.int32),
        "word_texts": np.asarray(word_texts),
        "all_word_texts": np.asarray(built.all_word_texts),
        "n_sentence_words": int(n_sentence_words),
        "n_pre": np.asarray(n_pre, dtype=np.int32),
        "n_post": np.asarray(n_post, dtype=np.int32),
        "baseline_corrected": np.asarray(baseline_corrected, dtype=np.int32),
        "n_visits": built.n_visits.astype(np.int32),
        "n_first_pass": built.n_first_pass.astype(np.int32),
        "n_first_pass_epochs": n_first_pass_epochs,
        "total_duration_ms": built.total_duration_ms.astype(np.float32),
        "first_pass_duration_ms": built.first_pass_duration_ms.astype(np.float32),
        "revisited": built.revisited.astype(np.int32),
    }


def save_first_pass_sample(cache_path: Path, payload: dict) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        subject_id=np.asarray(payload["subject_id"]),
        sentence_index=np.int32(payload["sentence_index"]),
        sentence_text=np.asarray(payload["sentence_text"]),
        eeg=payload["eeg"],
        eeg_lengths=payload["eeg_lengths"],
        bandpowers=payload["bandpowers"],
        adjacency=payload["adjacency"],
        length=np.int32(payload["length"]),
        word_indices=payload["word_indices"],
        word_texts=payload["word_texts"],
        all_word_texts=payload["all_word_texts"],
        n_sentence_words=np.int32(payload["n_sentence_words"]),
        n_pre=payload["n_pre"],
        n_post=payload["n_post"],
        baseline_corrected=payload["baseline_corrected"],
        n_visits=payload["n_visits"],
        n_first_pass=payload["n_first_pass"],
        n_first_pass_epochs=payload["n_first_pass_epochs"],
        total_duration_ms=payload["total_duration_ms"],
        first_pass_duration_ms=payload["first_pass_duration_ms"],
        revisited=payload["revisited"],
        pre_ms=np.int32(PRE_MS),
        post_ms=np.int32(POST_MS),
        eeg_len=np.int32(EEG_LEN),
        sample_rate_hz=np.int32(EEG_SAMPLE_RATE_HZ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build first-pass word-locked EEG caches (new dirs only).",
    )
    parser.add_argument("--mat-dir", type=Path, default=None)
    parser.add_argument("--mat-path", type=Path, default=None)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
        help="Output dir, e.g. ../datasets/cache_word_locked_firstpass",
    )
    parser.add_argument("--min-words", type=int, default=2)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--max-sentences-per-subject", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--mat-glob", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mat_dir is None and args.mat_path is None:
        raise SystemExit("Provide --mat-dir and/or --mat-path.")

    mat_paths = discover_mat_files(
        mat_dir=args.mat_dir,
        mat_path=args.mat_path,
        max_subjects=args.max_subjects,
        mat_glob=args.mat_glob,
    )
    subjects = [parse_subject_id(p) for p in mat_paths]
    print(f"Subjects ({len(subjects)}): {', '.join(subjects)}")
    print(
        f"Cache dir: {args.cache_dir} | first-pass epochs | "
        f"window=-{PRE_MS}..+{POST_MS} ms | eeg_len={EEG_LEN} @ {EEG_SAMPLE_RATE_HZ} Hz"
    )

    n_written = 0
    n_skipped = 0
    n_failed = 0
    for path in mat_paths:
        subject_id = parse_subject_id(path)
        with open_sentence_data(path) as sentence_data:
            indices = list(range(sentence_count(sentence_data)))
            if args.max_sentences_per_subject is not None:
                indices = indices[: args.max_sentences_per_subject]
            sample_src = (
                sentence_data
                if hasattr(sentence_data, "word_level_for_sentence")
                else h5_group(sentence_data)
            )

            for sentence_index in tqdm(indices, desc=subject_id):
                out_path = args.cache_dir / f"{subject_id}_{sentence_index:04d}.npz"
                if out_path.exists() and not args.overwrite:
                    n_skipped += 1
                    continue
                payload = extract_first_pass_sample(
                    sample_src,
                    subject_id,
                    sentence_index,
                    min_words=args.min_words,
                )
                if payload is None:
                    n_failed += 1
                    continue
                save_first_pass_sample(out_path, payload)
                n_written += 1

    print(
        f"Wrote {n_written} files "
        f"(skipped existing: {n_skipped}, dropped: {n_failed}) under {args.cache_dir}"
    )


if __name__ == "__main__":
    main()
