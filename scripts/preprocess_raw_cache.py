#!/usr/bin/env python3
"""Precompute raw-EEG caches for Stage 3 (trainable CNN front-end).

Each .npz stores:
  eeg:          (T, 105, L) float32  — fixation windows padded/truncated to L
  eeg_lengths:  (T,) int32           — true sample counts before pad/truncate
  bandpowers:   (T, 105, 4) float32  — Welch log bandpowers (no CNN)
  adjacency:    (T, 105, 105) float32
  subject_id, sentence_index, sentence_text, length
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

from dataset import discover_mat_files, parse_subject_id
from import_dataset import build_fixation_graph_sequence
from node_features import (
    N_BANDS,
    N_ELECTRODES,
    extract_bandpowers,
    prepare_eeg,
)

DEFAULT_EEG_LEN = 256
MIN_SAMPLES = 16


class BandpowerOnlyExtractor:
    """Drop-in extractor that returns only Welch bandpowers (no CNN)."""

    def extract(self, eeg: np.ndarray) -> np.ndarray:
        return extract_bandpowers(eeg)


def pad_or_truncate_eeg(eeg: np.ndarray, length: int) -> tuple[np.ndarray, int]:
    """
    Args:
        eeg: (n_electrodes, n_samples)
        length: target L

    Returns:
        (n_electrodes, L), original n_samples (clipped to at least 1)
    """
    eeg = prepare_eeg(eeg)
    n_samples = int(eeg.shape[1])
    out = np.zeros((N_ELECTRODES, length), dtype=np.float32)
    use = min(n_samples, length)
    if use > 0:
        out[:, :use] = eeg[:N_ELECTRODES, :use]
    return out, n_samples


def extract_raw_sample(
    sentence_data: h5py.Group,
    subject_id: str,
    sentence_index: int,
    *,
    eeg_len: int,
    min_fixations: int,
) -> dict[str, np.ndarray | str | int] | None:
    extractor = BandpowerOnlyExtractor()
    try:
        sequence = build_fixation_graph_sequence(
            sentence_data,
            sentence_index,
            node_feature_extractor=extractor,  # type: ignore[arg-type]
        )
    except (AttributeError, KeyError, OSError, ValueError):
        return None

    if len(sequence.graphs) < min_fixations:
        return None

    eeg_list: list[np.ndarray] = []
    eeg_lengths: list[int] = []
    band_list: list[np.ndarray] = []
    adj_list: list[np.ndarray] = []

    for graph in sequence.graphs:
        eeg = prepare_eeg(graph.eeg)
        if eeg.shape[1] < MIN_SAMPLES:
            continue
        padded, n_true = pad_or_truncate_eeg(eeg, eeg_len)
        bands = extract_bandpowers(eeg)
        if bands.shape != (N_ELECTRODES, N_BANDS):
            continue
        eeg_list.append(padded)
        eeg_lengths.append(int(n_true))
        band_list.append(bands.astype(np.float32))
        adj_list.append(graph.adjacency.astype(np.float32))

    if len(eeg_list) < min_fixations:
        return None

    return {
        "subject_id": subject_id,
        "sentence_index": int(sentence_index),
        "sentence_text": sequence.sentence_text,
        "eeg": np.stack(eeg_list, axis=0).astype(np.float32),
        "eeg_lengths": np.asarray(eeg_lengths, dtype=np.int32),
        "bandpowers": np.stack(band_list, axis=0).astype(np.float32),
        "adjacency": np.stack(adj_list, axis=0).astype(np.float32),
        "length": int(len(eeg_list)),
    }


def save_raw_sample(cache_path: Path, payload: dict) -> None:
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
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Stage-3 raw EEG + bandpower + adjacency caches.",
    )
    parser.add_argument("--mat-dir", type=Path, default=None)
    parser.add_argument("--mat-path", type=Path, default=None)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
        help="Output dir, e.g. ../datasets/cache_raw",
    )
    parser.add_argument("--eeg-len", type=int, default=DEFAULT_EEG_LEN)
    parser.add_argument("--min-fixations", type=int, default=2)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--max-sentences-per-subject", type=int, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild existing .npz files.",
    )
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
    subjects = [parse_subject_id(p) for p in mat_paths]
    print(f"Subjects ({len(subjects)}): {', '.join(subjects)}")
    print(f"Cache dir: {args.cache_dir} | eeg_len={args.eeg_len}")

    n_written = 0
    n_skipped = 0
    for path in mat_paths:
        subject_id = parse_subject_id(path)
        with h5py.File(path, "r") as mat_file:
            sentence_data = mat_file["sentenceData"]
            n_sentences = int(sentence_data["content"].shape[0])
            indices = list(range(n_sentences))
            if args.max_sentences_per_subject is not None:
                indices = indices[: args.max_sentences_per_subject]

            for sentence_index in tqdm(indices, desc=subject_id):
                out_path = args.cache_dir / f"{subject_id}_{sentence_index:04d}.npz"
                if out_path.exists() and not args.overwrite:
                    n_skipped += 1
                    continue
                payload = extract_raw_sample(
                    sentence_data,
                    subject_id,
                    sentence_index,
                    eeg_len=args.eeg_len,
                    min_fixations=args.min_fixations,
                )
                if payload is None:
                    continue
                save_raw_sample(out_path, payload)
                n_written += 1

    print(f"Wrote {n_written} files (skipped existing: {n_skipped}) under {args.cache_dir}")


if __name__ == "__main__":
    main()
