#!/usr/bin/env python3
"""Global train/val/test split over unique sentence_text strings.

Dedup strings first (union of ZuCo 1.0 and 2.0). If string s is train in the
union, every 1.0 and 2.0 recording of s is train; same for val/test.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


DATASET_ZUCO1 = "zuco1"
DATASET_ZUCO2 = "zuco2"


def _npz_str(value) -> str:
    if isinstance(value, np.ndarray):
        return str(value.item())
    return str(value)


def empty_text_key(dataset: str, subject_id: str, sentence_index: int) -> str:
    """Keep blank sentence_text from collapsing into one shared split bucket."""
    return f"__empty__:{dataset}:{subject_id}:{int(sentence_index)}"


@dataclass(frozen=True)
class Recording:
    path: str
    subject_id: str
    sentence_index: int
    dataset: str
    text: str
    split: str = ""


def index_cache(cache_dir: Path, dataset: str) -> list[Recording]:
    records: list[Recording] = []
    for path in sorted(cache_dir.glob("*.npz")):
        stem = path.stem
        subject_id, _, sent = stem.partition("_")
        subject_id = subject_id.upper()
        sentence_index = int(sent)
        with np.load(path, allow_pickle=False) as payload:
            text = ""
            if "sentence_text" in payload.files:
                text = _npz_str(payload["sentence_text"])
        if not text:
            text = empty_text_key(dataset, subject_id, sentence_index)
        records.append(
            Recording(
                path=str(path.resolve()),
                subject_id=subject_id,
                sentence_index=sentence_index,
                dataset=dataset,
                text=text,
            )
        )
    if not records:
        raise SystemExit(f"No .npz files in {cache_dir}")
    return records


def split_unique_texts(
    texts: list[str],
    val_fraction: float = 0.15,
    test_fraction: float = 0.10,
    seed: int = 42,
) -> dict[str, str]:
    """Map each unique string to train/val/test. Same rounding as split_sentence_indices."""
    unique = sorted(set(texts))
    rng = np.random.default_rng(seed)
    order = np.array(unique, dtype=object)
    rng.shuffle(order)

    n = len(order)
    if n < 2:
        raise ValueError("Need at least 2 unique texts for a train/val split.")

    test_count = max(0, int(round(n * test_fraction)))
    val_count = max(1, int(round(n * val_fraction)))
    if test_count + val_count >= n:
        test_count = max(0, min(test_count, n - 2))
        val_count = min(val_count, n - test_count - 1)
        val_count = max(1, val_count)

    assign: dict[str, str] = {}
    for i, text in enumerate(order.tolist()):
        if i < test_count:
            assign[text] = "test"
        elif i < test_count + val_count:
            assign[text] = "val"
        else:
            assign[text] = "train"
    return assign


def apply_text_split(records: list[Recording], text_to_split: dict[str, str]) -> list[Recording]:
    out: list[Recording] = []
    missing = 0
    for rec in records:
        split = text_to_split.get(rec.text)
        if split is None:
            missing += 1
            continue
        out.append(
            Recording(
                path=rec.path,
                subject_id=rec.subject_id,
                sentence_index=rec.sentence_index,
                dataset=rec.dataset,
                text=rec.text,
                split=split,
            )
        )
    if missing:
        raise SystemExit(f"{missing} recordings had texts not in the global split.")
    return out


def build_global_split(
    cache_zuco1: Path,
    cache_zuco2: Path,
    val_fraction: float = 0.15,
    test_fraction: float = 0.10,
    seed: int = 42,
) -> tuple[list[Recording], dict]:
    recs1 = index_cache(cache_zuco1, DATASET_ZUCO1)
    recs2 = index_cache(cache_zuco2, DATASET_ZUCO2)
    all_recs = recs1 + recs2
    text_to_split = split_unique_texts(
        [r.text for r in all_recs],
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    assigned = apply_text_split(all_recs, text_to_split)

    def counts(recs: list[Recording]) -> dict:
        by_split: dict[str, int] = defaultdict(int)
        texts_by_split: dict[str, set[str]] = defaultdict(set)
        by_dataset_split: dict[str, int] = defaultdict(int)
        texts_by_dataset_split: dict[str, set[str]] = defaultdict(set)
        subjects: dict[str, set[str]] = defaultdict(set)
        for rec in recs:
            by_split[rec.split] += 1
            texts_by_split[rec.split].add(rec.text)
            key = f"{rec.dataset}:{rec.split}"
            by_dataset_split[key] += 1
            texts_by_dataset_split[key].add(rec.text)
            subjects[rec.dataset].add(rec.subject_id)
        overlap = (
            {r.text for r in recs if r.dataset == DATASET_ZUCO1}
            & {r.text for r in recs if r.dataset == DATASET_ZUCO2}
        )
        overlap_splits = {text_to_split[t] for t in overlap}
        return {
            "n_recordings": len(recs),
            "n_unique_texts": len({r.text for r in recs}),
            "n_overlap_texts": len(overlap),
            "overlap_splits": sorted(overlap_splits),
            "recordings_by_split": dict(by_split),
            "unique_texts_by_split": {k: len(v) for k, v in texts_by_split.items()},
            "recordings_by_dataset_split": dict(by_dataset_split),
            "unique_texts_by_dataset_split": {
                k: len(v) for k, v in texts_by_dataset_split.items()
            },
            "n_subjects": {k: len(v) for k, v in subjects.items()},
        }

    meta = {
        "cache_zuco1": str(cache_zuco1.resolve()),
        "cache_zuco2": str(cache_zuco2.resolve()),
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "seed": seed,
        "n_unique_texts_union": len(text_to_split),
        "unique_texts_by_split": {
            split: sum(1 for v in text_to_split.values() if v == split)
            for split in ("train", "val", "test")
        },
        "counts": counts(assigned),
        "text_to_split": text_to_split,
    }
    return assigned, meta


def filter_records(
    records: list[Recording],
    *,
    dataset: str | None = None,
    split: str | None = None,
    splits: set[str] | None = None,
) -> list[Recording]:
    keep_splits = splits
    if split is not None:
        keep_splits = {split}
    out: list[Recording] = []
    for rec in records:
        if dataset is not None and rec.dataset != dataset:
            continue
        if keep_splits is not None and rec.split not in keep_splits:
            continue
        out.append(rec)
    return out


def as_dataset_tuples(records: list[Recording]) -> list[tuple[Path, str, int]]:
    return [(Path(r.path), r.subject_id, r.sentence_index) for r in records]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dump the global unique-text split.")
    parser.add_argument(
        "--cache-zuco1",
        type=Path,
        default=Path("../datasets/cache_word_locked_zuco1"),
    )
    parser.add_argument(
        "--cache-zuco2",
        type=Path,
        default=Path("../datasets/cache_word_locked"),
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _assigned, meta = build_global_split(
        args.cache_zuco1,
        args.cache_zuco2,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    printable = {k: v for k, v in meta.items() if k != "text_to_split"}
    printable["n_text_to_split"] = len(meta["text_to_split"])
    print(json.dumps(printable, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
