#!/usr/bin/env python3
"""Histogram gallery/anchor sizes at (textual position, sentence length).

Each first-pass EEG word (pooled by word_index) is an anchor at
(t = word_index, T = n_sentence_words). Reports exact-T, T±1, and
position-only gallery sizes over recordings and unique texts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

from global_text_split import build_global_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-zuco1",
        type=Path,
        default=Path("../datasets/cache_word_locked_firstpass_zuco1"),
    )
    parser.add_argument(
        "--cache-zuco2",
        type=Path,
        default=Path("../datasets/cache_word_locked_firstpass"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("../reports/clip_word_temporal/anchor_size_hist.json"),
    )
    return parser.parse_args()


def hist_from_values(values: list[int], max_bin: int | None = None) -> dict[str, int]:
    if not values:
        return {}
    cap = int(max_bin) if max_bin is not None else int(max(values))
    counts = Counter(min(int(v), cap) for v in values)
    return {str(k): int(counts[k]) for k in range(1, cap + 1) if counts[k]}


def summarize(values: list[int]) -> dict[str, float]:
    if not values:
        return {
            "n": 0.0,
            "mean": float("nan"),
            "median": float("nan"),
            "p10": float("nan"),
            "p90": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "mean_chance": float("nan"),
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": float(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "p90": float(np.quantile(arr, 0.90)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean_chance": float((1.0 / arr).mean()),
    }


def bucket_hist(values: list[int]) -> list[dict]:
    """Coarse bins for a readable histogram."""
    edges = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 10_000]
    labels = ["1", "2–3", "4–7", "8–15", "16–31", "32–63", "64–127", "128–255", "256–511", "512–1023", "1024+"]
    counts = [0] * len(labels)
    for v in values:
        for i, hi in enumerate(edges[1:]):
            if int(v) < hi:
                counts[i] += 1
                break
    return [{"label": lab, "count": n} for lab, n in zip(labels, counts, strict=True) if n]


def collect_tokens(assigned) -> list[dict]:
    tokens: list[dict] = []
    for rec in tqdm(assigned, desc="index first-pass tokens"):
        with np.load(rec.path, allow_pickle=False) as payload:
            n_sentence = int(np.asarray(payload["n_sentence_words"]).item())
            idx = np.asarray(payload["word_indices"], dtype=np.int64)
            idx = idx[idx >= 0]
            positions = np.unique(idx)
        n_pooled = int(positions.size)
        text = rec.text
        for pos in positions.tolist():
            tokens.append(
                {
                    "t": int(pos),
                    "T": n_sentence,
                    "T_eeg": n_pooled,
                    "split": rec.split,
                    "dataset": rec.dataset,
                    "text": text,
                    "subject": rec.subject_id,
                }
            )
    return tokens


def gallery_sizes(tokens: list[dict], *, unique_text: bool, radius: int | None) -> list[int]:
    """Per-anchor gallery size. radius=None is position-only; 0 exact T; 1 is T±1."""
    if unique_text:
        keys_by: dict[tuple, set[str]] = defaultdict(set)
        for tok in tokens:
            if radius is None:
                keys_by[("pos", tok["t"])].add(tok["text"])
            else:
                keys_by[("len", tok["t"], tok["T"])].add(tok["text"])
        sizes = []
        for tok in tokens:
            if radius is None:
                sizes.append(len(keys_by[("pos", tok["t"])]))
                continue
            texts: set[str] = set()
            for dT in range(-radius, radius + 1):
                texts |= keys_by[("len", tok["t"], tok["T"] + dT)]
            sizes.append(len(texts))
        return sizes

    rec_by: dict[tuple, int] = Counter()
    for tok in tokens:
        rec_by[(tok["t"], tok["T"])] += 1
    pos_by: dict[int, int] = Counter()
    for tok in tokens:
        pos_by[tok["t"]] += 1
    sizes = []
    for tok in tokens:
        if radius is None:
            sizes.append(pos_by[tok["t"]])
            continue
        total = 0
        for dT in range(-radius, radius + 1):
            total += rec_by[(tok["t"], tok["T"] + dT)]
        sizes.append(total)
    return sizes


def mean_k_by_position(tokens: list[dict], sizes: list[int], max_t: int = 40) -> list[dict]:
    acc: dict[int, list[int]] = defaultdict(list)
    for tok, k in zip(tokens, sizes, strict=True):
        if 0 <= tok["t"] <= max_t:
            acc[tok["t"]].append(int(k))
    rows = []
    for t in range(max_t + 1):
        vals = acc.get(t)
        if not vals:
            continue
        rows.append(
            {
                "t": t,
                "n": len(vals),
                "mean_k": float(np.mean(vals)),
                "median_k": float(np.median(vals)),
                "mean_chance": float(np.mean([1.0 / v for v in vals])),
            }
        )
    return rows


def pack_split(tokens: list[dict]) -> dict:
    rec_exact = gallery_sizes(tokens, unique_text=False, radius=0)
    rec_pm1 = gallery_sizes(tokens, unique_text=False, radius=1)
    rec_pos = gallery_sizes(tokens, unique_text=False, radius=None)
    txt_exact = gallery_sizes(tokens, unique_text=True, radius=0)
    txt_pm1 = gallery_sizes(tokens, unique_text=True, radius=1)
    txt_pos = gallery_sizes(tokens, unique_text=True, radius=None)
    return {
        "n_tokens": len(tokens),
        "n_recordings": len({(tok["subject"], tok["text"], tok["dataset"]) for tok in tokens}),
        "n_unique_texts": len({tok["text"] for tok in tokens}),
        "recording_gallery": {
            "exact_T": {
                "summary": summarize(rec_exact),
                "hist": bucket_hist(rec_exact),
                "by_position": mean_k_by_position(tokens, rec_exact),
            },
            "T_pm1": {
                "summary": summarize(rec_pm1),
                "hist": bucket_hist(rec_pm1),
                "by_position": mean_k_by_position(tokens, rec_pm1),
            },
            "position_only": {
                "summary": summarize(rec_pos),
                "hist": bucket_hist(rec_pos),
                "by_position": mean_k_by_position(tokens, rec_pos),
            },
        },
        "unique_text_gallery": {
            "exact_T": {
                "summary": summarize(txt_exact),
                "hist": bucket_hist(txt_exact),
                "by_position": mean_k_by_position(tokens, txt_exact),
            },
            "T_pm1": {
                "summary": summarize(txt_pm1),
                "hist": bucket_hist(txt_pm1),
                "by_position": mean_k_by_position(tokens, txt_pm1),
            },
            "position_only": {
                "summary": summarize(txt_pos),
                "hist": bucket_hist(txt_pos),
                "by_position": mean_k_by_position(tokens, txt_pos),
            },
        },
    }


def main() -> None:
    args = parse_args()
    assigned, split_meta = build_global_split(args.cache_zuco1, args.cache_zuco2)
    tokens = collect_tokens(assigned)
    by_split = defaultdict(list)
    for tok in tokens:
        by_split[tok["split"]].append(tok)
        by_split["all"].append(tok)

    report = {
        "T_definition": "n_sentence_words (textual sentence length; positional ids are word_index)",
        "token_definition": "one pooled first-pass EEG word per textual word_index",
        "radius_pm1": "same word_index and |T' - T| <= 1",
        "position_only": "same word_index, any sentence length",
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "splits": {name: pack_split(rows) for name, rows in by_split.items()},
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_json}")
    for name in ("all", "train", "val", "test"):
        block = report["splits"][name]
        rec = block["recording_gallery"]
        print(
            f"{name}: tokens={block['n_tokens']} | "
            f"rec exact mean k={rec['exact_T']['summary']['mean']:.1f} "
            f"chance={rec['exact_T']['summary']['mean_chance']:.4f} | "
            f"T±1 mean k={rec['T_pm1']['summary']['mean']:.1f} "
            f"chance={rec['T_pm1']['summary']['mean_chance']:.4f} | "
            f"pos mean k={rec['position_only']['summary']['mean']:.1f} "
            f"chance={rec['position_only']['summary']['mean_chance']:.4f}"
        )


if __name__ == "__main__":
    main()
