#!/usr/bin/env python3
"""Entropy scan for the local mix-KL teacher q_i^{sem,L} over H_i.

Separate from the global N-way EEGNet teacher scan. Does not train.
Writes only:
  reports/clip_local_teacher_entropy/
  reports/clip_local_teacher_entropy.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from clip_local_mixkl import inspect_local_teacher_entropy, length_group_sizes
from global_text_split import build_global_split, filter_records
from train_clip_local_mixkl import build_bert_bank


DEFAULT_TAUS = "0.01,0.02,0.03,0.05,0.07,0.1,0.15,0.2,0.3,0.5,1.0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local-teacher entropy scan over H_i.")
    parser.add_argument("--cache-zuco1", type=Path, default=Path("../datasets/cache_word_locked_zuco1"))
    parser.add_argument("--cache-zuco2", type=Path, default=Path("../datasets/cache_word_locked"))
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("../reports/clip_local_teacher_entropy"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("../reports/clip_local_teacher_entropy.json"),
    )
    parser.add_argument("--n-h", type=int, default=12)
    parser.add_argument("--n-samples", type=int, default=1, help="Resamples of capped H_i per text.")
    parser.add_argument("--tau-t-candidates", type=str, default=DEFAULT_TAUS)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def parse_taus(raw: str) -> list[float]:
    taus = [float(x) for x in raw.split(",") if x.strip()]
    if not taus:
        raise SystemExit("Need at least one --tau-t-candidates value.")
    return taus


def print_table(mode: str, rows: list[dict], picked: float, summary: dict) -> None:
    print(f"\n=== Local teacher q_i^{{sem,L}}  mode={mode} ===")
    print(
        f"|H| mean={summary['mean_abs_h']:.2f} min={summary['min_abs_h']:.0f} "
        f"max={summary['max_abs_h']:.0f}  n_rows={summary['n_neighborhoods']}  "
        f"singleton lengths skipped in exact_all histogram={summary['n_singleton_lengths']}"
    )
    print(
        f"target 0.5 log|H|={summary['target_half_log_h']:.3f}  "
        f"0.5 log(|H|-1)={summary['target_half_log_offdiag']:.3f}"
    )
    print(
        f"{'τ_T':>6}  {'H':>7}  {'H/log|H|':>9}  {'H/log(|H|-1)':>12}  "
        f"{'top1':>6}  {'top2':>6}  {'p50 top1':>8}"
    )
    for row in rows:
        mark = " <-- log|H|" if abs(row["tau_t"] - picked) < 1e-12 else ""
        mark_off = (
            " <-- log(|H|-1)"
            if abs(row["tau_t"] - summary["picked_tau_half_log_offdiag"]) < 1e-12
            else ""
        )
        print(
            f"{row['tau_t']:6.3f}  {row['mean_entropy']:7.3f}  "
            f"{row['mean_h_over_log_h']:9.3f}  {row['mean_h_over_log_offdiag']:12.3f}  "
            f"{row['mean_top1']:6.3f}  {row['mean_top2']:6.3f}  "
            f"{row['p50_top1']:8.3f}{mark}{mark_off}"
        )


def plot_mode(rows: list[dict], summary: dict, out_path: Path) -> None:
    taus = [r["tau_t"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    ax = axes[0]
    ax.plot(taus, [r["mean_entropy"] for r in rows], marker="o")
    ax.axhline(summary["target_half_log_h"], color="C1", ls="--", label="0.5 log|H|")
    ax.axhline(summary["target_half_log_offdiag"], color="C2", ls=":", label="0.5 log(|H|-1)")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\tau_T$")
    ax.set_ylabel(r"$H(q_i^{\mathrm{sem},L})$")
    ax.set_title(f"{summary['mode']}: entropy")
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    ax.plot(taus, [r["mean_h_over_log_h"] for r in rows], marker="o", label=r"$H/\log|H_i|$")
    ax.axhline(0.5, color="C1", ls="--")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\tau_T$")
    ax.set_ylabel("fraction of log |H|")
    ax.set_title(f"{summary['mode']}: H / log|H|")
    ax.set_ylim(0.0, 1.05)

    ax = axes[2]
    ax.plot(taus, [r["mean_top1"] for r in rows], marker="o", label="top-1")
    ax.plot(taus, [r["mean_top2"] for r in rows], marker="s", label="top-2")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\tau_T$")
    ax.set_ylabel("teacher mass")
    ax.set_title(f"{summary['mode']}: top-1 / top-2")
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=8, frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    taus = parse_taus(args.tau_t_candidates)
    print(f"τ_T grid: {taus}")
    print("Building global unique-text split (union of 1.0 and 2.0)...")
    assigned, split_meta = build_global_split(
        args.cache_zuco1,
        args.cache_zuco2,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    train_recs = filter_records(assigned, splits={"train"})
    train_texts = sorted({r.text for r in train_recs})
    sizes = length_group_sizes(train_texts)
    print(f"Train unique texts: {len(train_texts)}")
    print("n_words histogram (unique train texts):")
    for n, c in sizes.items():
        tag = "  [singleton, skipped in exact_all]" if c < 2 else ""
        print(f"  n={n:3d}  texts={c:3d}{tag}")

    unique_texts = sorted({r.text for r in assigned})
    bert_bank = build_bert_bank(unique_texts, device)

    payload = {
        "scan": "local_teacher_q_sem_L",
        "not_global_nway": True,
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "n_h_capped": args.n_h,
        "n_samples_capped": args.n_samples,
        "tau_t_candidates": taus,
        "modes": {},
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.plot_dir.mkdir(parents=True, exist_ok=True)
    for mode in ("capped", "exact_all"):
        picked, rows, summary = inspect_local_teacher_entropy(
            train_texts,
            bert_bank,
            taus,
            mode=mode,
            n_h=args.n_h,
            seed=args.seed,
            n_samples=args.n_samples,
        )
        print_table(mode, rows, picked, summary)
        plot_path = args.plot_dir / f"local_teacher_entropy_{mode}.png"
        plot_mode(rows, summary, plot_path)
        print(f"Wrote {plot_path}")
        payload["modes"][mode] = {
            "picked_tau_half_log_h": picked,
            "summary": summary,
            "rows": rows,
            "plot": str(plot_path.resolve()),
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    copy_path = args.plot_dir / "clip_local_teacher_entropy.json"
    copy_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {args.output_json}")
    print(f"Wrote {copy_path}")
    print(
        "Pick for capped |H|=12: "
        f"τ_T={payload['modes']['capped']['picked_tau_half_log_h']:g}  |  "
        "Pick for exact-length-all: "
        f"τ_T={payload['modes']['exact_all']['picked_tau_half_log_h']:g}"
    )


if __name__ == "__main__":
    main()
