#!/usr/bin/env python3
"""Compare exact-length local one-hot InfoNCE vs α=0.2 mix-KL from report JSONs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare one-hot vs mix-KL exact-length reports.")
    parser.add_argument(
        "--mixkl",
        type=Path,
        default=Path("../reports/clip_bert_local_exact_lowlr.json"),
        help="α=0.2 semantic mix-KL report.",
    )
    parser.add_argument(
        "--onehot",
        type=Path,
        default=Path("../reports/clip_bert_local_exact_onehot.json"),
        help="α=0 one-hot InfoNCE report.",
    )
    return parser.parse_args()


def _epoch_table(history: list[dict] | None) -> list[dict]:
    rows = []
    for row in history or []:
        rows.append(
            {
                "epoch": int(row.get("epoch", -1)),
                "exact_r1": row.get("exact_r1"),
                "s_exact": row.get("exact_s"),
                "delta_norm": row.get("delta_swap_norm"),
                "full_r1": row.get("full_r1"),
                "tau_e": row.get("tau_e"),
            }
        )
    return rows


def _fmt(x: object, digits: int = 4) -> str:
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return "nan"


def _print_block(name: str, payload: dict) -> None:
    hist = _epoch_table(payload.get("history"))
    print(f"\n=== {name}  teacher={payload.get('teacher')} α={payload.get('alpha')} ===")
    print(f"best epoch {payload.get('best_epoch')}  exact R@1={_fmt(payload.get('val_exact_r1'))}  "
          f"Δ_norm={_fmt(payload.get('val_delta_swap_norm'))}  "
          f"full R@1={_fmt(payload.get('val_full_r1'))}  "
          f"τ_E={_fmt(payload.get('tau_e_best'))}")
    print(f"{'ep':>4}  {'exactR@1':>8}  {'S':>7}  {'Δ_norm':>7}  {'fullR@1':>8}  {'τ_E':>7}")
    for row in hist:
        print(
            f"{row['epoch']:4d}  {_fmt(row['exact_r1']):>8}  {_fmt(row['s_exact'], 3):>7}  "
            f"{_fmt(row['delta_norm'], 3):>7}  {_fmt(row['full_r1']):>8}  {_fmt(row['tau_e'], 4):>7}"
        )
    card = payload.get("scorecard") or {}
    for split in ("val", "test"):
        block = (card.get(split) or {}).get("pooled") or {}
        sc = block.get("unique_text") or {}
        if sc:
            print(
                f"{split} pooled unique-text R@1={_fmt(sc.get('top1'))}  "
                f"chance={_fmt(sc.get('chance_top1'))}  MRR={_fmt(sc.get('mrr'))}"
            )


def main() -> None:
    args = parse_args()
    mix = json.loads(args.mixkl.read_text(encoding="utf-8"))
    one = json.loads(args.onehot.read_text(encoding="utf-8"))
    _print_block(f"α=0.2 mix-KL  {args.mixkl}", mix)
    _print_block(f"α=0 one-hot   {args.onehot}", one)
    mix_best = float(mix.get("val_exact_r1") or float("nan"))
    one_best = float(one.get("val_exact_r1") or float("nan"))
    print(
        f"\nΔ exact R@1 (one-hot − mix-KL) = {one_best - mix_best:+.4f}  "
        f"(positive ⇒ one-hot better on the checkpoint metric)"
    )


if __name__ == "__main__":
    main()
