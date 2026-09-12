#!/usr/bin/env python3
"""Stimulus-subset RSA: is a text-space bump specific to one set of texts?

Fixed all-subject EEG prototypes (not subject splits). Repeatedly draw
``--subset-size`` texts without replacement from ``--pool`` (full unique-text
gallery, or held-out texts only) and score raw + partial Spearman vs
MPNet / BERT-L4 / BERT-L12 / GloVe / POS. The full held-out gallery RSA is
marked in the distribution, not excluded.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import SampleKey, split_sample_keys
from eegnet import EEGNetWordEncoder
from probe_sentence_signal import subject_zscore
from prototype_mapping import assign_texts, fmt
from rsa_split_half import (
    cosine_rdm,
    jsonable,
    merge_gallery_by_text,
    sentence_prototypes,
    spearman_fast,
    upper_tri,
)
from partial_rsa_diagnostic import (
    DEFAULT_SPACES,
    NUISANCES,
    diff_rdm,
    encode_spaces,
    load_gallery_properties,
    nuisance_design,
    partial_spearman,
)
from text_space_diagnostic import parse_spaces
from train_eegnet_probe import (
    WordLockedEegDataset,
    encode_dataset,
    extract_eegnet_state_dict,
    index_cache,
    unique_sentence_texts,
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Random subset RSA on fixed all-subject EEG prototypes.",
    )
    parser.add_argument("--cache-dir", type=Path, default=root / "datasets" / "cache_word_locked")
    parser.add_argument(
        "--eegnet-init",
        type=Path,
        default=root / "checkpoints" / "eegnet_semantic_global" / "best.pt",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=root / "reports" / "stimulus_subset_rsa",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--n-subsets", type=int, default=1000)
    parser.add_argument("--subset-size", type=int, default=30)
    parser.add_argument("--subset-seed", type=int, default=0)
    parser.add_argument(
        "--pool",
        choices=("gallery", "held_out"),
        default="gallery",
        help="Draw subsets from the full unique-text gallery (default) or "
        "only the held-out unique texts (ZuCo 1.0: 30 of 45).",
    )
    parser.add_argument("--group-size", type=int, default=9)
    parser.add_argument("--encode-batch-size", type=int, default=8)
    parser.add_argument("--text-batch-size", type=int, default=16)
    parser.add_argument(
        "--spaces",
        type=str,
        default=",".join(DEFAULT_SPACES),
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def subset_upper(rdm: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return upper_tri(rdm[np.ix_(idx, idx)])


def summarize_draws(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "sd": float("nan"),
            "p025": float("nan"),
            "p975": float("nan"),
            "p_gt_zero": float("nan"),
        }
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "p025": float(np.percentile(arr, 2.5)),
        "p975": float(np.percentile(arr, 97.5)),
        "p_gt_zero": float(np.mean(arr > 0.0)),
    }


def win_rate(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if not np.any(ok):
        return float("nan")
    return float(np.mean(a[ok] > b[ok]))


def main() -> None:
    args = parse_args()
    supported = {"mpnet", "bert_l4", "bert_l8", "bert_l12", "glove", "pos"}
    spaces = [name for name in parse_spaces(args.spaces) if name in supported]
    if not spaces:
        raise SystemExit(f"No supported spaces in {args.spaces!r}.")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    print(f"Spaces: {', '.join(spaces)}")
    if not args.eegnet_init.exists():
        raise SystemExit(f"EEGNet checkpoint not found: {args.eegnet_init}")
    if not args.cache_dir.exists():
        raise SystemExit(f"Cache not found: {args.cache_dir}")

    records = index_cache(args.cache_dir)
    keys = [SampleKey(subject_id, sent) for _, subject_id, sent in records]
    train_keys, val_keys, test_keys = split_sample_keys(
        keys,
        split="within_subject",
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    train_sents = {k.sentence_index for k in train_keys}
    heldout_sents = {k.sentence_index for k in val_keys} | {k.sentence_index for k in test_keys}
    print(
        f"Cache {args.cache_dir} | recordings={len(records)} | "
        f"split within_subject seed={args.split_seed}"
    )

    encoder = EEGNetWordEncoder(embed_dim=128, dropout=0.25, normalize=True).to(device)
    payload = torch.load(args.eegnet_init, map_location=device, weights_only=False)
    encoder.load_state_dict(extract_eegnet_state_dict(payload))
    encoder.eval()
    print(f"Loaded frozen EEGNet: {args.eegnet_init}")

    all_ds = WordLockedEegDataset(records, preload=False)
    vectors, subjects, sentences = encode_dataset(
        encoder, all_ds, device, batch_size=args.encode_batch_size
    )
    z_all = subject_zscore(np.asarray(vectors, dtype=np.float64), subjects)
    print(f"Encoded {vectors.shape[0]} recordings; all-data subject z-score")

    z_lookup_index: dict[tuple[str, int], np.ndarray] = {}
    subjects_per_sent: dict[int, set[str]] = defaultdict(set)
    path_for_sent: dict[int, Path] = {}
    for rec, z, subject_id, sent in zip(records, z_all, subjects, sentences):
        sid = str(subject_id)
        sent_idx = int(sent)
        z_lookup_index[(sid, sent_idx)] = np.asarray(z, dtype=np.float64)
        subjects_per_sent[sent_idx].add(sid)
        path_for_sent.setdefault(sent_idx, rec[0])
    all_subjects = sorted({str(s) for s in subjects.tolist()})
    n_subjects = len(all_subjects)
    if n_subjects != 2 * args.group_size:
        raise SystemExit(f"Need {2 * args.group_size} subjects, found {n_subjects}")
    full_indices = sorted(
        sent for sent, subs in subjects_per_sent.items() if len(subs) == n_subjects
    )
    gallery_texts, z_lookup, merged, gal_train_mask, gal_held_mask = merge_gallery_by_text(
        full_indices,
        path_for_sent,
        z_lookup_index,
        all_subjects,
        train_sents,
        heldout_sents,
    )
    n_gallery = len(gallery_texts)
    n_held = int(gal_held_mask.sum())
    print(
        f"Shared gallery: {n_gallery} unique texts "
        f"(train={int(gal_train_mask.sum())} held-out={n_held})"
    )
    held_idx = np.flatnonzero(gal_held_mask)
    if args.pool == "held_out":
        pool_idx = held_idx
        n_pool = int(pool_idx.size)
        pool_label = f"held-out {n_pool}"
    else:
        pool_idx = np.arange(n_gallery, dtype=np.int64)
        n_pool = n_gallery
        pool_label = f"gallery {n_gallery}"
    if n_pool < 4:
        raise SystemExit(f"{args.pool} pool has {n_pool} texts; need at least 4.")
    if args.subset_size < 3 or args.subset_size >= n_pool:
        raise SystemExit(
            f"--subset-size {args.subset_size} must be in [3, {n_pool - 1}] "
            f"for --pool {args.pool} ({pool_label}). "
            "Equal to the pool would repeat the same subset every draw."
        )

    proto_all = sentence_prototypes(n_gallery, all_subjects, z_lookup)
    r_eeg = cosine_rdm(proto_all)
    print(f"Fixed EEG prototypes: mean over all {n_subjects} subjects, RDM {r_eeg.shape}")

    text_by_sent = unique_sentence_texts(records)
    text_to_indices: dict[str, set[int]] = defaultdict(set)
    for sent, text in text_by_sent.items():
        if text:
            text_to_indices[text].add(int(sent))
    split_texts, n_mixed = assign_texts(
        text_to_indices,
        train_sents,
        {k.sentence_index for k in val_keys},
        {k.sentence_index for k in test_keys},
    )
    print(
        f"POS train-fit texts: {len(split_texts['train'])} EEGNet unique-train "
        f"(mixed-dropped={n_mixed})"
    )
    y_by_space, space_meta = encode_spaces(
        spaces,
        gallery_texts,
        split_texts["train"],
        device,
        args.text_batch_size,
    )
    r_text = {name: cosine_rdm(y_by_space[name]) for name in spaces}

    props = load_gallery_properties(merged, path_for_sent)
    r_nuisance = {name: diff_rdm(props[name]) for name in NUISANCES}

    held_raw: dict[str, float] = {}
    held_part: dict[str, float] = {}
    n_held_design = nuisance_design(r_nuisance, gal_held_mask)
    v_eeg_held = subset_upper(r_eeg, held_idx)
    for name in spaces:
        v_t = subset_upper(r_text[name], held_idx)
        held_raw[name] = spearman_fast(v_eeg_held, v_t)
        held_part[name] = partial_spearman(v_eeg_held, v_t, n_held_design)
    print(
        f"Full held-out gallery ({n_held} unique texts, all-subject prototypes):"
    )
    for name in spaces:
        print(f"  {name:10s} raw {fmt(held_raw[name])}  partial {fmt(held_part[name])}")

    rng = np.random.default_rng(args.subset_seed)
    raw_draws = {name: np.empty(args.n_subsets, dtype=np.float64) for name in spaces}
    part_draws = {name: np.empty(args.n_subsets, dtype=np.float64) for name in spaces}
    print(
        f"\n===== {args.n_subsets} random subsets of "
        f"{args.subset_size} / {n_pool} ({pool_label}) ====="
    )
    for i in range(args.n_subsets):
        idx = np.sort(rng.choice(pool_idx, size=args.subset_size, replace=False))
        mask = np.zeros(n_gallery, dtype=bool)
        mask[idx] = True
        v_e = subset_upper(r_eeg, idx)
        n_design = nuisance_design(r_nuisance, mask)
        for name in spaces:
            v_t = subset_upper(r_text[name], idx)
            raw_draws[name][i] = spearman_fast(v_e, v_t)
            part_draws[name][i] = partial_spearman(v_e, v_t, n_design)
        if (i + 1) % 200 == 0 or i == 0:
            print(f"subset {i + 1}/{args.n_subsets}")

    space_rows: list[dict] = []
    print("\n===== Subset summaries =====")
    header = (
        f"{'space':<10} {'raw mean':>9} {'raw 95%':>21} {'p>0':>6} "
        f"{'part mean':>10} {'held raw':>9} {'held part':>10}"
    )
    print(header)
    for name in spaces:
        raw_s = summarize_draws(raw_draws[name])
        part_s = summarize_draws(part_draws[name])
        row = {
            "space": name,
            "dim": space_meta[name]["dim"],
            "raw": raw_s,
            "partial": part_s,
            "held_out_30_raw": held_raw[name],
            "held_out_30_partial": held_part[name],
        }
        space_rows.append(row)
        ci = f"[{raw_s['p025']:.3f}, {raw_s['p975']:.3f}]"
        print(
            f"{name:<10} {fmt(raw_s['mean']):>9} {ci:>21} {fmt(raw_s['p_gt_zero']):>6} "
            f"{fmt(part_s['mean']):>10} {fmt(held_raw[name]):>9} {fmt(held_part[name]):>10}"
        )

    def pair_wins(draws: dict[str, np.ndarray]) -> dict[str, float]:
        out: dict[str, float] = {}
        if "pos" in draws and "mpnet" in draws:
            out["p_pos_gt_mpnet"] = win_rate(draws["pos"], draws["mpnet"])
        if "glove" in draws and "mpnet" in draws:
            out["p_glove_gt_mpnet"] = win_rate(draws["glove"], draws["mpnet"])
        if "pos" in draws and "glove" in draws:
            out["p_pos_gt_glove"] = win_rate(draws["pos"], draws["glove"])
        if "bert_l12" in draws and "mpnet" in draws:
            out["p_bert_l12_gt_mpnet"] = win_rate(draws["bert_l12"], draws["mpnet"])
        if "bert_l4" in draws and "mpnet" in draws:
            out["p_bert_l4_gt_mpnet"] = win_rate(draws["bert_l4"], draws["mpnet"])
        return out

    wins_raw = pair_wins(raw_draws)
    wins_part = pair_wins(part_draws)
    print("\nWin rates across subsets (raw / partial):")
    for key in sorted(set(wins_raw) | set(wins_part)):
        print(
            f"  {key}: raw {fmt(wins_raw.get(key, float('nan')))}  "
            f"partial {fmt(wins_part.get(key, float('nan')))}"
        )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.report_dir / "subset_table.csv"
    with csv_path.open("w", encoding="utf-8") as handle:
        handle.write(
            "space,raw_mean,raw_sd,raw_p025,raw_p975,raw_p_gt_zero,"
            "partial_mean,partial_sd,partial_p025,partial_p975,partial_p_gt_zero,"
            "held_out_30_raw,held_out_30_partial\n"
        )
        for row in space_rows:
            r, p = row["raw"], row["partial"]
            handle.write(
                f"{row['space']},{r['mean']},{r['sd']},{r['p025']},{r['p975']},{r['p_gt_zero']},"
                f"{p['mean']},{p['sd']},{p['p025']},{p['p975']},{p['p_gt_zero']},"
                f"{row['held_out_30_raw']},{row['held_out_30_partial']}\n"
            )
    print(f"Wrote {csv_path}")

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    data = [raw_draws[name] for name in spaces]
    ax.boxplot(data, tick_labels=spaces, showfliers=False, widths=0.45)
    rng_jit = np.random.default_rng(0)
    for i, name in enumerate(spaces, start=1):
        ys = raw_draws[name]
        x = rng_jit.normal(i, 0.06, size=len(ys))
        ax.scatter(x, ys, s=6, alpha=0.12, color="0.35", zorder=2)
        ax.scatter(
            [i],
            [held_raw[name]],
            s=48,
            color="0.05",
            zorder=4,
            marker="D",
            label=f"full held-out {n_held}" if i == 1 else None,
        )
    ax.axhline(0.0, color="0.7", linewidth=0.8)
    ax.set_ylabel(f"Spearman ρ(R_EEG, R_text) on {args.subset_size} texts")
    ax.set_title(
        f"Raw RSA over {args.n_subsets} random {args.subset_size}-text subsets "
        f"from {pool_label} (fixed all-subject EEG)"
    )
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    plot_path = args.report_dir / "rho_by_space.png"
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)
    print(f"Wrote {plot_path}")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    pairs = []
    if "pos" in raw_draws and "mpnet" in raw_draws:
        pairs.append(("POS − MPNet", raw_draws["pos"] - raw_draws["mpnet"], held_raw["pos"] - held_raw["mpnet"]))
    if "glove" in raw_draws and "mpnet" in raw_draws:
        pairs.append(("GloVe − MPNet", raw_draws["glove"] - raw_draws["mpnet"], held_raw["glove"] - held_raw["mpnet"]))
    for ax, (title, diffs, held_diff) in zip(axes, pairs):
        ax.hist(diffs, bins=40, color="0.55", edgecolor="0.3")
        ax.axvline(0.0, color="0.2", linewidth=1.0)
        ax.axvline(held_diff, color="0.05", linestyle="--", linewidth=1.2, label=f"full held-out {n_held}")
        ax.set_title(title)
        ax.set_xlabel("Δρ (raw)")
        ax.legend(frameon=False, fontsize=8)
    if pairs:
        axes[0].set_ylabel("Subset count")
        fig.suptitle(
            f"Does POS/GloVe beat MPNet on random {args.subset_size}-text sets "
            f"from {pool_label}?"
        )
        fig.tight_layout()
        win_path = args.report_dir / "win_vs_mpnet.png"
        fig.savefig(win_path, dpi=140)
        print(f"Wrote {win_path}")
    plt.close(fig)

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "eegnet_init": str(args.eegnet_init.resolve()),
        "cache_dir": str(args.cache_dir.resolve()),
        "gallery": {
            "n_texts": n_gallery,
            "n_train": int(gal_train_mask.sum()),
            "n_held_out": n_held,
            "n_subjects": n_subjects,
            "zscore": "all_data_subject",
            "unique_text_eeg": "mean_over_all_subjects",
        },
        "sampling": {
            "n_subsets": args.n_subsets,
            "subset_size": args.subset_size,
            "pool": args.pool,
            "n_pool": n_pool,
            "replace": False,
            "subset_seed": args.subset_seed,
        },
        "spaces": spaces,
        "space_meta": space_meta,
        "held_out_30_indices": held_idx.tolist(),
        "held_out_30_raw": held_raw,
        "held_out_30_partial": held_part,
        "summaries": space_rows,
        "win_rates_raw": wins_raw,
        "win_rates_partial": wins_part,
        "draws_raw": {name: raw_draws[name].tolist() for name in spaces},
        "draws_partial": {name: part_draws[name].tolist() for name in spaces},
    }
    json_path = args.report_dir / "results.json"
    json_path.write_text(json.dumps(jsonable(report), indent=2), encoding="utf-8")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
