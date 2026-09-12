#!/usr/bin/env python3
"""EEG-input controls + z-geometry for clip_bert_glove_combined.

Isolation: writes
  reports/clip_bert_glove_combined/z_geometry.json
  reports/clip_bert_glove_combined/eval_eeg_input_controls.json
Does not touch checkpoints, probe dirs, caches, or eval_controls.json.

Corruptions run on raw (T, 105, 350) EEG before per-trial z-score / EEGNet.
Word-order temporal shuffle and post-z-score Gaussian are not used.
z is DualHeadClipModel.encode_z (unnormalized R^128).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dual_head_clip import DualHeadClipModel, TaggedEegDataset, build_text_banks, collate_tagged_batch
from eeg_input_controls import (
    apply_eeg_swap,
    build_swap_donors,
    electrode_permute,
    expected_length_metrics,
    length_collision_stats,
    matched_random_eeg,
    stratified_indices,
    summarize_vectors,
    text_n_words,
    within_word_time_shuffle,
    _seeds_for_batch,
)
from evaluate_clip_bert_glove import (
    parse_pool_sizes,
    print_pool_table,
    run_scope,
    scope_mask,
    subset,
)
from global_text_split import DATASET_ZUCO1, DATASET_ZUCO2, build_global_split, filter_records


EEG_CONTROLS = (
    "clean",
    "matched_random",
    "eeg_swap",
    "within_word_time",
    "electrode_perm",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EEG-input CLIP controls and z-geometry on the combined test split.",
    )
    parser.add_argument("--cache-zuco1", type=Path, default=Path("../datasets/cache_word_locked_zuco1"))
    parser.add_argument("--cache-zuco2", type=Path, default=Path("../datasets/cache_word_locked"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("../checkpoints/clip_bert_glove_combined/best.pt"),
    )
    parser.add_argument(
        "--geometry-json",
        type=Path,
        default=Path("../reports/clip_bert_glove_combined/z_geometry.json"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("../reports/clip_bert_glove_combined/eval_eeg_input_controls.json"),
    )
    parser.add_argument("--w-star", type=float, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--n-geometry", type=int, default=100)
    parser.add_argument("--n-permutations", type=int, default=5000)
    parser.add_argument("--perm-seed", type=int, default=42)
    parser.add_argument("--pool-sizes", type=str, default="10,50,100")
    parser.add_argument("--skip-geometry", action="store_true")
    parser.add_argument("--skip-retrieval", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def load_test_meta(dataset: TaggedEegDataset) -> tuple[list[dict], list[np.ndarray]]:
    meta: list[dict] = []
    donor_eeg: list[np.ndarray] = []
    for i in tqdm(range(len(dataset)), desc="index test EEG"):
        sample = dataset[i]
        eeg = np.asarray(sample["eeg"], dtype=np.float32)
        meta.append(
            {
                "subject": str(sample["subject_id"]),
                "dataset": str(sample["dataset"]),
                "text": str(sample["sentence_text"]),
                "length": int(sample["length"]),
                "sentence_index": int(sample["sentence_index"]),
            }
        )
        donor_eeg.append(eeg)
    return meta, donor_eeg


def apply_corruption(
    name: str,
    eeg: torch.Tensor,
    lengths: torch.Tensor,
    sentence_indices: torch.Tensor,
    global_indices: list[int],
    donors: list[int],
    donor_eeg: list[np.ndarray],
    seed: int,
) -> torch.Tensor:
    if name == "clean":
        return eeg
    seeds = _seeds_for_batch(seed, sentence_indices.tolist())
    if name == "matched_random":
        return matched_random_eeg(eeg, lengths, seeds)
    if name == "within_word_time":
        return within_word_time_shuffle(eeg, lengths, seeds)
    if name == "electrode_perm":
        return electrode_permute(eeg, lengths, seeds)
    if name == "eeg_swap":
        return apply_eeg_swap(eeg, lengths, global_indices, donors, donor_eeg)
    raise ValueError(f"Unknown corruption {name}")


@torch.no_grad()
def encode_pass(
    model: DualHeadClipModel,
    dataset: TaggedEegDataset,
    device: torch.device,
    batch_size: int,
    control: str,
    donors: list[int],
    donor_eeg: list[np.ndarray],
    seed: int,
    *,
    want_z: bool,
    indices: list[int] | None = None,
) -> dict:
    model.eval()
    if indices is None:
        indices = list(range(len(dataset)))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_tagged_batch,
        num_workers=0,
    )
    z_parts: list[torch.Tensor] = []
    bert_parts: list[torch.Tensor] = []
    glove_parts: list[torch.Tensor] = []
    texts: list[str] = []
    datasets: list[str] = []
    keep = set(indices)
    offset = 0
    desc = f"encode {control}" + (" z" if want_z else "")
    for batch in tqdm(loader, desc=desc, leave=False):
        bsz = int(batch["eeg"].size(0))
        batch_idx = list(range(offset, offset + bsz))
        offset += bsz
        use = [k for k, gi in enumerate(batch_idx) if gi in keep]
        if not use:
            continue
        eeg = batch["eeg"].to(device)
        lengths = batch["lengths"].to(device)
        eeg = apply_corruption(
            control,
            eeg,
            lengths,
            batch["sentence_index"],
            batch_idx,
            donors,
            donor_eeg,
            seed,
        )
        subj = batch["subject_ids"]
        if want_z:
            z = model.encode_z(eeg, lengths, subj)
            z_parts.append(z.cpu()[use])
        else:
            h_bert, h_glove = model(eeg, lengths, subj)
            bert_parts.append(h_bert.cpu()[use])
            glove_parts.append(h_glove.cpu()[use])
        for k in use:
            texts.append(batch["sentence_texts"][k])
            datasets.append(batch["datasets"][k])
    out: dict = {"texts": texts, "datasets": datasets}
    if want_z:
        out["z"] = torch.cat(z_parts, dim=0) if z_parts else torch.zeros(0, model.embed_dim)
    else:
        out["h_bert"] = torch.cat(bert_parts, dim=0) if bert_parts else torch.zeros(0, 768)
        out["h_glove"] = torch.cat(glove_parts, dim=0) if glove_parts else torch.zeros(0, 300)
    return out


def cosine_and_delta(z_clean: torch.Tensor, z_c: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    z0 = z_clean.float()
    z1 = z_c.float()
    cos = F.cosine_similarity(z0, z1, dim=-1).numpy()
    num = torch.linalg.vector_norm(z1 - z0, ord=2, dim=-1)
    den = torch.linalg.vector_norm(z0, ord=2, dim=-1).clamp_min(1e-8)
    delta = (num / den).numpy()
    return np.asarray(cos, dtype=np.float64), np.asarray(delta, dtype=np.float64)


def print_geometry_table(rows: dict[str, dict]) -> None:
    print("\n=== z geometry (EEGNet mean-pool, unnormalized R^128) ===")
    print(
        f"{'corruption':<20} | {'mean cos':>9} | {'sd cos':>7} | "
        f"{'med cos':>8} | {'mean Δ':>8} | {'sd Δ':>7}"
    )
    print("-" * 78)
    for name, stats in rows.items():
        print(
            f"{name:<20} | {stats['cosine']['mean']:9.4f} | {stats['cosine']['sd']:7.4f} | "
            f"{stats['cosine']['median']:8.4f} | {stats['rel_l2']['mean']:8.4f} | "
            f"{stats['rel_l2']['sd']:7.4f}"
        )
    print(
        "c_shuffle = within_word_time; c_noise = matched_random; "
        "Δ = ||z_c - z_clean|| / ||z_clean||"
    )


def run_length_scope(
    name: str,
    texts: list[str],
    pool_sizes: tuple[int, ...],
    seed: int,
    n_perm: int,
    perm_seed: int,
    run_perm: bool,
) -> dict:
    n_query = [text_n_words(t) for t in texts]
    labels_id = list(range(len(texts)))
    honest_pools = expected_length_metrics(n_query, n_query, labels_id, pool_sizes)
    print_pool_table(f"{name} honest (no dedupe)", honest_pools)

    order: list[str] = []
    seen: dict[str, int] = {}
    for text in texts:
        if text not in seen:
            seen[text] = len(order)
            order.append(text)
    labels_uni = [seen[t] for t in texts]
    n_gallery = [text_n_words(t) for t in order]
    unique_pools = expected_length_metrics(n_query, n_gallery, labels_uni, pool_sizes)
    print(
        f"Unique-text gallery: {len(texts)} length queries vs {len(order)} unique texts "
        f"(chance top-1 ≈ {1.0 / max(len(order), 1):.4f})."
    )
    print_pool_table(f"{name} unique-text gallery", unique_pools)

    n_pool_q = [text_n_words(t) for t in order]
    labels_pool = list(range(len(order)))
    mean_pools = expected_length_metrics(n_pool_q, n_pool_q, labels_pool, pool_sizes)
    groups: dict[str, int] = {t: 0 for t in order}
    for t in texts:
        groups[t] += 1
    n_rec = [groups[t] for t in order]
    pool_stats = {
        "n_unique_texts": float(len(order)),
        "mean_recordings_per_text": float(sum(n_rec) / max(len(n_rec), 1)),
        "min_recordings_per_text": float(min(n_rec) if n_rec else 0),
        "max_recordings_per_text": float(max(n_rec) if n_rec else 0),
    }
    print(
        f"Mean-pooled by sentence_text: {int(pool_stats['n_unique_texts'])} unique texts, "
        f"mean {pool_stats['mean_recordings_per_text']:.1f} recordings/text "
        f"(min {int(pool_stats['min_recordings_per_text'])}, "
        f"max {int(pool_stats['max_recordings_per_text'])})"
    )
    print_pool_table(f"{name} mean-pool subjects per text", mean_pools)

    if run_perm:
        print(f"[{name}] skipping sentence-label permutations (expected 1/k_q, not a sampled ranking)")

    return {
        "n": len(texts),
        "n_unique_texts": len(order),
        "mean_pool_stats": pool_stats,
        "honest": honest_pools,
        "unique_text": unique_pools,
        "mean_pool": mean_pools,
        "permutations": None,
        "length_collisions": length_collision_stats(texts),
        "tie_break": "expected_uniform_among_best_length",
    }


def resolve_w_star(args: argparse.Namespace) -> float:
    if args.w_star is not None:
        return float(args.w_star)
    clip_json = Path(__file__).resolve().parent.parent / "reports" / "clip_bert_glove_combined.json"
    if clip_json.exists():
        meta = json.loads(clip_json.read_text(encoding="utf-8"))
        return float(meta.get("w_star", 1.0))
    return 1.0


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    if not args.checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    print("Building global unique-text split...")
    assigned, split_meta = build_global_split(
        args.cache_zuco1,
        args.cache_zuco2,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    test_recs = filter_records(assigned, splits={"test"})
    print(f"Test recordings: {len(test_recs)}")
    test_ds = TaggedEegDataset(test_recs, preload=False)

    print("Loading test EEG for swap donors...")
    meta, donor_eeg = load_test_meta(test_ds)
    donors, swap_stats = build_swap_donors(
        [m["subject"] for m in meta],
        [m["dataset"] for m in meta],
        [m["text"] for m in meta],
        [m["length"] for m in meta],
        args.seed,
    )
    print(
        "Swap donors: "
        f"exact_length={swap_stats['exact_length_rate']:.3f} "
        f"mean|Δn|={swap_stats['mean_abs_dn']:.2f} "
        f"same_subject={swap_stats['same_subject_rate']:.3f} "
        f"diff_text={swap_stats['different_text_rate']:.3f} "
        f"unique_donors={int(swap_stats['n_unique_donors'])}/{len(meta)}"
    )

    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    w_star = resolve_w_star(args)
    print(f"Using w*={w_star:g} (locked from CLIP val)")
    model = DualHeadClipModel(
        embed_dim=int(payload.get("embed_dim", 128)),
        hidden_dim=int(payload.get("mlp_hidden_dim", 256)),
        dropout=float(payload.get("mlp_dropout", 0.1)),
    ).to(device)
    model.load_trained_state(payload["model"], payload.get("subject_ids"))
    model.freeze_eegnet()
    print(
        f"Loaded {args.checkpoint} (epoch {payload.get('epoch')}, "
        f"val_r1_mean={payload.get('val_r1_mean')})"
    )

    datasets_all = [m["dataset"] for m in meta]
    geom_idx = stratified_indices(
        datasets_all,
        args.n_geometry,
        args.seed,
        DATASET_ZUCO1,
        DATASET_ZUCO2,
    )
    print(
        f"Geometry subset: n={len(geom_idx)} "
        f"zuco1={sum(1 for i in geom_idx if datasets_all[i]==DATASET_ZUCO1)} "
        f"zuco2={sum(1 for i in geom_idx if datasets_all[i]==DATASET_ZUCO2)}"
    )

    if not args.skip_geometry and geom_idx:
        z_by_control: dict[str, torch.Tensor] = {}
        for control in EEG_CONTROLS:
            packed = encode_pass(
                model,
                test_ds,
                device,
                args.eval_batch_size,
                control,
                donors,
                donor_eeg,
                args.seed,
                want_z=True,
                indices=geom_idx,
            )
            z_by_control[control] = packed["z"]
        z_clean = z_by_control["clean"]
        geom_rows: dict[str, dict] = {}
        for control in EEG_CONTROLS:
            if control == "clean":
                continue
            cos, delta = cosine_and_delta(z_clean, z_by_control[control])
            geom_rows[control] = {
                "cosine": summarize_vectors(cos),
                "rel_l2": summarize_vectors(delta),
                "cosine_values": [float(x) for x in cos],
                "rel_l2_values": [float(x) for x in delta],
            }
        print_geometry_table(geom_rows)
        geometry_report = {
            "checkpoint": str(args.checkpoint.resolve()),
            "n": len(geom_idx),
            "indices": geom_idx,
            "datasets": [datasets_all[i] for i in geom_idx],
            "z_space": "eegnet_mean_pool_unnormalized_128",
            "aliases": {"c_shuffle": "within_word_time", "c_noise": "matched_random"},
            "swap_donors": swap_stats,
            "corruptions": geom_rows,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        args.geometry_json.parent.mkdir(parents=True, exist_ok=True)
        args.geometry_json.write_text(
            json.dumps(geometry_report, indent=2, default=str), encoding="utf-8"
        )
        print(f"Wrote {args.geometry_json}")

    if args.skip_retrieval:
        return

    unique_texts = sorted({r.text for r in assigned})
    bert_bank, glove_bank = build_text_banks(unique_texts, device)
    pool_sizes = parse_pool_sizes(args.pool_sizes)
    scopes = {
        "pooled": None,
        DATASET_ZUCO1: DATASET_ZUCO1,
        DATASET_ZUCO2: DATASET_ZUCO2,
    }
    report: dict = {
        "checkpoint": str(args.checkpoint.resolve()),
        "w_star": w_star,
        "n_permutations": args.n_permutations,
        "swap_donors": swap_stats,
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "controls": {},
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }

    for control in EEG_CONTROLS:
        print("\n" + "=" * 60)
        print(f"{control}: EEG-input corruption (before EEGNet)")
        print("=" * 60)
        packed = encode_pass(
            model,
            test_ds,
            device,
            args.eval_batch_size,
            control,
            donors,
            donor_eeg,
            args.seed,
            want_z=False,
        )
        control_out: dict = {}
        for scope_name, keep in scopes.items():
            idx = scope_mask(packed["datasets"], keep)
            if not idx:
                continue
            hb, hg, tx = subset(idx, packed["h_bert"], packed["h_glove"], packed["texts"])
            print(f"\n----- {control} / {scope_name} n={len(tx)} -----")
            control_out[scope_name] = run_scope(
                f"{control}/{scope_name}",
                hb,
                hg,
                tx,
                bert_bank,
                glove_bank,
                w_star,
                pool_sizes,
                args.seed,
                args.n_permutations,
                args.perm_seed,
                run_perm=(control == "clean"),
            )
        report["controls"][control] = control_out

    print("\n" + "=" * 60)
    print("length_only: rank by -|n_query - n_gallery| on sentence_text word counts")
    print("=" * 60)
    all_texts = [m["text"] for m in meta]
    all_datasets = [m["dataset"] for m in meta]
    length_out: dict = {}
    for scope_name, keep in scopes.items():
        idx = scope_mask(all_datasets, keep)
        if not idx:
            continue
        tx = [all_texts[i] for i in idx]
        print(f"\n----- length_only / {scope_name} n={len(tx)} -----")
        length_out[scope_name] = run_length_scope(
            f"length_only/{scope_name}",
            tx,
            pool_sizes,
            args.seed,
            args.n_permutations,
            args.perm_seed,
            run_perm=False,
        )
    report["controls"]["length_only"] = length_out

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {args.output_json}")


if __name__ == "__main__":
    main()

