#!/usr/bin/env python3
"""Length-controlled CLIP retrieval + n_words Ridge on frozen EEG reps.

Isolation: writes
  reports/clip_bert_glove_combined/eval_length_controlled.json
Does not touch checkpoints, probe dirs, caches, eval_controls.json,
or eval_eeg_input_controls.json.

1) Retrieval: each EEG query sees a gallery of unique sentence_text strings
   matched on word count, so length has (almost) no rank signal.
   Primary: 5-way (true + 4 distractors). Prefer exact n_words, then |Δn|=1,
   then wider rings until the gallery is full. Chance top-1 is exactly 1/5.
   Also: variable-k exact gallery G_q = {s : n_s = n_q}, drop singleton
   lengths; chance = mean_q 1/k_q.

2) Length probe: freeze EEGNet 128-d z and the CLIP BERT head. Ridge
   n_words from train sentence prototypes; evaluate on held-out sentences.

Corruptions are the EEG-input suite (no word-order shuffle). w* from CLIP val.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from dual_head_clip import DualHeadClipModel, TaggedEegDataset, build_text_banks, collate_tagged_batch
from eeg_input_controls import (
    build_exact_length_galleries,
    build_fixed_k_galleries,
    build_swap_donors,
    gallery_construction_stats,
    length_oracle_expected,
    rank_metrics,
    text_n_words,
)
from evaluate_clip_bert_glove import mean_pool_by_text, scope_mask, subset
from evaluate_clip_eeg_controls import EEG_CONTROLS, apply_corruption, load_test_meta, resolve_w_star
from global_text_split import DATASET_ZUCO1, DATASET_ZUCO2, build_global_split, filter_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Length-controlled CLIP retrieval and n_words Ridge probes.",
    )
    parser.add_argument("--cache-zuco1", type=Path, default=Path("../datasets/cache_word_locked_zuco1"))
    parser.add_argument("--cache-zuco2", type=Path, default=Path("../datasets/cache_word_locked"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("../checkpoints/clip_bert_glove_combined/best.pt"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("../reports/clip_bert_glove_combined/eval_length_controlled.json"),
    )
    parser.add_argument("--w-star", type=float, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gallery-k", type=int, default=5, help="Fixed gallery size (true + k-1).")
    parser.add_argument("--skip-retrieval", action="store_true")
    parser.add_argument("--skip-ridge", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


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
    indices: list[int] | None = None,
    want_raw: bool = True,
) -> dict:
    """One forward: z (R^128), CLIP BERT/GloVe heads (raw + L2)."""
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
    raw_bert_parts: list[torch.Tensor] = []
    bert_parts: list[torch.Tensor] = []
    glove_parts: list[torch.Tensor] = []
    texts: list[str] = []
    datasets: list[str] = []
    keep = set(indices)
    offset = 0
    for batch in tqdm(loader, desc=f"encode {control}", leave=False):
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
        z = model.encode_z(eeg, lengths, subj)
        h_bert_raw = model.head_bert(z)
        h_glove_raw = model.head_glove(z)
        h_bert = F.normalize(h_bert_raw, p=2, dim=-1)
        h_glove = F.normalize(h_glove_raw, p=2, dim=-1)
        use_t = torch.tensor(use, dtype=torch.long)
        z_parts.append(z.cpu()[use_t])
        if want_raw:
            raw_bert_parts.append(h_bert_raw.cpu()[use_t])
        bert_parts.append(h_bert.cpu()[use_t])
        glove_parts.append(h_glove.cpu()[use_t])
        for k in use:
            texts.append(batch["sentence_texts"][k])
            datasets.append(batch["datasets"][k])
    out: dict = {
        "texts": texts,
        "datasets": datasets,
        "z": torch.cat(z_parts, dim=0) if z_parts else torch.zeros(0, model.embed_dim),
        "h_bert": torch.cat(bert_parts, dim=0) if bert_parts else torch.zeros(0, 768),
        "h_glove": torch.cat(glove_parts, dim=0) if glove_parts else torch.zeros(0, 300),
    }
    if want_raw:
        out["h_bert_raw"] = (
            torch.cat(raw_bert_parts, dim=0) if raw_bert_parts else torch.zeros(0, 768)
        )
    return out


def compact_galleries(galleries: dict[str, dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for text, spec in galleries.items():
        row = {
            "k": int(spec["k"]),
            "n_query": int(spec["n_query"]),
            "n_gallery": [int(x) for x in spec["n_gallery"]],
            "max_abs_dn": int(spec.get("max_abs_dn", 0)),
            "match_mode": spec.get("match_mode"),
        }
        if "n_exact_distractors" in spec:
            row["n_exact_distractors"] = int(spec["n_exact_distractors"])
        out[text] = row
    return out


def retrieve_against_galleries(
    h_bert: torch.Tensor,
    h_glove: torch.Tensor,
    texts: list[str],
    galleries: dict[str, dict],
    bert_bank: dict[str, torch.Tensor],
    glove_bank: dict[str, torch.Tensor],
    w: float,
    *,
    min_k: int = 1,
) -> dict:
    ranks: list[float] = []
    k_list: list[int] = []
    oracle_r1: list[float] = []
    oracle_r5: list[float] = []
    oracle_mrr: list[float] = []
    n_dropped = 0
    for i, text in enumerate(texts):
        spec = galleries.get(text)
        if spec is None:
            n_dropped += 1
            continue
        k = int(spec["k"])
        if k < min_k:
            n_dropped += 1
            continue
        gallery = spec["gallery"]
        t_bert = torch.stack([bert_bank[t] for t in gallery], dim=0)
        t_glove = torch.stack([glove_bank[t] for t in gallery], dim=0)
        sim = float(w) * (h_bert[i] @ t_bert.T) + (1.0 - float(w)) * (h_glove[i] @ t_glove.T)
        order = sim.argsort(descending=True)
        rank = int((order == 0).nonzero(as_tuple=False).item()) + 1
        ranks.append(float(rank))
        k_list.append(k)
        o1, o5, om = length_oracle_expected(int(spec["n_query"]), spec["n_gallery"])
        oracle_r1.append(o1)
        oracle_r5.append(o5)
        oracle_mrr.append(om)

    ranks_np = np.asarray(ranks, dtype=np.float64)
    k_np = np.asarray(k_list, dtype=np.float64)
    fixed = len(set(k_list)) == 1 and len(k_list) > 0
    metrics = rank_metrics(
        ranks_np,
        k_gallery=None if fixed else k_np,
        fixed_k=int(k_list[0]) if fixed else None,
    )
    if fixed and k_list:
        metrics["chance_top1"] = 1.0 / float(k_list[0])
        metrics["n_gallery"] = float(k_list[0])
    metrics["n_dropped"] = float(n_dropped)
    oracle = {
        "top1": float(np.mean(oracle_r1)) if oracle_r1 else float("nan"),
        "top5": float(np.mean(oracle_r5)) if oracle_r5 else float("nan"),
        "mrr": float(np.mean(oracle_mrr)) if oracle_mrr else float("nan"),
        "n_queries": float(len(oracle_r1)),
    }
    metrics["length_oracle"] = oracle
    return metrics


def print_retrieval_row(title: str, metrics: dict) -> None:
    oracle = metrics.get("length_oracle") or {}
    print(
        f"{title:<42} R@1={metrics['top1']:.4f}  "
        f"chance={metrics.get('chance_top1', float('nan')):.4f}  "
        f"MRR={metrics['mrr']:.4f}  "
        f"n={int(metrics['n_queries'])}  "
        f"len_oracle_R@1={oracle.get('top1', float('nan')):.4f}"
    )


def fit_ridge(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray) -> dict:
    dummy = np.full_like(y_eval, float(np.mean(y_train)), dtype=np.float64)
    dummy_mae = float(mean_absolute_error(y_eval, dummy))
    dummy_r2 = float(r2_score(y_eval, dummy)) if np.std(y_eval) > 1e-12 else float("nan")
    if np.std(y_train) < 1e-12:
        return {
            "skipped": True,
            "reason": "zero_variance_train",
            "r2": float("nan"),
            "pearson": float("nan"),
            "pearson_p": float("nan"),
            "mae": dummy_mae,
            "dummy_mae": dummy_mae,
            "dummy_r2": dummy_r2,
            "alpha": None,
            "n_train": int(x_train.shape[0]),
            "n_eval": int(x_eval.shape[0]),
            "n_features": int(x_train.shape[1]),
        }
    scaler = StandardScaler()
    xtr = scaler.fit_transform(x_train)
    xev = scaler.transform(x_eval)
    model = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(xtr, y_train)
    pred = model.predict(xev)
    pearson = pearsonr(y_eval, pred)
    return {
        "skipped": False,
        "r2": float(r2_score(y_eval, pred)),
        "pearson": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "mae": float(mean_absolute_error(y_eval, pred)),
        "dummy_mae": dummy_mae,
        "dummy_r2": dummy_r2,
        "alpha": float(model.alpha_),
        "n_train": int(x_train.shape[0]),
        "n_eval": int(x_eval.shape[0]),
        "n_features": int(x_train.shape[1]),
        "y_eval_mean": float(np.mean(y_eval)),
        "y_eval_std": float(np.std(y_eval)),
        "pred_mean": float(np.mean(pred)),
        "pred_std": float(np.std(pred)),
    }


def prototypes_from_recordings(
    matrix: np.ndarray,
    texts: list[str],
    *,
    l2_normalize: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, text in enumerate(texts):
        groups[text].append(i)
    order = sorted(groups)
    rows = []
    for text in order:
        proto = matrix[groups[text]].mean(axis=0)
        if l2_normalize:
            norm = float(np.linalg.norm(proto))
            proto = proto / max(norm, 1e-12)
        rows.append(proto)
    x = np.stack(rows, axis=0).astype(np.float64)
    y = np.asarray([float(text_n_words(t)) for t in order], dtype=np.float64)
    return x, y, order


def encode_clean_split(
    model: DualHeadClipModel,
    recs,
    device: torch.device,
    batch_size: int,
    label: str,
) -> dict:
    ds = TaggedEegDataset(recs, preload=False)
    packed = encode_pass(
        model,
        ds,
        device,
        batch_size,
        "clean",
        donors=[],
        donor_eeg=[],
        seed=0,
        want_raw=True,
    )
    print(f"Encoded {label}: n={len(packed['texts'])} unique={len(set(packed['texts']))}")
    return packed


def query_weighted_gallery_stats(
    texts: list[str],
    galleries: dict[str, dict],
    *,
    min_k: int,
) -> dict:
    modes: dict[str, int] = defaultdict(int)
    max_dn: list[int] = []
    n_keep = 0
    n_exact = 0
    for text in texts:
        spec = galleries.get(text)
        if spec is None or int(spec["k"]) < min_k:
            continue
        n_keep += 1
        modes[str(spec.get("match_mode", ""))] += 1
        dn = int(spec.get("max_abs_dn", 0))
        max_dn.append(dn)
        if dn == 0:
            n_exact += 1
    return {
        "n_queries": int(n_keep),
        "n_exact_length": int(n_exact),
        "exact_length_rate": float(n_exact / max(n_keep, 1)),
        "mean_max_abs_dn": float(np.mean(max_dn)) if max_dn else float("nan"),
        "match_mode_counts": dict(modes),
    }


def run_scope_retrieval(
    name: str,
    packed: dict,
    idx: list[int],
    fixed_g: dict[str, dict],
    exact_g: dict[str, dict],
    bert_bank: dict[str, torch.Tensor],
    glove_bank: dict[str, torch.Tensor],
    w: float,
    gallery_k: int,
) -> dict:
    hb, hg, tx = subset(idx, packed["h_bert"], packed["h_glove"], packed["texts"])
    unique_fixed = retrieve_against_galleries(
        hb, hg, tx, fixed_g, bert_bank, glove_bank, w, min_k=gallery_k
    )
    unique_exact = retrieve_against_galleries(
        hb, hg, tx, exact_g, bert_bank, glove_bank, w, min_k=2
    )
    p_bert, p_glove, pooled_texts, pool_stats = mean_pool_by_text(hb, hg, tx)
    mean_fixed = retrieve_against_galleries(
        p_bert, p_glove, pooled_texts, fixed_g, bert_bank, glove_bank, w, min_k=gallery_k
    )
    mean_exact = retrieve_against_galleries(
        p_bert, p_glove, pooled_texts, exact_g, bert_bank, glove_bank, w, min_k=2
    )
    print(f"\n----- {name} n={len(tx)} unique={len(set(tx))} -----")
    print(f"{gallery_k}-way unique-text (chance=1/{gallery_k})")
    print_retrieval_row("  unique-text", unique_fixed)
    print_retrieval_row("  mean-pool", mean_fixed)
    print("exact-length variable-k (drop k=1; chance=mean 1/k_q)")
    print_retrieval_row("  unique-text", unique_exact)
    print_retrieval_row("  mean-pool", mean_exact)
    unique_fixed["query_gallery_stats"] = query_weighted_gallery_stats(
        tx, fixed_g, min_k=gallery_k
    )
    unique_exact["query_gallery_stats"] = query_weighted_gallery_stats(
        tx, exact_g, min_k=2
    )
    mean_fixed["query_gallery_stats"] = query_weighted_gallery_stats(
        pooled_texts, fixed_g, min_k=gallery_k
    )
    mean_exact["query_gallery_stats"] = query_weighted_gallery_stats(
        pooled_texts, exact_g, min_k=2
    )
    return {
        "n": len(tx),
        "n_unique_texts": len(set(tx)),
        "mean_pool_stats": pool_stats,
        "fixed_k": {"unique_text": unique_fixed, "mean_pool": mean_fixed},
        "variable_exact": {"unique_text": unique_exact, "mean_pool": mean_exact},
    }


def main() -> None:
    args = parse_args()
    if args.gallery_k < 2:
        raise SystemExit("--gallery-k must be >= 2")
    n_distractors = int(args.gallery_k) - 1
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
    train_recs = filter_records(assigned, splits={"train"})
    val_recs = filter_records(assigned, splits={"val"})
    test_recs = filter_records(assigned, splits={"test"})
    print(
        f"Recordings train={len(train_recs)} val={len(val_recs)} test={len(test_recs)}"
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

    unique_texts = sorted({r.text for r in assigned})
    bert_bank, glove_bank = build_text_banks(unique_texts, device)

    report: dict = {
        "checkpoint": str(args.checkpoint.resolve()),
        "w_star": w_star,
        "gallery_k": int(args.gallery_k),
        "protocol": {
            "fixed_k": (
                f"true sentence + {n_distractors} unique-text distractors; "
                "prefer exact n_words, then |Δn|=1, then wider rings; "
                f"chance top-1 = 1/{args.gallery_k}"
            ),
            "variable_exact": (
                "gallery = all unique test texts with the same n_words; "
                "drop queries with k_q=1; chance top-1 = mean 1/k_q"
            ),
            "n_words": "len(sentence_text.split()), not EEG lengths",
            "ridge": (
                "RidgeCV on train unique-text prototypes → n_words; "
                "eval on val/test unique-text prototypes"
            ),
        },
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "controls": {},
        "length_probe": {},
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    clean_test_packed: dict | None = None

    scopes = {
        "pooled": None,
        DATASET_ZUCO1: DATASET_ZUCO1,
        DATASET_ZUCO2: DATASET_ZUCO2,
    }

    if not args.skip_retrieval:
        print("Loading test EEG for swap donors...")
        test_ds = TaggedEegDataset(test_recs, preload=False)
        meta, donor_eeg = load_test_meta(test_ds)
        donors, swap_stats = build_swap_donors(
            [m["subject"] for m in meta],
            [m["dataset"] for m in meta],
            [m["text"] for m in meta],
            [m["length"] for m in meta],
            args.seed,
        )
        report["swap_donors"] = swap_stats
        print(
            "Swap donors: "
            f"exact_length={swap_stats['exact_length_rate']:.3f} "
            f"mean|Δn|={swap_stats['mean_abs_dn']:.2f}"
        )

        all_texts = [m["text"] for m in meta]
        all_datasets = [m["dataset"] for m in meta]
        gallery_dump: dict[str, dict] = {}
        galleries_fixed: dict[str, dict[str, dict]] = {}
        galleries_exact: dict[str, dict[str, dict]] = {}
        for scope_name, keep in scopes.items():
            idx = scope_mask(all_datasets, keep)
            tx = [all_texts[i] for i in idx]
            unique_scope = sorted(set(tx))
            fixed_g = build_fixed_k_galleries(
                unique_scope, n_distractors=n_distractors, seed=args.seed
            )
            exact_g = build_exact_length_galleries(unique_scope)
            galleries_fixed[scope_name] = fixed_g
            galleries_exact[scope_name] = exact_g
            skipped = [t for t in unique_scope if t not in fixed_g]
            k_exact = [exact_g[t]["k"] for t in unique_scope]
            n_k1 = sum(1 for k in k_exact if k == 1)
            stats = gallery_construction_stats(fixed_g)
            print(
                f"\nGalleries / {scope_name}: {len(unique_scope)} unique texts, "
                f"{len(fixed_g)} with {args.gallery_k}-way "
                f"(skipped={len(skipped)}), exact-all k=1 excluded={n_k1}"
            )
            print(
                f"  5-way match modes: {stats['match_mode_counts']} "
                f"exact={stats['n_exact_length_galleries']} "
                f"mean max|Δn|={stats['mean_max_abs_dn']:.2f}"
            )
            gallery_dump[scope_name] = {
                "n_unique_texts": len(unique_scope),
                "n_skipped_fixed_k": len(skipped),
                "n_exact_k1_dropped": int(n_k1),
                "fixed_k": stats,
                "variable_exact": gallery_construction_stats(exact_g),
                "per_text_fixed_k": compact_galleries(fixed_g),
            }
        report["galleries"] = gallery_dump

        for control in EEG_CONTROLS:
            print("\n" + "=" * 60)
            print(f"{control}: length-controlled retrieval")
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
                want_raw=(control == "clean"),
            )
            if control == "clean":
                clean_test_packed = packed
            control_out: dict = {}
            for scope_name, keep in scopes.items():
                idx = scope_mask(packed["datasets"], keep)
                if not idx:
                    continue
                control_out[scope_name] = run_scope_retrieval(
                    f"{control}/{scope_name}",
                    packed,
                    idx,
                    galleries_fixed[scope_name],
                    galleries_exact[scope_name],
                    bert_bank,
                    glove_bank,
                    w_star,
                    args.gallery_k,
                )
            report["controls"][control] = control_out

    if not args.skip_ridge:
        print("\n" + "=" * 60)
        print("Ridge n_words from frozen EEG representations (sentence prototypes)")
        print("=" * 60)
        train_packed = encode_clean_split(
            model, train_recs, device, args.eval_batch_size, "train"
        )
        val_packed = encode_clean_split(
            model, val_recs, device, args.eval_batch_size, "val"
        )
        if args.skip_retrieval or clean_test_packed is None:
            test_packed = encode_clean_split(
                model, test_recs, device, args.eval_batch_size, "test"
            )
        else:
            test_packed = clean_test_packed

        feature_specs = [
            ("eegnet_128", "z", False),
            ("clip_bert_proj", "h_bert_raw", False),
            ("clip_bert_l2", "h_bert", True),
        ]
        probe_out: dict[str, dict] = {}
        print(
            f"{'feature':<18} {'split':<5} {'R2':>8} {'pearson':>8} {'MAE':>8} "
            f"{'dummyMAE':>9} {'alpha':>10}"
        )
        for feat_name, key, l2 in feature_specs:
            x_tr, y_tr, _ = prototypes_from_recordings(
                train_packed[key].numpy(),
                train_packed["texts"],
                l2_normalize=l2,
            )
            x_va, y_va, _ = prototypes_from_recordings(
                val_packed[key].numpy(), val_packed["texts"], l2_normalize=l2
            )
            x_te, y_te, _ = prototypes_from_recordings(
                test_packed[key].numpy(), test_packed["texts"], l2_normalize=l2
            )
            x_held = np.concatenate([x_va, x_te], axis=0)
            y_held = np.concatenate([y_va, y_te], axis=0)
            entry = {
                "n_train_prototypes": int(x_tr.shape[0]),
                "n_features": int(x_tr.shape[1]),
                "l2_normalize": bool(l2),
                "source": key,
            }
            for split_name, xe, ye in (
                ("val", x_va, y_va),
                ("test", x_te, y_te),
                ("held_out", x_held, y_held),
            ):
                stats = fit_ridge(x_tr, y_tr, xe, ye)
                entry[split_name] = stats
                alpha = stats["alpha"]
                alpha_s = f"{alpha:.3g}" if alpha is not None else "na"
                print(
                    f"{feat_name:<18} {split_name:<5} {stats['r2']:8.3f} "
                    f"{stats['pearson']:8.3f} {stats['mae']:8.3f} "
                    f"{stats['dummy_mae']:9.3f} {alpha_s:>10}"
                )
            probe_out[feat_name] = entry
        report["length_probe"] = {
            "target": "n_words = len(sentence_text.split())",
            "train_n_prototypes": int(len({t for t in train_packed["texts"]})),
            "val_n_prototypes": int(len({t for t in val_packed["texts"]})),
            "test_n_prototypes": int(len({t for t in test_packed["texts"]})),
            "features": probe_out,
        }

    report["updated_at"] = datetime.now().isoformat(timespec="seconds")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {args.output_json}")


if __name__ == "__main__":
    main()
