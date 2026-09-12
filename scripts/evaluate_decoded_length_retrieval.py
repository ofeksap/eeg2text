#!/usr/bin/env python3
"""59-way unique-text retrieval using Ridge-decoded length from frozen EEG.

Isolation: writes
  reports/clip_bert_glove_combined/eval_decoded_length_retrieval.json
Does not touch checkpoints, probe dirs, caches, or existing eval JSON files.

Ridge n̂ = f(z) is fit on train unique-text prototypes (same protocol as the
length probe). Each test EEG query i is scored against the 59 unique test
texts by score(i,j) = -|n̂_i - n_j|. Ties: expected uniform among closest n_j.

Compare unique-text R@1 to CLIP BERT cosine (from eval_eeg_input_controls) and
chance 1/59.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

from dual_head_clip import DualHeadClipModel
from eeg_input_controls import (
    expected_decoded_length_metrics,
    expected_length_metrics,
    text_n_words,
    unique_text_length_gallery,
)
from evaluate_clip_bert_glove import scope_mask
from evaluate_clip_length_controlled import encode_clean_split, prototypes_from_recordings
from global_text_split import DATASET_ZUCO1, DATASET_ZUCO2, build_global_split, filter_records


CLIP_CONTROLS_JSON = Path("../reports/clip_bert_glove_combined/eval_eeg_input_controls.json")

FEATURE_SPECS = (
    ("eegnet_128", "z", False, "decoded length from EEGNet z (R^128)"),
    ("clip_bert_l2", "h_bert", True, "decoded length from CLIP BERT embedding (L2)"),
    ("clip_bert_proj", "h_bert_raw", False, "decoded length from CLIP BERT head (pre-L2)"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrieve 59 unique test texts using Ridge-decoded n_words.",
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
        default=Path("../reports/clip_bert_glove_combined/eval_decoded_length_retrieval.json"),
    )
    parser.add_argument(
        "--clip-controls-json",
        type=Path,
        default=CLIP_CONTROLS_JSON,
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def fit_decoder(x_train: np.ndarray, y_train: np.ndarray):
    scaler = StandardScaler()
    xtr = scaler.fit_transform(x_train)
    ridge = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(xtr, y_train)

    def predict(x: np.ndarray) -> np.ndarray:
        return np.asarray(ridge.predict(scaler.transform(x)), dtype=np.float64)

    return predict, float(ridge.alpha_)


def recording_matrix(packed: dict, key: str, l2_normalize: bool) -> np.ndarray:
    x = np.asarray(packed[key].numpy(), dtype=np.float64)
    if not l2_normalize:
        return x
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def prediction_stats(n_hat: np.ndarray, n_true: np.ndarray) -> dict[str, float]:
    n_hat = np.asarray(n_hat, dtype=np.float64).reshape(-1)
    n_true = np.asarray(n_true, dtype=np.float64).reshape(-1)
    dummy = np.full_like(n_true, float(np.mean(n_true)))
    pearson = pearsonr(n_true, n_hat)
    return {
        "r2": float(r2_score(n_true, n_hat)) if np.std(n_true) > 1e-12 else float("nan"),
        "pearson": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "mae": float(mean_absolute_error(n_true, n_hat)),
        "dummy_mae": float(mean_absolute_error(n_true, dummy)),
        "n_hat_mean": float(n_hat.mean()),
        "n_hat_std": float(n_hat.std()),
        "n_true_mean": float(n_true.mean()),
        "n_true_std": float(n_true.std()),
    }


def load_clip_unique_text_r1(path: Path) -> dict[str, float]:
    if not path.exists():
        return {
            "clip_bert_unique_text_r1": 0.044565215706825256,
            "chance_top1": 1.0 / 59.0,
            "source": "hardcoded_eval_eeg_input_controls_clean_pooled",
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    row = payload["controls"]["clean"]["pooled"]["unique_text"]["full"]
    return {
        "clip_bert_unique_text_r1": float(row["top1"]),
        "clip_bert_unique_text_top5": float(row.get("top5", float("nan"))),
        "clip_bert_unique_text_mrr": float(row.get("mrr", float("nan"))),
        "chance_top1": float(row.get("chance_top1", 1.0 / float(row.get("n_gallery", 59)))),
        "n_queries": float(row.get("n_queries", 920)),
        "n_gallery": float(row.get("n_gallery", 59)),
        "source": str(path.resolve()),
    }


def run_decoded_scope(
    texts: list[str],
    n_hat: np.ndarray,
    packed_features: np.ndarray,
    *,
    l2_after_mean: bool,
    predict,
) -> dict:
    order, labels, n_gallery = unique_text_length_gallery(texts)
    n_true = np.asarray([text_n_words(t) for t in texts], dtype=np.float64)
    unique_metrics = expected_decoded_length_metrics(n_hat, n_gallery, labels)
    oracle = expected_length_metrics(
        [int(text_n_words(t)) for t in texts],
        n_gallery,
        labels,
        pool_sizes=(),
    )["full"]

    groups: dict[str, list[int]] = {}
    for i, text in enumerate(texts):
        groups.setdefault(text, []).append(i)
    pooled_order = sorted(groups)
    pooled_rows = []
    for text in pooled_order:
        proto = packed_features[groups[text]].mean(axis=0)
        if l2_after_mean:
            proto = proto / max(float(np.linalg.norm(proto)), 1e-12)
        pooled_rows.append(proto)
    x_pool = np.stack(pooled_rows, axis=0)
    n_hat_pool = predict(x_pool)
    _, labels_pool, n_gallery_pool = unique_text_length_gallery(pooled_order)
    mean_metrics = expected_decoded_length_metrics(n_hat_pool, n_gallery_pool, labels_pool)
    oracle_pool = expected_length_metrics(
        [int(text_n_words(t)) for t in pooled_order],
        n_gallery_pool,
        labels_pool,
        pool_sizes=(),
    )["full"]
    return {
        "n": len(texts),
        "n_unique_texts": len(order),
        "unique_text": unique_metrics,
        "mean_pool": mean_metrics,
        "true_length_oracle": {"unique_text": oracle, "mean_pool": oracle_pool},
        "recording_n_hat_vs_true": prediction_stats(n_hat, n_true),
        "prototype_n_hat_vs_true": prediction_stats(
            n_hat_pool,
            np.asarray([float(text_n_words(t)) for t in pooled_order]),
        ),
    }


def print_compare_table(
    clip_r1: float,
    chance: float,
    decoded: dict[str, dict],
    n_gallery: int,
) -> None:
    print("\n=== 59-way unique-text R@1 (pooled test) ===")
    print(f"{'method':<40} {'R@1':>8} {'vs chance':>10}")
    print("-" * 62)
    rows = [
        ("CLIP BERT (cosine)", clip_r1),
        (
            "decoded length EEGNet",
            decoded["eegnet_128"]["pooled"]["unique_text"]["top1"],
        ),
        (
            "decoded length CLIP embeddings",
            decoded["clip_bert_l2"]["pooled"]["unique_text"]["top1"],
        ),
        (f"chance (1/{n_gallery})", chance),
    ]
    for name, val in rows:
        print(f"{name:<40} {val:8.4f} {val / chance:10.2f}×")
    print(
        "decoded CLIP BERT pre-L2 "
        f"R@1={decoded['clip_bert_proj']['pooled']['unique_text']['top1']:.4f} "
        "(not in the 4-way table)"
    )
    print(
        "true-length oracle "
        f"R@1={decoded['eegnet_128']['pooled']['true_length_oracle']['unique_text']['top1']:.4f} "
        "(n̂ replaced by true n_i; same 59-way gallery)"
    )
    print("Tie-break for decoded/oracle: expected uniform among closest n_j.")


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
    train_recs = filter_records(assigned, splits={"train"})
    test_recs = filter_records(assigned, splits={"test"})
    print(f"Recordings train={len(train_recs)} test={len(test_recs)}")

    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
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

    train_packed = encode_clean_split(
        model, train_recs, device, args.eval_batch_size, "train"
    )
    test_packed = encode_clean_split(
        model, test_recs, device, args.eval_batch_size, "test"
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    clip_ref = load_clip_unique_text_r1(args.clip_controls_json)
    scopes = {
        "pooled": None,
        DATASET_ZUCO1: DATASET_ZUCO1,
        DATASET_ZUCO2: DATASET_ZUCO2,
    }

    decoded: dict[str, dict] = {}
    probe_check: dict[str, dict] = {}
    for feat_name, key, l2, _desc in FEATURE_SPECS:
        x_tr, y_tr, _ = prototypes_from_recordings(
            train_packed[key].numpy(), train_packed["texts"], l2_normalize=l2
        )
        x_te_proto, y_te_proto, _ = prototypes_from_recordings(
            test_packed[key].numpy(), test_packed["texts"], l2_normalize=l2
        )
        predict, alpha = fit_decoder(x_tr, y_tr)
        n_hat_proto = predict(x_te_proto)
        probe_check[feat_name] = {
            "alpha": alpha,
            "n_train_prototypes": int(x_tr.shape[0]),
            "n_features": int(x_tr.shape[1]),
            "test_prototypes": prediction_stats(n_hat_proto, y_te_proto),
        }
        x_te = recording_matrix(test_packed, key, l2_normalize=l2)
        n_hat = predict(x_te)
        feat_out: dict = {}
        print(f"\n----- decoder {feat_name} alpha={alpha:.4g} -----")
        for scope_name, keep in scopes.items():
            idx = scope_mask(test_packed["datasets"], keep)
            if not idx:
                continue
            texts = [test_packed["texts"][i] for i in idx]
            n_hat_s = n_hat[np.asarray(idx, dtype=np.int64)]
            x_s = x_te[np.asarray(idx, dtype=np.int64)]
            row = run_decoded_scope(
                texts,
                n_hat_s,
                x_s,
                l2_after_mean=l2,
                predict=predict,
            )
            feat_out[scope_name] = row
            ut = row["unique_text"]
            print(
                f"{feat_name}/{scope_name} unique-text "
                f"R@1={ut['top1']:.4f} chance={ut['chance_top1']:.4f} "
                f"mean_k={ut['mean_k']:.2f} "
                f"true_in_best_bin={ut['frac_true_in_best_bin']:.3f} "
                f"n={int(ut['n_queries'])} gallery={int(ut['n_gallery'])}"
            )
        decoded[feat_name] = feat_out

    n_gallery = int(
        decoded["eegnet_128"]["pooled"]["unique_text"]["n_gallery"]
    )
    chance = 1.0 / n_gallery
    print_compare_table(
        clip_ref["clip_bert_unique_text_r1"],
        chance,
        decoded,
        n_gallery,
    )

    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "protocol": {
            "score": "score(i,j)=-|n_hat_i - n_j|",
            "n_hat": "RidgeCV on train unique-text prototypes, applied to each test EEG query",
            "n_j": "len(sentence_text.split()) of unique test texts",
            "gallery": "unique-text 59-way (same as CLIP unique-text eval)",
            "tie_break": "expected uniform among gallery items with closest n_j",
            "clip_bert_r1_source": clip_ref.get("source"),
        },
        "clip_bert_reference": clip_ref,
        "ridge_train_check": probe_check,
        "decoded": decoded,
        "comparison_pooled_unique_text_r1": {
            "clip_bert": clip_ref["clip_bert_unique_text_r1"],
            "decoded_length_eegnet": decoded["eegnet_128"]["pooled"]["unique_text"]["top1"],
            "decoded_length_clip_embeddings": decoded["clip_bert_l2"]["pooled"]["unique_text"]["top1"],
            "decoded_length_clip_proj": decoded["clip_bert_proj"]["pooled"]["unique_text"]["top1"],
            "true_length_oracle": decoded["eegnet_128"]["pooled"]["true_length_oracle"]["unique_text"]["top1"],
            "chance": chance,
        },
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {args.output_json}")


if __name__ == "__main__":
    main()
