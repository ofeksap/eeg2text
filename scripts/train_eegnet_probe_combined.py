#!/usr/bin/env python3
"""Train a shared EEGNet on ZuCo 1.0 + 2.0 with within-dataset SupCon.

Isolation: writes only checkpoints/eegnet_probe_combined and
reports/eegnet_probe_combined (plus reports/probe_eegnet_combined.json).
Does not touch eegnet_probe, eegnet_probe_zuco1, or either cache.

- Global split by unique sentence_text (union of both releases).
- Per-trial z-score on (105, 350) before EEGNet.
- Each step: 16 texts × 2 views from 1.0 AND from 2.0;
  L = 0.5 * L_1.0 + 0.5 * L_2.0. Backward is sequential (one dataset's
  graph at a time) so peak VRAM matches a single-dataset 16×2 probe.
  Overlapping strings are not cross-dataset positives.
- Gate: mean of held-out subject-z AUROC on 1.0 and on 2.0.
- Eval per dataset: z-AUROC, split-half ρ_reliability, leave-query-out
  unique-text EEG prototype retrieval (every recording is a query).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from itertools import cycle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from eegnet import EEGNetWordEncoder, encode_word_locked_batch
from global_text_split import (
    DATASET_ZUCO1,
    DATASET_ZUCO2,
    Recording,
    as_dataset_tuples,
    build_global_split,
    filter_records,
)
from probe_sentence_signal import gate_verdict, l2_normalize, pair_scores, subject_zscore
from train_eegnet_probe import (
    TwoViewSentenceSampler,
    WordLockedEegDataset,
    collate_eeg_batch,
    extract_eegnet_state_dict,
    supervised_contrastive_loss,
    write_embedding_plots,
)


def encode_batch(encoder, eeg, lengths):
    return encode_word_locked_batch(
        encoder, eeg, lengths, apply_per_trial_zscore=True
    )


def dataset_supcon_backward(
    encoder: EEGNetWordEncoder,
    batch: dict,
    device: torch.device,
    logit_scale: torch.nn.Parameter,
) -> float:
    """One dataset's 0.5 * SupCon; backward immediately so the graph can free."""
    emb = encode_batch(encoder, batch["eeg"].to(device), batch["lengths"].to(device))
    loss = supervised_contrastive_loss(
        emb, batch_text_labels(batch["sentence_texts"], device), logit_scale
    )
    (0.5 * loss).backward()
    return float(loss.item())


def text_ids_from_strings(texts: np.ndarray | list[str]) -> np.ndarray:
    unique: dict[str, int] = {}
    ids: list[int] = []
    for text in texts:
        key = str(text)
        if key not in unique:
            unique[key] = len(unique)
        ids.append(unique[key])
    return np.asarray(ids, dtype=np.int64)


def batch_text_labels(texts: list[str], device: torch.device) -> torch.Tensor:
    unique: dict[str, int] = {}
    ids: list[int] = []
    for text in texts:
        if text not in unique:
            unique[text] = len(unique)
        ids.append(unique[text])
    return torch.tensor(ids, device=device, dtype=torch.long)


def group_indices_by_text(records: list[Recording]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        grouped[rec.text].append(i)
    return grouped


def make_loader(
    dataset: WordLockedEegDataset,
    records: list[Recording],
    n_sentences: int,
    n_views: int,
    seed: int,
) -> DataLoader:
    grouped = group_indices_by_text(records)
    sampler = TwoViewSentenceSampler(
        grouped, n_sentences=n_sentences, n_views=n_views, seed=seed
    )
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_eeg_batch,
        num_workers=0,
    )


@torch.no_grad()
def encode_records(
    encoder: EEGNetWordEncoder,
    dataset: WordLockedEegDataset,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    encoder.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_eeg_batch,
        num_workers=0,
    )
    vectors: list[np.ndarray] = []
    subjects: list[str] = []
    sentences: list[int] = []
    texts: list[str] = []
    for batch in loader:
        emb = encode_batch(
            encoder, batch["eeg"].to(device), batch["lengths"].to(device)
        )
        vectors.append(emb.cpu().numpy())
        subjects.extend(batch["subject_ids"])
        sentences.extend(batch["sentence_index"].tolist())
        texts.extend(batch["sentence_texts"])
    return (
        np.concatenate(vectors, axis=0),
        np.asarray(subjects),
        np.asarray(sentences, dtype=np.int64),
        np.asarray(texts, dtype=object),
    )


def split_half_reliability(
    vectors: np.ndarray,
    subjects: np.ndarray,
    texts: np.ndarray,
    n_splits: int = 10,
    group_size: int = 9,
    seed: int = 42,
) -> float:
    """Split-half RSA reliability over unique texts (no SBERT)."""
    from scipy.stats import spearmanr

    z_lookup: dict[tuple[str, str], np.ndarray] = {}
    text_subjects: dict[str, set[str]] = defaultdict(set)
    for i, (subject_id, text) in enumerate(zip(subjects.tolist(), texts.tolist())):
        sid = str(subject_id)
        key = str(text)
        z_lookup[(sid, key)] = np.asarray(vectors[i], dtype=np.float64)
        text_subjects[key].add(sid)
    all_subjects = sorted({str(s) for s in subjects.tolist()})
    size = min(group_size, len(all_subjects) // 2)
    if size < 1 or n_splits < 1:
        return float("nan")
    rng = np.random.default_rng(seed)
    rels: list[float] = []
    for _ in range(n_splits):
        order = all_subjects[:]
        rng.shuffle(order)
        group_a = set(order[:size])
        group_b = set(order[size : 2 * size])
        gallery: list[str] = []
        for text in sorted(text_subjects):
            subs = text_subjects[text]
            if not (subs & group_a) or not (subs & group_b):
                continue
            gallery.append(text)
        if len(gallery) < 3:
            continue
        proto_a = np.stack(
            [
                l2_normalize(
                    np.mean(
                        [z_lookup[(sid, text)] for sid in group_a if (sid, text) in z_lookup],
                        axis=0,
                        keepdims=True,
                    )
                )[0]
                for text in gallery
            ]
        )
        proto_b = np.stack(
            [
                l2_normalize(
                    np.mean(
                        [z_lookup[(sid, text)] for sid in group_b if (sid, text) in z_lookup],
                        axis=0,
                        keepdims=True,
                    )
                )[0]
                for text in gallery
            ]
        )
        x_a = l2_normalize(np.asarray(proto_a, dtype=np.float64), axis=1)
        x_b = l2_normalize(np.asarray(proto_b, dtype=np.float64), axis=1)
        r_a = x_a @ x_a.T
        r_b = x_b @ x_b.T
        iu = np.triu_indices(len(gallery), k=1)
        rels.append(float(spearmanr(r_a[iu], r_b[iu]).statistic))
    if not rels:
        return float("nan")
    return float(np.mean(rels))


def leave_query_out_text_retrieval(
    vectors: np.ndarray,
    texts: np.ndarray,
) -> dict[str, float | int]:
    """Every EEG recording is a query; gallery is one leave-query-out prototype per unique text."""
    x = l2_normalize(np.asarray(vectors, dtype=np.float64), axis=1)
    text_list = [str(t) for t in texts.tolist()]
    unique = sorted(set(text_list))
    text_to_id = {text: i for i, text in enumerate(unique)}
    ids = np.asarray([text_to_id[t] for t in text_list], dtype=np.int64)
    n_unique = len(unique)
    dim = x.shape[1]
    sums = np.zeros((n_unique, dim), dtype=np.float64)
    counts = np.zeros(n_unique, dtype=np.float64)
    np.add.at(sums, ids, x)
    np.add.at(counts, ids, 1.0)

    query_idx = np.where(counts[ids] >= 2.0)[0]
    ranks: list[int] = []
    hits = 0
    for i in query_idx:
        tid = int(ids[i])
        proto = sums / np.maximum(counts[:, None], 1.0)
        proto[tid] = (sums[tid] - x[i]) / max(counts[tid] - 1.0, 1.0)
        proto = l2_normalize(proto, axis=1)
        scores = proto @ x[i]
        target = float(scores[tid])
        rank = int(1 + np.sum(scores > target))
        ranks.append(rank)
        if rank == 1:
            hits += 1
    n_queries = len(ranks)
    chance = 1.0 / n_unique if n_unique else float("nan")
    return {
        "n_queries": n_queries,
        "n_skipped_singleton_text": int(len(text_list) - n_queries),
        "n_gallery_texts": n_unique,
        "recall_at_1": float(hits / n_queries) if n_queries else float("nan"),
        "mrr": float(np.mean([1.0 / r for r in ranks])) if ranks else float("nan"),
        "chance_recall_at_1": chance,
        "mean_rank": float(np.mean(ranks)) if ranks else float("nan"),
    }


def pair_stats_for_texts(
    vectors: np.ndarray,
    subjects: np.ndarray,
    texts: np.ndarray,
    seed: int,
) -> dict:
    return pair_scores(
        vectors,
        subjects,
        text_ids_from_strings(texts),
        max_neg_pairs=200_000,
        seed=seed,
    )


def evaluate_dataset_split(
    encoder: EEGNetWordEncoder,
    dataset: WordLockedEegDataset,
    device: torch.device,
    seed: int,
    group_size: int,
    n_splits: int,
) -> dict:
    vec, subj, _sent, texts = encode_records(encoder, dataset, device)
    raw = pair_stats_for_texts(vec, subj, texts, seed)
    z_vec = subject_zscore(vec, subj)
    z_stats = pair_stats_for_texts(z_vec, subj, texts, seed)
    rho_rel = split_half_reliability(
        z_vec, subj, texts, n_splits=n_splits, group_size=group_size, seed=seed
    )
    retrieval = leave_query_out_text_retrieval(z_vec, texts)
    auroc = float(z_stats["auroc_same_vs_diff_sentence"])
    verdict = gate_verdict(
        auroc,
        float(z_stats["cross_subject_nn_retrieval_top1"]),
        float(z_stats["cross_subject_nn_chance"]),
    )
    return {
        "n": int(vec.shape[0]),
        "n_unique_texts": int(len(set(str(t) for t in texts.tolist()))),
        "raw": raw,
        "subject_zscore": z_stats,
        "rho_reliability": rho_rel,
        "retrieval_loo_text_proto": retrieval,
        "gate_verdict_subject_zscore": verdict,
        "vectors": vec,
        "subjects": subj,
        "texts": texts,
        "sentence_indices": _sent,
    }


def heldout_z_auroc(
    encoder: EEGNetWordEncoder,
    dataset: WordLockedEegDataset,
    device: torch.device,
    seed: int,
) -> float:
    vec, subj, _sent, texts = encode_records(encoder, dataset, device)
    z_vec = subject_zscore(vec, subj)
    stats = pair_stats_for_texts(z_vec, subj, texts, seed)
    return float(stats["auroc_same_vs_diff_sentence"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Shared EEGNet probe on ZuCo 1.0 + 2.0 (within-dataset SupCon).",
    )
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
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("../checkpoints/eegnet_probe_combined"),
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("../reports/eegnet_probe_combined"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("../reports/probe_eegnet_combined.json"),
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--n-sentences", type=int, default=16)
    parser.add_argument("--n-views", type=int, default=2)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--group-size-zuco1", type=int, default=6)
    parser.add_argument("--group-size-zuco2", type=int, default=9)
    parser.add_argument("--n-gate-splits", type=int, default=10)
    parser.add_argument(
        "--preload",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep train/held-out EEG in RAM (default on).",
    )
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint is not None:
        args.skip_train = True
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("Building global unique-text split (union of 1.0 and 2.0)...")
    assigned, split_meta = build_global_split(
        args.cache_zuco1,
        args.cache_zuco2,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    print(json.dumps({k: v for k, v in split_meta.items() if k != "text_to_split"}, indent=2))

    def recs(dataset: str, splits: set[str] | None) -> list[Recording]:
        return filter_records(assigned, dataset=dataset, splits=splits)

    train_1 = recs(DATASET_ZUCO1, {"train"})
    train_2 = recs(DATASET_ZUCO2, {"train"})
    held_1 = recs(DATASET_ZUCO1, {"val", "test"})
    held_2 = recs(DATASET_ZUCO2, {"val", "test"})
    train_held_splits = {
        DATASET_ZUCO1: {"train": train_1, "heldout": held_1, "all": recs(DATASET_ZUCO1, None)},
        DATASET_ZUCO2: {"train": train_2, "heldout": held_2, "all": recs(DATASET_ZUCO2, None)},
    }
    print(
        f"Train 1.0={len(train_1)} 2.0={len(train_2)} | "
        f"held-out 1.0={len(held_1)} 2.0={len(held_2)}"
    )

    train_ds_1 = WordLockedEegDataset(as_dataset_tuples(train_1), preload=args.preload)
    train_ds_2 = WordLockedEegDataset(as_dataset_tuples(train_2), preload=args.preload)
    held_ds_1 = WordLockedEegDataset(as_dataset_tuples(held_1), preload=args.preload)
    held_ds_2 = WordLockedEegDataset(as_dataset_tuples(held_2), preload=args.preload)

    loader_1 = make_loader(train_ds_1, train_1, args.n_sentences, args.n_views, args.seed)
    loader_2 = make_loader(
        train_ds_2, train_2, args.n_sentences, args.n_views, args.seed + 1
    )
    print(f"Two-view batches/epoch: 1.0={len(loader_1)} 2.0={len(loader_2)}")

    encoder = EEGNetWordEncoder(
        embed_dim=args.embed_dim, dropout=args.dropout, normalize=True
    ).to(device)
    logit_scale = torch.nn.Parameter(
        torch.tensor(np.log(1.0 / 0.07), dtype=torch.float32, device=device)
    )
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"EEGNet params={n_params:,} | embed_dim={args.embed_dim} | per_trial_zscore=True")

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.plot_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.plot_dir / "global_text_split.json"
    split_path.write_text(
        json.dumps({k: v for k, v in split_meta.items() if k != "text_to_split"}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {split_path}")

    best_path = args.checkpoint or (args.checkpoint_dir / "best.pt")
    if not args.skip_train:
        optimizer = torch.optim.AdamW(
            list(encoder.parameters()) + [logit_scale],
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        best_mean = -1.0
        best_epoch = 0
        for epoch in range(1, args.epochs + 1):
            encoder.train()
            losses: list[float] = []
            losses_1: list[float] = []
            losses_2: list[float] = []
            n_steps = max(len(loader_1), len(loader_2))
            it_1, it_2 = cycle(loader_1), cycle(loader_2)
            for _ in tqdm(range(n_steps), desc=f"epoch {epoch:03d}", leave=False):
                batch_1 = next(it_1)
                batch_2 = next(it_2)
                optimizer.zero_grad(set_to_none=True)
                loss_1 = dataset_supcon_backward(encoder, batch_1, device, logit_scale)
                loss_2 = dataset_supcon_backward(encoder, batch_2, device, logit_scale)
                optimizer.step()
                losses.append(0.5 * loss_1 + 0.5 * loss_2)
                losses_1.append(loss_1)
                losses_2.append(loss_2)

            auroc_1 = heldout_z_auroc(encoder, held_ds_1, device, args.seed)
            auroc_2 = heldout_z_auroc(encoder, held_ds_2, device, args.seed)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            mean_auroc = 0.5 * (auroc_1 + auroc_2)
            mean_loss = float(np.mean(losses)) if losses else float("nan")
            print(
                f"Epoch {epoch:03d} | train L={mean_loss:.4f} "
                f"L1={float(np.mean(losses_1)):.4f} L2={float(np.mean(losses_2)):.4f} | "
                f"held-out z-AUROC 1.0={auroc_1:.4f} 2.0={auroc_2:.4f} mean={mean_auroc:.4f} | "
                f"tau {float(logit_scale.detach().exp()):.3f}"
            )
            if mean_auroc > best_mean:
                best_mean = mean_auroc
                best_epoch = epoch
                torch.save(
                    {
                        "encoder": encoder.state_dict(),
                        "logit_scale": logit_scale.detach().cpu(),
                        "epoch": epoch,
                        "val_auroc": mean_auroc,
                        "val_auroc_zuco1": auroc_1,
                        "val_auroc_zuco2": auroc_2,
                        "embed_dim": args.embed_dim,
                        "dropout": args.dropout,
                        "per_trial_zscore": True,
                        "n_sentences": args.n_sentences,
                        "n_views": args.n_views,
                        "split_seed": args.split_seed,
                    },
                    best_path,
                )
                print(f"Saved best checkpoint: {best_path}")
        print(f"Best mean held-out z-AUROC {best_mean:.4f} at epoch {best_epoch}")
    elif not best_path.is_file():
        raise SystemExit(f"--skip-train but missing {best_path}")

    payload = torch.load(best_path, map_location=device, weights_only=False)
    encoder.load_state_dict(extract_eegnet_state_dict(payload))
    print(
        f"Loaded {best_path} (epoch {payload.get('epoch')}, "
        f"val_auroc={payload.get('val_auroc')})"
    )

    group_size = {
        DATASET_ZUCO1: args.group_size_zuco1,
        DATASET_ZUCO2: args.group_size_zuco2,
    }
    label = {DATASET_ZUCO1: "ZuCo 1.0", DATASET_ZUCO2: "ZuCo 2.0"}
    dataset_stats: dict[str, dict] = {}
    plot_paths: dict[str, dict] = {}

    for ds_name, buckets in train_held_splits.items():
        ds_plot = args.plot_dir / ds_name
        ds_plot.mkdir(parents=True, exist_ok=True)
        split_eval: dict[str, dict] = {}
        for split_name, split_recs in buckets.items():
            if not split_recs:
                continue
            preload = args.preload and split_name in {"train", "heldout"}
            cached = {
                (DATASET_ZUCO1, "train"): train_ds_1,
                (DATASET_ZUCO2, "train"): train_ds_2,
                (DATASET_ZUCO1, "heldout"): held_ds_1,
                (DATASET_ZUCO2, "heldout"): held_ds_2,
            }.get((ds_name, split_name))
            eval_ds = cached or WordLockedEegDataset(
                as_dataset_tuples(split_recs), preload=preload
            )
            print(f"\n===== {label[ds_name]} {split_name} (n={len(split_recs)}) =====")
            result = evaluate_dataset_split(
                encoder,
                eval_ds,
                device,
                seed=args.seed,
                group_size=group_size[ds_name],
                n_splits=args.n_gate_splits,
            )
            z = result["subject_zscore"]
            retr = result["retrieval_loo_text_proto"]
            print(
                f"raw AUROC {result['raw']['auroc_same_vs_diff_sentence']:.4f} | "
                f"z-AUROC {z['auroc_same_vs_diff_sentence']:.4f} | "
                f"ρ_rel {result['rho_reliability']:.4f} | "
                f"R@1 {retr['recall_at_1']:.4f} (chance {retr['chance_recall_at_1']:.4f}) "
                f"MRR {retr['mrr']:.4f} | {result['gate_verdict_subject_zscore']}"
            )
            if split_name == "all":
                emb_path = ds_plot / "embeddings.npz"
                np.savez_compressed(
                    emb_path,
                    vectors=result["vectors"].astype(np.float32),
                    subjects=result["subjects"],
                    sentence_indices=result["sentence_indices"],
                    texts=np.asarray(result["texts"], dtype=object),
                    dataset=np.asarray([ds_name] * result["n"]),
                )
                print(f"Wrote {emb_path}")
                plot_paths[ds_name] = write_embedding_plots(
                    result["vectors"],
                    result["subjects"],
                    result["sentence_indices"],
                    ds_plot,
                    seed=args.seed,
                )
                plot_paths[ds_name]["embeddings"] = str(emb_path.resolve())
            split_eval[split_name] = {
                "n": result["n"],
                "n_unique_texts": result["n_unique_texts"],
                "raw": result["raw"],
                "subject_zscore": result["subject_zscore"],
                "rho_reliability": result["rho_reliability"],
                "retrieval_loo_text_proto": result["retrieval_loo_text_proto"],
                "gate_verdict_subject_zscore": result["gate_verdict_subject_zscore"],
            }
        dataset_stats[ds_name] = split_eval

    auroc_1 = float(
        dataset_stats[DATASET_ZUCO1]["heldout"]["subject_zscore"]["auroc_same_vs_diff_sentence"]
    )
    auroc_2 = float(
        dataset_stats[DATASET_ZUCO2]["heldout"]["subject_zscore"]["auroc_same_vs_diff_sentence"]
    )
    mean_auroc = 0.5 * (auroc_1 + auroc_2)
    print("\n=== Decision ===")
    print("Primary gate = mean of held-out subject-z AUROC on ZuCo 1.0 and ZuCo 2.0.")
    print(f"1.0 z-AUROC {auroc_1:.4f} | 2.0 z-AUROC {auroc_2:.4f} | mean {mean_auroc:.4f}")
    print("1.0:", dataset_stats[DATASET_ZUCO1]["heldout"]["gate_verdict_subject_zscore"])
    print("2.0:", dataset_stats[DATASET_ZUCO2]["heldout"]["gate_verdict_subject_zscore"])

    summary = {
        "cache_zuco1": str(args.cache_zuco1.resolve()),
        "cache_zuco2": str(args.cache_zuco2.resolve()),
        "checkpoint": str(best_path.resolve()),
        "primary_split": "heldout_val_test_per_dataset",
        "primary_view": "eegnet_mean_pool_words_per_trial_zscore",
        "primary_gate": "mean_heldout_z_auroc_zuco1_zuco2",
        "mean_heldout_z_auroc": mean_auroc,
        "heldout_z_auroc_zuco1": auroc_1,
        "heldout_z_auroc_zuco2": auroc_2,
        "per_trial_zscore": True,
        "n_sentences": args.n_sentences,
        "n_views": args.n_views,
        "embed_dim": args.embed_dim,
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "datasets": dataset_stats,
        "plots": plot_paths,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
