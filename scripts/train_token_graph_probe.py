#!/usr/bin/env python3
"""EEG–EEG probe of reading-order token graphs on frozen EEGNet word tokens.

Does **not** run CLIP / SBERT. Nodes = word-locked EEGNet 128-d. Edges =
bidirectional left-to-right word order. Mixer = GAT or Transformer, then pool.
Primary gate: held-out sentence z-AUROC ≥ 0.65 (same as the EEGNet mean-pool probe).

Also reports frozen EEGNet mean-pool z-AUROC on the same split as a baseline.
Beating that baseline is the test of whether the token graph adds sentence identity.
Passing 0.65 without beating mean-pool only restates Stage 4's EEGNet result.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import SampleKey, split_sample_keys
from eegnet import EEGNetWordEncoder, encode_word_locked_batch
from probe_sentence_signal import gate_verdict, pair_scores, subject_zscore
from token_graph import TokenGraphSentenceEncoder
from train_eegnet_probe import (
    TwoViewSentenceSampler,
    WordLockedEegDataset,
    collate_eeg_batch,
    extract_eegnet_state_dict,
    index_cache,
    supervised_contrastive_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Token-graph EEG–EEG probe (frozen EEGNet, no CLIP).",
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--eegnet-init",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "checkpoints"
        / "eegnet_probe"
        / "best.pt",
    )
    parser.add_argument("--mixer", type=str, default="gat", choices=["gat", "transformer"])
    parser.add_argument("--pool", type=str, default="attention", choices=["attention", "mean"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--n-sentences", type=int, default=16)
    parser.add_argument("--n-views", type=int, default=2)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--gat-heads", type=int, default=4)
    parser.add_argument("--gat-layers", type=int, default=2)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--preload",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser.parse_args()


@torch.no_grad()
def encode_mean_pool(
    eegnet: EEGNetWordEncoder,
    dataset: WordLockedEegDataset,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eegnet.eval()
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
    for batch in loader:
        emb = encode_word_locked_batch(
            eegnet, batch["eeg"].to(device), batch["lengths"].to(device)
        )
        vectors.append(emb.cpu().numpy())
        subjects.extend(batch["subject_ids"])
        sentences.extend(batch["sentence_index"].tolist())
    return (
        np.concatenate(vectors, axis=0),
        np.asarray(subjects),
        np.asarray(sentences, dtype=np.int64),
    )


@torch.no_grad()
def encode_token_graph(
    model: TokenGraphSentenceEncoder,
    dataset: WordLockedEegDataset,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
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
    for batch in loader:
        emb = model(batch["eeg"].to(device), batch["lengths"].to(device))
        vectors.append(emb.cpu().numpy())
        subjects.extend(batch["subject_ids"])
        sentences.extend(batch["sentence_index"].tolist())
    return (
        np.concatenate(vectors, axis=0),
        np.asarray(subjects),
        np.asarray(sentences, dtype=np.int64),
    )


def summarize_probe(
    name: str,
    vec: np.ndarray,
    subj: np.ndarray,
    sent: np.ndarray,
    seed: int,
) -> dict:
    raw = pair_scores(vec, subj, sent, max_neg_pairs=200_000, seed=seed)
    z_vec = subject_zscore(vec, subj)
    z_stats = pair_scores(z_vec, subj, sent, max_neg_pairs=200_000, seed=seed)
    verdict = gate_verdict(
        float(z_stats["auroc_same_vs_diff_sentence"]),
        float(z_stats["cross_subject_nn_retrieval_top1"]),
        float(z_stats["cross_subject_nn_chance"]),
    )
    print(f"\n===== {name} (n={len(subj)}) =====")
    print(
        f"raw AUROC {raw['auroc_same_vs_diff_sentence']:.4f} | "
        f"z-AUROC {z_stats['auroc_same_vs_diff_sentence']:.4f} | {verdict}"
    )
    return {
        "n": int(len(subj)),
        "raw": raw,
        "subject_zscore": z_stats,
        "gate_verdict_subject_zscore": verdict,
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device} | mixer={args.mixer} | pool={args.pool}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    records = index_cache(args.cache_dir)
    keys = [SampleKey(subject_id, sent) for _, subject_id, sent in records]
    train_keys, val_keys, test_keys = split_sample_keys(
        keys,
        split="within_subject",
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    train_set, val_set, test_set = set(train_keys), set(val_keys), set(test_keys)
    train_records = [row for row in records if SampleKey(row[1], row[2]) in train_set]
    val_records = [row for row in records if SampleKey(row[1], row[2]) in val_set]
    test_records = [row for row in records if SampleKey(row[1], row[2]) in test_set]
    heldout_records = val_records + test_records
    print(
        f"Cache {args.cache_dir} | train={len(train_records)} "
        f"val={len(val_records)} test={len(test_records)}"
    )

    train_ds = WordLockedEegDataset(train_records, preload=args.preload)
    heldout_ds = WordLockedEegDataset(heldout_records, preload=args.preload)

    eegnet = EEGNetWordEncoder(
        embed_dim=args.embed_dim, dropout=0.25, normalize=True
    ).to(device)
    payload = torch.load(args.eegnet_init, map_location="cpu", weights_only=False)
    eegnet.load_state_dict(extract_eegnet_state_dict(payload), strict=True)
    print(f"Loaded frozen EEGNet from {args.eegnet_init}")

    print("\n----- Frozen EEGNet mean-pool baseline (no token graph) -----")
    base_vec, base_subj, base_sent = encode_mean_pool(eegnet, heldout_ds, device)
    baseline = summarize_probe(
        "held-out mean-pool baseline", base_vec, base_subj, base_sent, args.seed
    )
    baseline_auroc = float(baseline["subject_zscore"]["auroc_same_vs_diff_sentence"])

    model = TokenGraphSentenceEncoder(
        eegnet,
        mixer=args.mixer,
        embed_dim=args.embed_dim,
        gat_heads=args.gat_heads,
        gat_layers=args.gat_layers,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        dropout=args.dropout,
        pool=args.pool,
    ).to(device)
    model.freeze_eegnet()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Token graph mixer={args.mixer} | trainable params={n_train:,} "
        f"(EEGNet frozen) | edges=reading-order chain"
    )

    sent_to_idx: dict[int, list[int]] = defaultdict(list)
    for i, rec in enumerate(train_records):
        sent_to_idx[rec[2]].append(i)
    sampler = TwoViewSentenceSampler(
        sent_to_idx,
        n_sentences=args.n_sentences,
        n_views=args.n_views,
        seed=args.seed,
    )
    loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=collate_eeg_batch,
        num_workers=0,
    )
    logit_scale = torch.nn.Parameter(
        torch.tensor(np.log(1.0 / 0.07), dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        list(p for p in model.parameters() if p.requires_grad) + [logit_scale],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.checkpoint_dir / "best.pt"
    best_val_auroc = -1.0
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            emb = model(batch["eeg"].to(device), batch["lengths"].to(device))
            loss = supervised_contrastive_loss(
                emb, batch["sentence_index"].to(device), logit_scale
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        val_vec, val_subj, val_sent = encode_token_graph(model, heldout_ds, device)
        z_val = subject_zscore(val_vec, val_subj)
        val_stats = pair_scores(
            z_val, val_subj, val_sent, max_neg_pairs=200_000, seed=args.seed
        )
        val_auroc = float(val_stats["auroc_same_vs_diff_sentence"])
        print(
            f"Epoch {epoch:03d} | train supcon {float(np.mean(losses)):.4f} | "
            f"held-out z-AUROC {val_auroc:.4f} | "
            f"vs mean-pool {baseline_auroc:.4f} | tau {float(logit_scale.exp()):.3f}"
        )
        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_epoch = epoch
            torch.save(
                {
                    "mixer": args.mixer,
                    "pool": args.pool,
                    "model": model.state_dict(),
                    "logit_scale": logit_scale.detach().cpu(),
                    "epoch": epoch,
                    "val_auroc": val_auroc,
                    "baseline_mean_pool_auroc": baseline_auroc,
                    "eegnet_init": str(args.eegnet_init.resolve()),
                },
                best_path,
            )
            print(f"Saved best checkpoint: {best_path}")
    print(f"Best held-out z-AUROC {best_val_auroc:.4f} at epoch {best_epoch}")

    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    split_stats = {
        "mean_pool_baseline_heldout": baseline,
        "train": summarize_probe(
            "train token-graph",
            *encode_token_graph(model, train_ds, device),
            args.seed,
        ),
        "heldout_val_test": summarize_probe(
            "held-out token-graph",
            *encode_token_graph(model, heldout_ds, device),
            args.seed,
        ),
    }
    primary = split_stats["heldout_val_test"]
    primary_auroc = float(primary["subject_zscore"]["auroc_same_vs_diff_sentence"])
    beat_baseline = primary_auroc > baseline_auroc + 0.01
    print("\n=== Decision ===")
    print(
        "Primary gate = subject-z-scored AUROC on held-out sentences "
        "(same split as EEGNet mean-pool probe). "
        "PASS ≥ 0.65. Token graph is only interesting if it also beats "
        f"frozen mean-pool ({baseline_auroc:.3f})."
    )
    print("Primary:", primary["gate_verdict_subject_zscore"])
    print(
        f"vs mean-pool baseline {baseline_auroc:.4f}: "
        + ("BEATS baseline" if beat_baseline else "does not beat baseline")
    )

    summary = {
        "mixer": args.mixer,
        "pool": args.pool,
        "edges": "bidirectional reading-order chain on sentence word_index order",
        "eegnet_frozen": True,
        "eegnet_init": str(args.eegnet_init.resolve()),
        "checkpoint": str(best_path.resolve()),
        "best_epoch": best_epoch,
        "baseline_mean_pool_heldout_z_auroc": baseline_auroc,
        "token_graph_heldout_z_auroc": primary_auroc,
        "beats_mean_pool_baseline": beat_baseline,
        "gate_verdict_subject_zscore": primary["gate_verdict_subject_zscore"],
        "splits": split_stats,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
