#!/usr/bin/env python3
"""Unique-text CLIP: frozen combined EEGNet + BERT-L12 and GloVe heads.

Isolation: writes only checkpoints/clip_bert_glove_combined and
reports/clip_bert_glove_combined/. Does not touch stage_4–8, eegnet_probe*,
or either word-locked cache.

L = L_BERT-L12-CLIP + λ L_GloVe-CLIP. Retrieval fuses cosines
s = w s_B + (1-w) s_G with w chosen only on validation.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from clip_loss import unique_text_batch_accuracy, unique_text_clip_loss
from dual_head_clip import (
    BERT_DIM,
    GLOVE_DIM,
    W_GRID,
    DualHeadClipModel,
    GroupedTextBatchSampler,
    TaggedEegDataset,
    build_text_banks,
    collate_tagged_batch,
    fused_retrieval_metrics,
    group_indices_by_text,
    unique_text_targets,
)
from global_text_split import (
    DATASET_ZUCO1,
    DATASET_ZUCO2,
    Recording,
    build_global_split,
    filter_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dual-head BERT-L12 + GloVe CLIP on the combined EEGNet probe.",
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
        "--eegnet-init",
        type=Path,
        default=Path("../checkpoints/eegnet_probe_combined/best.pt"),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("../checkpoints/clip_bert_glove_combined"),
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("../reports/clip_bert_glove_combined"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("../reports/clip_bert_glove_combined.json"),
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--lambda-glove", type=float, default=0.5)
    parser.add_argument("--n-texts", type=int, default=16)
    parser.add_argument("--n-views", type=int, default=2)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--mlp-hidden-dim", type=int, default=256)
    parser.add_argument("--mlp-dropout", type=float, default=0.1)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--preload",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=None)
    return parser.parse_args()


def make_train_loader(
    dataset: TaggedEegDataset,
    records: list[Recording],
    n_texts: int,
    n_views: int,
    seed: int,
) -> DataLoader:
    grouped = group_indices_by_text(records)
    sampler = GroupedTextBatchSampler(
        grouped, n_texts=n_texts, n_views=n_views, seed=seed
    )
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_tagged_batch,
        num_workers=0,
    )


@torch.no_grad()
def encode_heads(
    model: DualHeadClipModel,
    dataset: TaggedEegDataset,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str]]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_tagged_batch,
        num_workers=0,
    )
    bert_parts: list[torch.Tensor] = []
    glove_parts: list[torch.Tensor] = []
    texts: list[str] = []
    datasets: list[str] = []
    for batch in loader:
        h_bert, h_glove = model(
            batch["eeg"].to(device),
            batch["lengths"].to(device),
            batch["subject_ids"],
        )
        bert_parts.append(h_bert.cpu())
        glove_parts.append(h_glove.cpu())
        texts.extend(batch["sentence_texts"])
        datasets.extend(batch["datasets"])
    return torch.cat(bert_parts, dim=0), torch.cat(glove_parts, dim=0), texts, datasets


def gallery_from_texts(
    texts: list[str],
    bert_bank: dict[str, torch.Tensor],
    glove_bank: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    order: list[str] = []
    seen: dict[str, int] = {}
    for text in texts:
        if text not in seen:
            seen[text] = len(order)
            order.append(text)
    query_to_gallery = torch.tensor([seen[t] for t in texts], dtype=torch.long)
    t_bert = torch.stack([bert_bank[t] for t in order], dim=0)
    t_glove = torch.stack([glove_bank[t] for t in order], dim=0)
    return t_bert, t_glove, query_to_gallery, order


def retrieval_table(
    h_bert: torch.Tensor,
    h_glove: torch.Tensor,
    t_bert: torch.Tensor,
    t_glove: torch.Tensor,
    query_to_gallery: torch.Tensor,
    w_values: tuple[float, ...] = W_GRID,
) -> dict[str, dict[str, float]]:
    sim_bert = h_bert @ t_bert.T
    sim_glove = h_glove @ t_glove.T
    table: dict[str, dict[str, float]] = {}
    for w in w_values:
        key = f"{w:g}"
        table[key] = fused_retrieval_metrics(
            sim_bert, sim_glove, query_to_gallery, w=w
        )
    return table


def best_w_from_val(val_table: dict[str, dict[str, float]]) -> float:
    best_w = 0.5
    best_r1 = -1.0
    for key, metrics in val_table.items():
        r1 = float(metrics["top1"])
        w = float(metrics["w"])
        if r1 > best_r1 or (r1 == best_r1 and abs(w - 0.5) < abs(best_w - 0.5)):
            best_r1 = r1
            best_w = w
    return best_w


def subset_indices(datasets: list[str], keep: str | None) -> list[int]:
    if keep is None:
        return list(range(len(datasets)))
    return [i for i, name in enumerate(datasets) if name == keep]


def split_retrieval(
    h_bert: torch.Tensor,
    h_glove: torch.Tensor,
    texts: list[str],
    datasets: list[str],
    bert_bank: dict[str, torch.Tensor],
    glove_bank: dict[str, torch.Tensor],
    dataset_name: str | None,
) -> dict:
    idx = subset_indices(datasets, dataset_name)
    if not idx:
        return {"n": 0, "by_w": {}}
    index = torch.tensor(idx, dtype=torch.long)
    sub_texts = [texts[i] for i in idx]
    t_bert, t_glove, q2g, unique = gallery_from_texts(sub_texts, bert_bank, glove_bank)
    table = retrieval_table(
        h_bert[index], h_glove[index], t_bert, t_glove, q2g
    )
    return {
        "n": len(idx),
        "n_unique_texts": len(unique),
        "by_w": table,
    }


def evaluate_splits(
    model: DualHeadClipModel,
    split_datasets: dict[str, TaggedEegDataset],
    bert_bank: dict[str, torch.Tensor],
    glove_bank: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
    w_star: float | None,
) -> dict:
    out: dict = {}
    for split_name, dataset in split_datasets.items():
        h_bert, h_glove, texts, datasets = encode_heads(
            model, dataset, device, batch_size
        )
        scopes = {
            "pooled": None,
            DATASET_ZUCO1: DATASET_ZUCO1,
            DATASET_ZUCO2: DATASET_ZUCO2,
        }
        split_out: dict = {}
        for scope_name, keep in scopes.items():
            metrics = split_retrieval(
                h_bert, h_glove, texts, datasets, bert_bank, glove_bank, keep
            )
            if w_star is not None and metrics["by_w"]:
                key = f"{w_star:g}"
                metrics["scorecard"] = metrics["by_w"].get(key, metrics["by_w"].get(str(w_star)))
            split_out[scope_name] = metrics
        out[split_name] = split_out
    return out


def train_step(
    model: DualHeadClipModel,
    batch: dict,
    bert_bank: dict[str, torch.Tensor],
    glove_bank: dict[str, torch.Tensor],
    device: torch.device,
    lambda_glove: float,
) -> tuple[torch.Tensor, float, float]:
    h_bert, h_glove = model(
        batch["eeg"].to(device),
        batch["lengths"].to(device),
        batch["subject_ids"],
    )
    texts = batch["sentence_texts"]
    bert_emb, brain_to_text = unique_text_targets(texts, bert_bank, device)
    glove_emb, _ = unique_text_targets(texts, glove_bank, device)
    loss_bert = unique_text_clip_loss(
        h_bert, bert_emb, brain_to_text, model.logit_scale_bert
    )
    loss_glove = unique_text_clip_loss(
        h_glove, glove_emb, brain_to_text, model.logit_scale_glove
    )
    loss = loss_bert + lambda_glove * loss_glove
    top1_bert = unique_text_batch_accuracy(
        h_bert, bert_emb, brain_to_text, model.logit_scale_bert
    )
    top1_glove = unique_text_batch_accuracy(
        h_glove, glove_emb, brain_to_text, model.logit_scale_glove
    )
    return loss, top1_bert, top1_glove


@torch.no_grad()
def val_unique_r1(
    model: DualHeadClipModel,
    dataset: TaggedEegDataset,
    bert_bank: dict[str, torch.Tensor],
    glove_bank: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> tuple[float, float, float]:
    h_bert, h_glove, texts, _datasets = encode_heads(model, dataset, device, batch_size)
    t_bert, t_glove, q2g, _unique = gallery_from_texts(texts, bert_bank, glove_bank)
    table = retrieval_table(h_bert, h_glove, t_bert, t_glove, q2g, w_values=(1.0, 0.0, 0.5))
    r1_bert = float(table["1"]["top1"])
    r1_glove = float(table["0"]["top1"])
    r1_fuse = float(table["0.5"]["top1"])
    return r1_bert, r1_glove, r1_fuse


def main() -> None:
    args = parse_args()
    if args.checkpoint is not None:
        args.skip_train = True
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not args.eegnet_init.exists():
        raise SystemExit(f"EEGNet probe checkpoint not found: {args.eegnet_init}")

    print("Building global unique-text split (union of 1.0 and 2.0)...")
    assigned, split_meta = build_global_split(
        args.cache_zuco1,
        args.cache_zuco2,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    print(json.dumps({k: v for k, v in split_meta.items() if k != "text_to_split"}, indent=2))

    train_recs = filter_records(assigned, splits={"train"})
    val_recs = filter_records(assigned, splits={"val"})
    test_recs = filter_records(assigned, splits={"test"})
    print(
        f"Recordings train={len(train_recs)} val={len(val_recs)} test={len(test_recs)}"
    )

    train_ds = TaggedEegDataset(train_recs, preload=args.preload)
    val_ds = TaggedEegDataset(val_recs, preload=args.preload)
    test_ds = TaggedEegDataset(test_recs, preload=False)
    train_loader = make_train_loader(
        train_ds, train_recs, args.n_texts, args.n_views, args.seed
    )
    print(f"CLIP batches/epoch: {len(train_loader)} (16 texts × 2 views)")

    unique_texts = sorted({r.text for r in assigned})
    bert_bank, glove_bank = build_text_banks(unique_texts, device)
    print(f"Text banks: BERT {BERT_DIM}-d, GloVe {GLOVE_DIM}-d, n={len(unique_texts)}")

    model = DualHeadClipModel(
        embed_dim=args.embed_dim,
        hidden_dim=args.mlp_hidden_dim,
        dropout=args.mlp_dropout,
        per_trial_norm=True,
        subject_zscore=True,
    ).to(device)
    model.load_eegnet_probe(args.eegnet_init)
    model.freeze_eegnet()
    print(f"Loaded frozen EEGNet: {args.eegnet_init}")
    print("Fitting train-only 128-d subject mean/std...")
    model.fit_subject_stats(train_ds, batch_size=args.eval_batch_size, device=device)
    print(f"Subject z-score: {len(model._subject_ids)} subjects")

    n_eegnet = sum(p.numel() for p in model.eegnet.parameters())
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    print(
        f"EEGNet frozen params={n_eegnet:,} | trainable heads+tau={n_train:,} / {n_all:,} | "
        f"λ_GloVe={args.lambda_glove:g}"
    )

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.plot_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.plot_dir / "global_text_split.json"
    split_path.write_text(
        json.dumps({k: v for k, v in split_meta.items() if k != "text_to_split"}, indent=2),
        encoding="utf-8",
    )
    best_path = args.checkpoint or (args.checkpoint_dir / "best.pt")

    if not args.skip_train:
        optimizer = torch.optim.AdamW(
            trainable, lr=args.lr, weight_decay=args.weight_decay
        )
        best_mean = -1.0
        best_epoch = 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses: list[float] = []
            top1_b: list[float] = []
            top1_g: list[float] = []
            for batch in tqdm(train_loader, desc=f"epoch {epoch:03d}", leave=False):
                optimizer.zero_grad(set_to_none=True)
                loss, acc_b, acc_g = train_step(
                    model, batch, bert_bank, glove_bank, device, args.lambda_glove
                )
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
                top1_b.append(acc_b)
                top1_g.append(acc_g)
            r1_b, r1_g, r1_fuse = val_unique_r1(
                model, val_ds, bert_bank, glove_bank, device, args.eval_batch_size
            )
            mean_r1 = 0.5 * (r1_b + r1_g)
            print(
                f"Epoch {epoch:03d} | train L={float(np.mean(losses)):.4f} "
                f"batch top1 B={float(np.mean(top1_b)):.3f} G={float(np.mean(top1_g)):.3f} | "
                f"val unique-text R@1 BERT={r1_b:.4f} GloVe={r1_g:.4f} "
                f"mean={mean_r1:.4f} fuse_w0.5={r1_fuse:.4f} | "
                f"tau_B {float(model.logit_scale_bert.detach().exp()):.3f} "
                f"tau_G {float(model.logit_scale_glove.detach().exp()):.3f}"
            )
            if mean_r1 > best_mean:
                best_mean = mean_r1
                best_epoch = epoch
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "val_r1_bert": r1_b,
                        "val_r1_glove": r1_g,
                        "val_r1_mean": mean_r1,
                        "val_r1_fuse_w0.5": r1_fuse,
                        "lambda_glove": args.lambda_glove,
                        "embed_dim": args.embed_dim,
                        "mlp_hidden_dim": args.mlp_hidden_dim,
                        "mlp_dropout": args.mlp_dropout,
                        "eegnet_init": str(args.eegnet_init.resolve()),
                        "subject_ids": model._subject_ids,
                    },
                    best_path,
                )
                print(f"Saved best checkpoint: {best_path}")
        print(f"Best mean val unique-text R@1 {best_mean:.4f} at epoch {best_epoch}")
    elif not best_path.is_file():
        raise SystemExit(f"--skip-train but missing {best_path}")

    payload = torch.load(best_path, map_location=device, weights_only=False)
    model.load_trained_state(payload["model"], payload.get("subject_ids"))
    model.freeze_eegnet()
    print(
        f"Loaded {best_path} (epoch {payload.get('epoch')}, "
        f"val_r1_mean={payload.get('val_r1_mean')})"
    )

    split_datasets = {"val": val_ds, "test": test_ds, "train": train_ds}
    eval_all_w = evaluate_splits(
        model,
        split_datasets,
        bert_bank,
        glove_bank,
        device,
        args.eval_batch_size,
        w_star=None,
    )
    val_pooled = eval_all_w["val"]["pooled"]["by_w"]
    w_star = best_w_from_val(val_pooled)
    print(f"\nSelected w*={w_star:g} on pooled val unique-text R@1")
    for key, metrics in val_pooled.items():
        mark = " <-- w*" if abs(float(metrics["w"]) - w_star) < 1e-9 else ""
        print(
            f"  val pooled w={key:>4} R@1 {metrics['top1']:.4f} "
            f"(chance {metrics['chance_top1']:.4f}) MRR {metrics['mrr']:.4f}{mark}"
        )

    eval_star = evaluate_splits(
        model,
        {"val": val_ds, "test": test_ds},
        bert_bank,
        glove_bank,
        device,
        args.eval_batch_size,
        w_star=w_star,
    )

    def print_scorecard(split_name: str, scope: str) -> None:
        block = eval_star[split_name][scope]
        if not block.get("scorecard"):
            return
        sc = block["scorecard"]
        print(
            f"{split_name} {scope}: n={block['n']} unique={block['n_unique_texts']} | "
            f"w*={w_star:g} R@1 {sc['top1']:.4f} (chance {sc['chance_top1']:.4f}) "
            f"R@5 {sc['top5']:.4f} MRR {sc['mrr']:.4f}"
        )

    print("\n=== Scorecard at w* (unique-text gallery, every EEG is a query) ===")
    for split_name in ("val", "test"):
        for scope in ("pooled", DATASET_ZUCO1, DATASET_ZUCO2):
            print_scorecard(split_name, scope)

    summary = {
        "eegnet_init": str(args.eegnet_init.resolve()),
        "checkpoint": str(best_path.resolve()),
        "lambda_glove": args.lambda_glove,
        "w_grid": list(W_GRID),
        "w_star": w_star,
        "w_selection": "max pooled-val unique-text R@1",
        "primary_gallery": "unique_text_every_eeg_query",
        "frozen_eegnet": True,
        "per_trial_zscore": True,
        "eegnet_subject_zscore": True,
        "n_texts": args.n_texts,
        "n_views": args.n_views,
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "val_w_table": eval_all_w["val"],
        "test_w_table": eval_all_w["test"],
        "scorecard_w_star": eval_star,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {args.output_json}")
    report_copy = args.plot_dir / "clip_bert_glove_combined.json"
    report_copy.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {report_copy}")


if __name__ == "__main__":
    main()
