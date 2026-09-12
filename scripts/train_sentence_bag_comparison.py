#!/usr/bin/env python3
"""Train sentence-level bag and Transformer encoders on frozen EEGNet tokens."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from clip_loss import conditional_tt_infonce
from dual_head_clip import GroupedTextBatchSampler
from eeg_input_controls import (
    chance_normalized_score,
    clustered_binary_inference,
    clustered_paired_delta_inference,
)
from evaluate_clip_word_temporal_controls import encode_pooled_records
from evaluate_word_temporal_mrrsa import assert_disjoint_text_splits, load_model
from global_text_split import build_global_split, filter_records
from train_clip_word_temporal import build_sentence_bert_bank
from word_temporal_encoder import FirstPassEegDataset


ARCHITECTURES = ("bag", "transformer")
DEFAULT_CHECKPOINT_DIR = Path("../checkpoints/sentence_bag_comparison")
DEFAULT_REPORT_DIR = Path("../reports/sentence_bag_comparison")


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
        "--eeg-token-checkpoint",
        type=Path,
        default=Path("../checkpoints/clip_word_temporal_cond_tT/best.pt"),
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--n-texts", type=int, default=16)
    parser.add_argument("--n-views", type=int, default=2)
    parser.add_argument("--eeg-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


class PooledSentenceDataset(Dataset):
    def __init__(self, records: list[dict]):
        self.records = [record for record in records if int(record["n_pooled"]) > 0]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return self.records[index]


def collate_pooled(records: list[dict]) -> dict:
    n_max = max(int(record["n_pooled"]) for record in records)
    dim = int(records[0]["pooled"].size(-1))
    pooled = torch.zeros(len(records), n_max, dim)
    positions = torch.zeros(len(records), n_max, dtype=torch.long)
    mask = torch.zeros(len(records), n_max, dtype=torch.bool)
    for row, record in enumerate(records):
        n = int(record["n_pooled"])
        pooled[row, :n] = record["pooled"]
        positions[row, :n] = record["positions"]
        mask[row, :n] = True
    return {
        "pooled": pooled,
        "positions": positions,
        "mask": mask,
        "texts": [record["text"] for record in records],
        "datasets": [record["dataset"] for record in records],
        "T": torch.tensor(
            [int(record["n_sentence_words"]) for record in records],
            dtype=torch.long,
        ),
    }


class SentenceEegEncoder(nn.Module):
    """Bag: MLP(mean(z)); Transformer: MLP(mean(Transformer(z + pos)))."""

    def __init__(
        self,
        architecture: str,
        *,
        embed_dim: int = 128,
        d_model: int = 256,
        bert_dim: int = 768,
        dropout: float = 0.1,
        max_seq_len: int = 256,
    ):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(architecture)
        self.architecture = architecture
        self.max_seq_len = int(max_seq_len)
        if architecture == "bag":
            head_input = embed_dim
            self.in_proj = None
            self.pos_embedding = None
            self.temporal = None
        else:
            head_input = d_model
            self.in_proj = nn.Linear(embed_dim, d_model)
            self.pos_embedding = nn.Embedding(max_seq_len, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=4,
                dim_feedforward=1024,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.temporal = nn.TransformerEncoder(
                layer, num_layers=1, enable_nested_tensor=False
            )
        self.head = nn.Sequential(
            nn.Linear(head_input, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, bert_dim),
        )
        self.logit_scale = nn.Parameter(
            torch.tensor(float(np.log(1.0 / 0.07)), dtype=torch.float32)
        )

    def forward(
        self,
        pooled: torch.Tensor,
        positions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.architecture == "bag":
            hidden = pooled
        else:
            assert self.in_proj is not None
            assert self.pos_embedding is not None
            assert self.temporal is not None
            pos = positions.clamp(min=0, max=self.max_seq_len - 1)
            hidden = self.in_proj(pooled) + self.pos_embedding(pos)
            hidden = self.temporal(hidden, src_key_padding_mask=~mask)
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        sentence = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return F.normalize(self.head(sentence), p=2, dim=-1)


def group_record_indices(records: list[dict]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if int(record["n_pooled"]) > 0:
            grouped[record["text"]].append(index)
    return grouped


def build_length_galleries(
    texts: list[str],
    text_lengths: dict[str, int],
    sentence_bank: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[int, dict]:
    by_length: dict[int, list[str]] = defaultdict(list)
    for text in sorted(set(texts)):
        by_length[int(text_lengths[text])].append(text)
    galleries = {}
    for total, keys in by_length.items():
        if len(keys) < 2:
            continue
        galleries[total] = {
            "keys": keys,
            "key_to_row": {key: row for row, key in enumerate(keys)},
            "bert": torch.stack([sentence_bank[key] for key in keys])
            .float()
            .to(device),
        }
    return galleries


def conditional_sentence_loss(
    model: SentenceEegEncoder,
    embeddings: torch.Tensor,
    texts: list[str],
    lengths: torch.Tensor,
    galleries: dict[int, dict],
) -> tuple[torch.Tensor, float]:
    groups: dict[int, list[int]] = defaultdict(list)
    for row, total in enumerate(lengths.tolist()):
        if int(total) in galleries:
            groups[int(total)].append(row)
    weighted = embeddings.new_zeros(())
    correct = 0.0
    n_examples = 0
    for total, rows in groups.items():
        gallery = galleries[total]
        keep = [
            row for row in rows if texts[row] in gallery["key_to_row"]
        ]
        if not keep:
            continue
        eeg = embeddings[keep]
        labels = torch.tensor(
            [gallery["key_to_row"][texts[row]] for row in keep],
            device=embeddings.device,
            dtype=torch.long,
        )
        loss = conditional_tt_infonce(
            eeg, gallery["bert"], labels, model.logit_scale
        )
        weighted = weighted + loss * len(keep)
        scores = eeg @ gallery["bert"].T
        correct += float((scores.argmax(dim=1) == labels).sum().item())
        n_examples += len(keep)
    if n_examples == 0:
        return embeddings.sum() * 0.0, 0.0
    return weighted / n_examples, correct / n_examples


@torch.no_grad()
def encode_records(
    model: SentenceEegEncoder,
    records: list[dict],
    device: torch.device,
    batch_size: int,
) -> list[dict]:
    model.eval()
    loader = DataLoader(
        PooledSentenceDataset(records),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_pooled,
    )
    output = []
    for batch in loader:
        embedding = model(
            batch["pooled"].to(device),
            batch["positions"].to(device),
            batch["mask"].to(device),
        ).cpu()
        for row in range(embedding.size(0)):
            output.append(
                {
                    "embedding": embedding[row],
                    "text": batch["texts"][row],
                    "dataset": batch["datasets"][row],
                    "T": int(batch["T"][row].item()),
                }
            )
    return output


def retrieval_table(
    encoded: list[dict],
    sentence_bank: dict[str, torch.Tensor],
    *,
    conditional_T: bool,
    macro_by_text: bool,
) -> dict:
    gallery_keys = sorted({row["text"] for row in encoded})
    gallery = {
        key: sentence_bank[key].float() for key in gallery_keys
    }
    if macro_by_text:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in encoded:
            grouped[row["text"]].append(row)
        queries = []
        for text, rows in sorted(grouped.items()):
            queries.append(
                {
                    "embedding": F.normalize(
                        torch.stack([row["embedding"] for row in rows])
                        .mean(dim=0),
                        p=2,
                        dim=-1,
                    ),
                    "text": text,
                    "T": rows[0]["T"],
                    "cluster": text,
                }
            )
    else:
        queries = [
            {
                **row,
                "cluster": row["text"],
            }
            for row in encoded
        ]
    text_lengths = {}
    for row in encoded:
        text_lengths[row["text"]] = row["T"]
    hits, chance, ranks, clusters, query_keys = [], [], [], [], []
    for row in queries:
        candidates = [
            key
            for key in gallery_keys
            if not conditional_T or text_lengths[key] == row["T"]
        ]
        if row["text"] not in candidates or len(candidates) < 2:
            continue
        matrix = torch.stack([gallery[key] for key in candidates])
        label = candidates.index(row["text"])
        scores = row["embedding"].float() @ matrix.T
        order = torch.argsort(scores, descending=True)
        rank = int((order == label).nonzero(as_tuple=False)[0].item()) + 1
        hits.append(float(rank == 1))
        chance.append(1.0 / len(candidates))
        ranks.append(rank)
        clusters.append(row["cluster"])
        query_keys.append(row["text"])
    return {
        "hits": np.asarray(hits, dtype=np.float64),
        "chance": np.asarray(chance, dtype=np.float64),
        "ranks": np.asarray(ranks, dtype=np.float64),
        "clusters": np.asarray(clusters, dtype=object),
        "query_keys": query_keys,
    }


def summarize_table(table: dict, *, n_boot: int, seed: int) -> dict:
    hits, chance, ranks = table["hits"], table["chance"], table["ranks"]
    inference = clustered_binary_inference(
        hits,
        chance,
        table["clusters"],
        n_boot=n_boot,
        n_perm=n_boot,
        seed=seed,
    )
    inference["cluster"] = "unique_sentence_text"
    r1 = float(hits.mean()) if hits.size else float("nan")
    ch = float(chance.mean()) if chance.size else float("nan")
    return {
        "n_queries": int(hits.size),
        "n_unique_texts": int(np.unique(table["clusters"]).size),
        "r1": r1,
        "chance_r1": ch,
        "s_norm": chance_normalized_score(r1, ch),
        "mrr": float(np.mean(1.0 / ranks)) if ranks.size else float("nan"),
        "clustered": inference,
    }


def evaluate_model(
    model: SentenceEegEncoder,
    records: list[dict],
    sentence_bank: dict[str, torch.Tensor],
    device: torch.device,
    args: argparse.Namespace,
    *,
    seed: int,
) -> tuple[dict, dict[str, dict]]:
    encoded = encode_records(model, records, device, args.eval_batch_size)
    metrics, tables = {}, {}
    for conditional, scope in ((False, "global"), (True, "same_T")):
        for macro, weighting in (
            (False, "recording_weighted"),
            (True, "unique_text_macro"),
        ):
            name = f"{scope}_{weighting}"
            table = retrieval_table(
                encoded,
                sentence_bank,
                conditional_T=conditional,
                macro_by_text=macro,
            )
            tables[name] = table
            metrics[name] = summarize_table(
                table, n_boot=args.bootstrap_n, seed=seed + len(metrics)
            )
    return metrics, tables


@torch.no_grad()
def validation_snapshot(
    model: SentenceEegEncoder,
    records: list[dict],
    sentence_bank: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    encoded = encode_records(model, records, device, batch_size)
    output = {}
    for conditional, scope in ((True, "same_T"), (False, "global")):
        for macro, weighting in (
            (True, "macro"),
            (False, "recording"),
        ):
            table = retrieval_table(
                encoded,
                sentence_bank,
                conditional_T=conditional,
                macro_by_text=macro,
            )
            output[f"{scope}_{weighting}_r1"] = (
                float(table["hits"].mean())
                if table["hits"].size
                else float("nan")
            )
    return output


def fit_architecture(
    architecture: str,
    train_records: list[dict],
    val_records: list[dict],
    sentence_bank: dict[str, torch.Tensor],
    text_lengths: dict[str, int],
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[SentenceEegEncoder, dict]:
    torch.manual_seed(args.seed)
    model = SentenceEegEncoder(
        architecture,
        d_model=args.d_model,
        dropout=args.dropout,
    ).to(device)
    train_dataset = PooledSentenceDataset(train_records)
    grouped = group_record_indices(train_dataset.records)
    sampler = GroupedTextBatchSampler(
        grouped,
        n_texts=args.n_texts,
        n_views=args.n_views,
        seed=args.seed,
    )
    loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        collate_fn=collate_pooled,
    )
    train_galleries = build_length_galleries(
        [record["text"] for record in train_dataset.records],
        text_lengths,
        sentence_bank,
        device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    best_r1, best_epoch, stale = -math.inf, 0, 0
    history = []
    checkpoint = args.checkpoint_dir / f"{architecture}_best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, batch_top1 = [], []
        for batch in tqdm(
            loader, desc=f"{architecture} epoch {epoch:03d}", leave=False
        ):
            optimizer.zero_grad(set_to_none=True)
            embeddings = model(
                batch["pooled"].to(device),
                batch["positions"].to(device),
                batch["mask"].to(device),
            )
            loss, top1 = conditional_sentence_loss(
                model,
                embeddings,
                batch["texts"],
                batch["T"],
                train_galleries,
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            batch_top1.append(float(top1))
        val_metrics = validation_snapshot(
            model,
            val_records,
            sentence_bank,
            device,
            args.eval_batch_size,
        )
        primary = val_metrics["same_T_macro_r1"]
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_top1": float(np.mean(batch_top1)),
            "val_same_T_macro_r1": primary,
            "val_same_T_recording_r1": val_metrics["same_T_recording_r1"],
            "val_global_macro_r1": val_metrics["global_macro_r1"],
        }
        history.append(row)
        print(
            f"{architecture} epoch {epoch:03d}: "
            f"L={row['train_loss']:.4f} train={row['train_top1']:.3f} "
            f"val same-T macro={primary:.4f} "
            f"recording={row['val_same_T_recording_r1']:.4f} "
            f"global macro={row['val_global_macro_r1']:.4f}"
        )
        if primary > best_r1:
            best_r1, best_epoch, stale = primary, epoch, 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "architecture": architecture,
                    "epoch": epoch,
                    "val_same_T_macro_r1": primary,
                    "d_model": args.d_model,
                    "dropout": args.dropout,
                    "loss": "sentence_conditional_T_infonce",
                    "frozen_eeg_tokens_from": str(
                        args.eeg_token_checkpoint.resolve()
                    ),
                },
                checkpoint,
            )
        else:
            stale += 1
            if stale >= args.patience:
                break
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, {
        "best_epoch": best_epoch,
        "best_val_same_T_macro_r1": best_r1,
        "history": history,
        "checkpoint": str(checkpoint.resolve()),
    }


def paired_architecture_comparison(
    transformer_tables: dict[str, dict],
    bag_tables: dict[str, dict],
    *,
    n_boot: int,
    seed: int,
) -> dict:
    output = {}
    for name, transformer in transformer_tables.items():
        bag = bag_tables[name]
        if (
            transformer["query_keys"] != bag["query_keys"]
            or not np.array_equal(transformer["clusters"], bag["clusters"])
        ):
            raise RuntimeError(f"Misaligned architecture tables for {name}")
        output[name] = clustered_paired_delta_inference(
            transformer["hits"],
            bag["hits"],
            transformer["chance"],
            transformer["clusters"],
            n_boot=n_boot,
            n_perm=n_boot,
            seed=seed,
        )
        output[name]["cluster"] = "unique_sentence_text"
    return output


def main() -> None:
    args = parse_args()
    if not args.eeg_token_checkpoint.is_file():
        raise SystemExit(
            f"Missing EEG-token checkpoint: {args.eeg_token_checkpoint}"
        )
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    assigned, split_meta = build_global_split(
        args.cache_zuco1,
        args.cache_zuco2,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    split_infos = {
        "train": filter_records(assigned, splits={"train"}),
        "val": filter_records(assigned, splits={"val"}),
        "test": filter_records(assigned, splits={"test"}),
    }
    assert_disjoint_text_splits(
        split_infos["train"], split_infos["val"], split_infos["test"]
    )
    text_lengths = {}
    for record in assigned:
        if record.text in text_lengths:
            continue
        with np.load(record.path, allow_pickle=False) as payload:
            text_lengths[record.text] = len(payload["all_word_texts"])
    sentence_bank = build_sentence_bert_bank(
        [record.text for record in assigned], device
    )
    frozen_model, _ = load_model(args.eeg_token_checkpoint, device)
    pooled_splits = {}
    for split, infos in split_infos.items():
        print(f"Encoding frozen EEG tokens: {split}")
        pooled_splits[split] = encode_pooled_records(
            frozen_model,
            FirstPassEegDataset(infos, preload=False),
            device,
            args.eeg_batch_size,
        )
    del frozen_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    models, training = {}, {}
    for architecture in ARCHITECTURES:
        models[architecture], training[architecture] = fit_architecture(
            architecture,
            pooled_splits["train"],
            pooled_splits["val"],
            sentence_bank,
            text_lengths,
            device,
            args,
        )
    evaluations, all_tables = {}, {}
    for split in ("val", "test"):
        evaluations[split], all_tables[split] = {}, {}
        for model_i, architecture in enumerate(ARCHITECTURES):
            metrics, tables = evaluate_model(
                models[architecture],
                pooled_splits[split],
                sentence_bank,
                device,
                args,
                seed=args.seed + 10_000 + model_i * 100,
            )
            evaluations[split][architecture] = metrics
            all_tables[split][architecture] = tables
        evaluations[split]["transformer_minus_bag"] = (
            paired_architecture_comparison(
                all_tables[split]["transformer"],
                all_tables[split]["bag"],
                n_boot=args.bootstrap_n,
                seed=args.seed + 20_000,
            )
        )
        for scope in ("same_T", "global"):
            bag = evaluations[split]["bag"][
                f"{scope}_unique_text_macro"
            ]
            transformer = evaluations[split]["transformer"][
                f"{scope}_unique_text_macro"
            ]
            print(
                f"{split} {scope} macro: bag R@1={bag['r1']:.4f} "
                f"S={bag['s_norm']:.4f}; transformer "
                f"R@1={transformer['r1']:.4f} "
                f"S={transformer['s_norm']:.4f}"
            )
    report = {
        "analysis": "sentence-level bag versus Transformer",
        "loss": "conditional sentence-length InfoNCE",
        "bag_definition": "normalize(MLP(mean_j frozen_subject_zscored_EEGNet(z_sj)))",
        "transformer_definition": (
            "normalize(MLP(masked_mean_j Transformer(in_proj(z_sj)+position_j)))"
        ),
        "selection_metric": "validation same-T unique-text-macro R@1",
        "cluster": "unique sentence text for all recording-weighted and macro inference",
        "chance_normalized": "S=(R@1-chance)/(1-chance)",
        "eeg_token_checkpoint": str(args.eeg_token_checkpoint.resolve()),
        "split": {
            key: value
            for key, value in split_meta.items()
            if key != "text_to_split"
        },
        "training": training,
        "evaluation": evaluations,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    output = args.report_dir / "results.json"
    output.write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
