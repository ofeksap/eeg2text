#!/usr/bin/env python3
"""Diagnose structural information in the zero-EEG cond_tT model.

Reports:
1. Within-(t,T) diameter of the 256-d representation before ``bert_head``.
2. Same-(t,T) retrieval using train-only BERT structural prototypes.
3. Recording-weighted and unique-text-macro R@1 for the zero-EEG model and
   structural prototype, including chance-normalized scores and clustered
   bootstrap/permutation inference.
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
from torch.utils.data import DataLoader
from tqdm import tqdm

from bert_word_encoder import encode_bert_word_bank, words_key
from eeg_input_controls import clustered_binary_inference, rank_metrics
from global_text_split import (
    DATASET_ZUCO1,
    DATASET_ZUCO2,
    build_global_split,
    filter_records,
)
from train_clip_word_temporal import (
    bert_word_targets,
    collect_unique_word_lists,
)
from word_temporal_encoder import (
    FirstPassEegDataset,
    WordTemporalEncoder,
    collate_first_pass_batch,
)


DEFAULT_CHECKPOINT = Path("../checkpoints/clip_word_temporal_cond_tT_posonly/best.pt")
DEFAULT_OUTPUT = Path(
    "../reports/clip_word_temporal_cond_tT_posonly/structure_baselines.json"
)
PROTECTED_NAMES = {
    "clip_word_temporal.json",
    "clip_word_temporal_cond_tT.json",
    "clip_word_temporal_cond_tT_posonly.json",
}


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
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--diameter-chunk-size", type=int, default=256)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def build_train_structural_prototypes(
    train_word_lists: list[list[str]],
    word_bank: dict[str, torch.Tensor],
) -> dict[tuple[int, int], torch.Tensor]:
    """Mean normalized BERT word vector for every train-only (t,T) slot."""
    rows: dict[tuple[int, int], list[torch.Tensor]] = defaultdict(list)
    for words in train_word_lists:
        bert = word_bank.get(words_key(words))
        if bert is None:
            continue
        total = len(words)
        for t in range(min(total, int(bert.size(0)))):
            if float(bert[t].norm().item()) > 0.0:
                rows[(t, total)].append(bert[t].float().cpu())
    return {
        slot: F.normalize(torch.stack(vectors).mean(dim=0), p=2, dim=-1)
        for slot, vectors in rows.items()
        if vectors
    }


@torch.no_grad()
def encode_rows(
    model: WordTemporalEncoder,
    dataset: FirstPassEegDataset,
    word_bank: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> list[dict]:
    """Encode output tokens and pre-output-MLP hidden states per recording."""
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_first_pass_batch,
        num_workers=0,
    )
    rows: list[dict] = []
    recording_index = 0
    for batch in tqdm(loader, desc="zero-EEG structure encode", leave=False):
        eeg = batch["eeg"].to(device)
        lengths = batch["epoch_lengths"].to(device)
        word_indices = batch["word_indices"].to(device)
        pooled, positions, word_mask = model.encode_pooled_words(
            eeg, lengths, word_indices, batch["subject_ids"]
        )
        hidden = model.decode_hidden_from_pooled(pooled, positions, word_mask)
        output = F.normalize(model.bert_head(hidden), p=2, dim=-1)
        output = output * word_mask.unsqueeze(-1).to(output)
        bert, valid = bert_word_targets(
            batch["all_word_texts"], positions, word_mask, word_bank, device
        )
        for i in range(output.size(0)):
            total = len(batch["all_word_texts"][i])
            keep = valid[i]
            for col in torch.nonzero(keep, as_tuple=False).flatten().tolist():
                t = int(positions[i, col].item())
                rows.append(
                    {
                        "recording_index": recording_index,
                        "text": batch["sentence_texts"][i],
                        "dataset": batch["datasets"][i],
                        "subject": batch["subject_ids"][i],
                        "t": t,
                        "T": total,
                        "eeg": output[i, col].detach().cpu(),
                        "hidden": hidden[i, col].detach().cpu(),
                        "bert": bert[i, col].detach().cpu(),
                        "position_pattern": tuple(
                            int(x)
                            for x in positions[i][word_mask[i]].detach().cpu().tolist()
                        ),
                    }
                )
            recording_index += 1
    return rows


def _max_pairwise_l2(matrix: torch.Tensor, chunk_size: int) -> float:
    n = int(matrix.size(0))
    if n < 2:
        return 0.0
    maximum = 0.0
    matrix = matrix.float()
    for start in range(0, n, chunk_size):
        distances = torch.cdist(matrix[start : start + chunk_size], matrix)
        maximum = max(maximum, float(distances.max().item()))
    return maximum


def hidden_diameter(
    rows: list[dict],
    chunk_size: int,
) -> dict:
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["t"], row["T"])].append(row)
    slots: dict[str, dict] = {}
    diameters: list[float] = []
    for (t, total), group in sorted(grouped.items()):
        matrix = torch.stack([row["hidden"] for row in group])
        diameter = _max_pairwise_l2(matrix, chunk_size)
        diameters.append(diameter)
        slots[f"{t},{total}"] = {
            "t": t,
            "T": total,
            "n_examples": len(group),
            "n_unique_texts": len({row["text"] for row in group}),
            "n_unique_position_patterns": len(
                {row["position_pattern"] for row in group}
            ),
            "max_pairwise_l2": diameter,
        }
    diameter_np = np.asarray(diameters, dtype=np.float64)
    return {
        "representation": "Transformer hidden state immediately before bert_head",
        "dimension": 256,
        "n_slots": len(slots),
        "n_nonzero_slots_at_1e-6": int((diameter_np > 1e-6).sum()),
        "max_over_slots": float(diameter_np.max()) if diameter_np.size else 0.0,
        "median_over_slots": (
            float(np.median(diameter_np)) if diameter_np.size else 0.0
        ),
        "p95_over_slots": (
            float(np.quantile(diameter_np, 0.95)) if diameter_np.size else 0.0
        ),
        "slots": slots,
    }


def _prepare_gallery(rows: list[dict]) -> dict[tuple[int, int], tuple[list, torch.Tensor]]:
    by_slot: dict[tuple[int, int], dict[tuple[str, int], torch.Tensor]] = defaultdict(dict)
    for row in rows:
        key = (row["text"], row["t"])
        by_slot[(row["t"], row["T"])].setdefault(key, row["bert"])
    return {
        slot: (list(key_to_bert), torch.stack(list(key_to_bert.values())).float())
        for slot, key_to_bert in by_slot.items()
    }


def _macro_rows(rows: list[dict], embedding_field: str) -> list[dict]:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["text"], row["t"])].append(row)
    out = []
    for _key, group in grouped.items():
        first = group[0]
        embedding = F.normalize(
            torch.stack([row[embedding_field] for row in group]).mean(dim=0),
            p=2,
            dim=-1,
        )
        out.append(
            {
                **first,
                embedding_field: embedding,
                "recording_index": first["text"],
                "n_recordings_averaged": len(group),
            }
        )
    return out


def same_tt_metrics(
    rows: list[dict],
    *,
    embedding_field: str,
    bootstrap_n: int,
    seed: int,
) -> dict:
    gallery = _prepare_gallery(rows)
    ranks: list[int] = []
    ks: list[int] = []
    clusters: list[object] = []
    for row in rows:
        slot = (row["t"], row["T"])
        if slot not in gallery:
            continue
        keys, bert = gallery[slot]
        key = (row["text"], row["t"])
        if key not in keys or len(keys) < 2:
            continue
        label = keys.index(key)
        scores = row[embedding_field].float() @ bert.T
        order = torch.argsort(scores, descending=True)
        rank = int((order == label).nonzero(as_tuple=False)[0].item()) + 1
        ranks.append(rank)
        ks.append(len(keys))
        clusters.append(row["recording_index"])
    rank_np = np.asarray(ranks, dtype=np.float64)
    k_np = np.asarray(ks, dtype=np.float64)
    metrics = rank_metrics(rank_np, k_gallery=k_np)
    inference = clustered_binary_inference(
        (rank_np == 1).astype(np.float64),
        1.0 / k_np,
        np.asarray(clusters, dtype=object),
        n_boot=bootstrap_n,
        n_perm=bootstrap_n,
        seed=seed,
    )
    metrics["s_norm"] = inference["s_norm"]
    metrics["clustered"] = inference
    return metrics


def evaluate_scope(
    rows: list[dict],
    prototypes: dict[tuple[int, int], torch.Tensor],
    *,
    bootstrap_n: int,
    seed: int,
) -> dict:
    model_recording = same_tt_metrics(
        rows, embedding_field="eeg", bootstrap_n=bootstrap_n, seed=seed
    )
    model_macro_rows = _macro_rows(rows, "eeg")
    model_macro = same_tt_metrics(
        model_macro_rows,
        embedding_field="eeg",
        bootstrap_n=bootstrap_n,
        seed=seed,
    )
    prototype_rows = [
        {**row, "prototype": prototypes[(row["t"], row["T"])]}
        for row in rows
        if (row["t"], row["T"]) in prototypes
    ]
    prototype_recording = same_tt_metrics(
        prototype_rows,
        embedding_field="prototype",
        bootstrap_n=bootstrap_n,
        seed=seed,
    )
    prototype_macro = same_tt_metrics(
        _macro_rows(prototype_rows, "prototype"),
        embedding_field="prototype",
        bootstrap_n=bootstrap_n,
        seed=seed,
    )
    return {
        "zero_eeg_model": {
            "recording_weighted": model_recording,
            "unique_text_macro": model_macro,
        },
        "train_bert_structural_prototype": {
            "recording_weighted": prototype_recording,
            "unique_text_macro": prototype_macro,
        },
    }


def _brief(label: str, block: dict) -> None:
    for model_name, weighting in block.items():
        for weighting_name, metrics in weighting.items():
            ci = metrics["clustered"]["r1_ci"]
            print(
                f"{label} {model_name} {weighting_name}: "
                f"R@1={metrics['top1']:.4f} chance={metrics['chance_top1']:.4f} "
                f"S={metrics['s_norm']:.4f} "
                f"95% CI=[{ci[0]:.4f}, {ci[2]:.4f}] "
                f"n={int(metrics['n_queries'])}"
            )


def main() -> None:
    args = parse_args()
    if args.output_json.name in PROTECTED_NAMES:
        raise SystemExit(f"Refusing to overwrite {args.output_json.name}")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Missing checkpoint: {args.checkpoint}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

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
    word_bank = encode_bert_word_bank(collect_unique_word_lists(assigned), device)
    prototypes = build_train_structural_prototypes(
        collect_unique_word_lists(train_recs), word_bank
    )

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not payload.get("zero_eeg_tokens", False):
        raise SystemExit("This diagnostic requires a zero-EEG checkpoint.")
    if payload.get("learned_blank", True):
        raise SystemExit("This diagnostic requires literal zeros, not a learned blank.")
    model = WordTemporalEncoder(
        embed_dim=int(payload.get("embed_dim", 128)),
        d_model=int(payload.get("d_model", 256)),
        dropout=float(payload.get("mlp_dropout", 0.1)),
        per_trial_norm=True,
        subject_zscore=False,
        use_pos=bool(payload.get("use_pos", True)),
        use_transformer=bool(payload.get("use_transformer", True)),
        zero_eeg_tokens=True,
        learned_blank=False,
    ).to(device)
    model.load_trained_state(payload["model"], payload.get("subject_ids"))
    model.freeze_eegnet()
    model.eval()

    output = {}
    scopes = {
        "pooled": None,
        DATASET_ZUCO1: DATASET_ZUCO1,
        DATASET_ZUCO2: DATASET_ZUCO2,
    }
    for split_name, recs in (("val", val_recs), ("test", test_recs)):
        rows = encode_rows(
            model,
            FirstPassEegDataset(recs, preload=False),
            word_bank,
            device,
            args.eval_batch_size,
        )
        split_out = {
            "pre_output_mlp_within_tt": hidden_diameter(
                rows, args.diameter_chunk_size
            ),
            "retrieval": {},
        }
        diameter = split_out["pre_output_mlp_within_tt"]
        print(
            f"{split_name} pre-MLP: max diameter={diameter['max_over_slots']:.8f}, "
            f"nonzero slots={diameter['n_nonzero_slots_at_1e-6']}/{diameter['n_slots']}"
        )
        for scope_name, dataset_name in scopes.items():
            scoped = (
                rows
                if dataset_name is None
                else [row for row in rows if row["dataset"] == dataset_name]
            )
            block = evaluate_scope(
                scoped,
                prototypes,
                bootstrap_n=args.bootstrap_n,
                seed=args.bootstrap_seed,
            )
            split_out["retrieval"][scope_name] = block
            _brief(f"{split_name} {scope_name}", block)
        output[split_name] = split_out

    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": payload.get("epoch"),
        "zero_eeg_tokens": payload.get("zero_eeg_tokens"),
        "learned_blank": payload.get("learned_blank"),
        "prototype_definition": (
            "L2-normalized mean BERT-L12 word vector over unique training texts "
            "for each textual (t,T)"
        ),
        "macro_definition": (
            "Mean model output embedding across all recordings/subjects for each "
            "unique (text,t), then L2 normalize; one query per unique (text,t)"
        ),
        "gallery_definition": "unique evaluation texts sharing textual (t,T)",
        "bootstrap_n": args.bootstrap_n,
        "bootstrap_seed": args.bootstrap_seed,
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "eval": output,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
