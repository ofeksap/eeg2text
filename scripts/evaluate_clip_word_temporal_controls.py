#!/usr/bin/env python3
"""Eval-only controls on a word-temporal CLIP checkpoint.

Default paths target unique-clip 843218 and write only
reports/clip_word_temporal/eval_controls.json.

For cond_tT (858384) pass the cond_tT checkpoint and
reports/clip_word_temporal_cond_tT/eval_controls.json.
Does not touch best.pt or clip_word_temporal.json.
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
from tqdm import tqdm

from bert_word_encoder import encode_bert_word_bank
from eeg_input_controls import (
    _seeds_for_batch,
    build_swap_donors,
    chance_normalized_score,
    clustered_binary_inference,
    clustered_paired_delta_inference,
    electrode_permute,
    rank_metrics,
    within_word_time_shuffle,
)
from global_text_split import DATASET_ZUCO1, DATASET_ZUCO2, build_global_split, filter_records
from train_clip_word_temporal import (
    bert_word_targets,
    build_sentence_bert_bank,
    collect_unique_word_lists,
    encode_split_tokens,
    in_sentence_query_table,
    print_metrics,
    same_tt_query_table,
    subset_pack,
    summarize_pack,
    _fmt_ci,
)
from word_temporal_encoder import (
    FirstPassEegDataset,
    WordTemporalEncoder,
    collate_first_pass_batch,
    crop_or_pad_tokens,
)


BASELINE_VAL_IN_SENTENCE_R1 = 0.2985
BASELINE_VAL_SAME_TT_R1 = 0.4172
N_SWAP = 5
DEFAULT_CHECKPOINT = Path("../checkpoints/clip_word_temporal/best.pt")
DEFAULT_OUTPUT_JSON = Path("../reports/clip_word_temporal/eval_controls.json")
PROTECTED_JSON_NAMES = {"clip_word_temporal.json", "clip_word_temporal_cond_tT.json"}


def swap_seed_list(base_seed: int, n_swap: int) -> list[int]:
    return [int(base_seed) + i * 10007 for i in range(int(n_swap))]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Eval-only word-temporal CLIP controls (unique-clip or cond_tT).",
    )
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
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-swap", type=int, default=N_SWAP)
    parser.add_argument(
        "--swap-length",
        type=str,
        default="pooled",
        choices=("pooled", "sentence"),
        help="Donor matching length: n_pooled (843218) or textual T (cond_tT).",
    )
    parser.add_argument(
        "--primary-metric",
        type=str,
        default="in_sentence",
        choices=("in_sentence", "same_tt"),
        help="Which R@1 to highlight in Δ prints. same_tt for cond_tT.",
    )
    parser.add_argument(
        "--baseline-in-sentence",
        type=float,
        default=BASELINE_VAL_IN_SENTENCE_R1,
    )
    parser.add_argument(
        "--baseline-same-tt",
        type=float,
        default=BASELINE_VAL_SAME_TT_R1,
    )
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _mean_floats(rows: list[dict]) -> dict:
    if not rows:
        return {}
    out: dict = {}
    keys = rows[0].keys()
    for key in keys:
        values = [row[key] for row in rows]
        if all(isinstance(v, dict) for v in values):
            out[key] = _mean_floats(values)
        elif all(isinstance(v, (int, float, np.floating)) for v in values):
            out[key] = float(np.mean([float(v) for v in values]))
        else:
            out[key] = values[0]
    return out


@torch.no_grad()
def encode_pooled_records(
    model: WordTemporalEncoder,
    dataset: FirstPassEegDataset,
    device: torch.device,
    batch_size: int,
) -> list[dict]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_first_pass_batch,
        num_workers=0,
    )
    records: list[dict] = []
    for batch in tqdm(loader, desc="encode pooled z", leave=False):
        pooled, positions, word_mask = model.encode_pooled_words(
            batch["eeg"].to(device),
            batch["epoch_lengths"].to(device),
            batch["word_indices"].to(device),
            batch["subject_ids"],
        )
        for row in range(pooled.size(0)):
            keep = word_mask[row]
            n_pooled = int(keep.sum().item())
            records.append(
                {
                    "pooled": pooled[row][keep].detach().cpu(),
                    "positions": positions[row][keep].detach().cpu(),
                    "n_pooled": n_pooled,
                    "n_sentence_words": len(batch["all_word_texts"][row]),
                    "subject": batch["subject_ids"][row],
                    "dataset": batch["datasets"][row],
                    "text": batch["sentence_texts"][row],
                    "all_word_texts": batch["all_word_texts"][row],
                    "sentence_index": int(batch["sentence_index"][row].item()),
                }
            )
    return records


@torch.no_grad()
def decode_record_tokens(
    model: WordTemporalEncoder,
    records: list[dict],
    device: torch.device,
    batch_size: int,
    *,
    use_pos: bool | None = None,
    shift_tokens: int = 0,
) -> list[torch.Tensor]:
    tokens_out: list[torch.Tensor] = []
    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        t_max = max((rec["n_pooled"] for rec in chunk), default=0)
        dim = int(chunk[0]["pooled"].size(-1)) if chunk else 0
        pooled = torch.zeros(len(chunk), t_max, dim, device=device)
        positions = torch.zeros(len(chunk), t_max, dtype=torch.long, device=device)
        mask = torch.zeros(len(chunk), t_max, dtype=torch.bool, device=device)
        for i, rec in enumerate(chunk):
            n_words = rec["n_pooled"]
            if n_words <= 0:
                continue
            pooled[i, :n_words] = rec["pooled"].to(device)
            positions[i, :n_words] = rec["positions"].to(device)
            mask[i, :n_words] = True
        tokens = model.decode_from_pooled(
            pooled,
            positions,
            mask,
            use_pos=use_pos,
            shift_tokens=shift_tokens,
        )
        for i, rec in enumerate(chunk):
            n_words = rec["n_pooled"]
            tokens_out.append(tokens[i, :n_words].detach().cpu())
    return tokens_out


def pack_from_records(
    records: list[dict],
    token_rows: list[torch.Tensor],
    bank: dict[str, torch.Tensor],
    device: torch.device,
) -> dict:
    query_eeg: list[torch.Tensor] = []
    query_bert: list[torch.Tensor] = []
    query_keys: list[tuple[str, int]] = []
    query_datasets: list[str] = []
    sent_eeg: list[torch.Tensor] = []
    sent_texts: list[str] = []
    sent_datasets: list[str] = []
    sent_n_words: list[int] = []
    sent_n_pooled: list[int] = []
    sent_n_sentence_words: list[int] = []
    for rec, tokens in zip(records, token_rows, strict=True):
        n_pooled = rec["n_pooled"]
        if n_pooled < 2:
            continue
        positions = rec["positions"].unsqueeze(0).to(device)
        word_mask = torch.ones(1, n_pooled, dtype=torch.bool, device=device)
        bert_tokens, valid = bert_word_targets(
            [rec["all_word_texts"]], positions, word_mask, bank, device
        )
        keep = valid[0].cpu()
        n_words = int(keep.sum().item())
        if n_words < 2:
            continue
        eeg_row = tokens[keep]
        bert_row = bert_tokens[0].detach().cpu()[keep]
        pos_row = rec["positions"][keep]
        text = rec["text"]
        dataset_name = rec["dataset"]
        for col in range(n_words):
            query_eeg.append(eeg_row[col])
            query_bert.append(bert_row[col])
            query_keys.append((text, int(pos_row[col].item())))
            query_datasets.append(dataset_name)
        pooled = eeg_row.mean(dim=0)
        sent_eeg.append(torch.nn.functional.normalize(pooled, p=2, dim=-1))
        sent_texts.append(text)
        sent_datasets.append(dataset_name)
        sent_n_words.append(n_words)
        sent_n_pooled.append(n_pooled)
        sent_n_sentence_words.append(
            int(rec.get("n_sentence_words", len(rec["all_word_texts"])))
        )
    return {
        "query_eeg": query_eeg,
        "query_bert": query_bert,
        "query_keys": query_keys,
        "query_datasets": query_datasets,
        "sent_eeg": sent_eeg,
        "sent_texts": sent_texts,
        "sent_datasets": sent_datasets,
        "sent_n_words": sent_n_words,
        "sent_n_pooled": sent_n_pooled,
        "sent_n_sentence_words": sent_n_sentence_words,
    }


def swapped_records(records: list[dict], donors: list[int]) -> list[dict]:
    out: list[dict] = []
    for i, rec in enumerate(records):
        src = records[int(donors[i])]["pooled"]
        new_rec = dict(rec)
        new_rec["pooled"] = crop_or_pad_tokens(src, rec["n_pooled"])
        out.append(new_rec)
    return out


def same_position_metrics(pack: dict, require_same_t: bool) -> dict[str, float]:
    query_keys: list[tuple[str, int]] = pack["query_keys"]
    if not query_keys:
        return rank_metrics(np.asarray([]), k_gallery=np.asarray([]))
    word_t: list[int] = []
    pooled = pack.get("sent_n_pooled", pack["sent_n_words"])
    for n_words, n_pooled in zip(pack["sent_n_words"], pooled, strict=True):
        word_t.extend([int(n_pooled)] * int(n_words))
    ts_by_key: dict[tuple[str, int], set[int]] = defaultdict(set)
    bert_by_key: dict[tuple[str, int], torch.Tensor] = {}
    keys_by_t: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for key, bert, n_pooled in zip(query_keys, pack["query_bert"], word_t, strict=True):
        if key not in bert_by_key:
            bert_by_key[key] = bert
            keys_by_t[key[1]].append(key)
        ts_by_key[key].add(int(n_pooled))
    ranks: list[int] = []
    k_gallery: list[int] = []
    for key, eeg, n_pooled in zip(query_keys, pack["query_eeg"], word_t, strict=True):
        cands = []
        for other in keys_by_t[key[1]]:
            if require_same_t and int(n_pooled) not in ts_by_key[other]:
                continue
            cands.append(other)
        if key not in cands or len(cands) < 2:
            continue
        gallery = torch.stack([bert_by_key[item] for item in cands], dim=0)
        label = cands.index(key)
        sims = eeg.float() @ gallery.float().T
        order = torch.argsort(sims, descending=True)
        rank = int((order == label).nonzero(as_tuple=False)[0].item()) + 1
        ranks.append(rank)
        k_gallery.append(len(cands))
    return rank_metrics(np.asarray(ranks, dtype=np.float64), k_gallery=np.asarray(k_gallery))


@torch.no_grad()
def shift_all_k_metrics(
    model: WordTemporalEncoder,
    records: list[dict],
    bank: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    hits = 0.0
    n_words = 0
    n_recs = 0
    n_shifts = 0
    for rec in records:
        n_pooled = rec["n_pooled"]
        if n_pooled < 2:
            continue
        positions = rec["positions"].unsqueeze(0).to(device)
        word_mask = torch.ones(1, n_pooled, dtype=torch.bool, device=device)
        bert_tokens, valid = bert_word_targets(
            [rec["all_word_texts"]], positions, word_mask, bank, device
        )
        keep = valid[0]
        n_keep = int(keep.sum().item())
        if n_keep < 2:
            continue
        bert = bert_tokens[0][keep]
        shifts = list(range(1, n_pooled))
        pooled = rec["pooled"].unsqueeze(0).to(device)
        for shift in shifts:
            tokens = model.decode_from_pooled(
                pooled, positions, word_mask, shift_tokens=shift
            )
            eeg = tokens[0][keep]
            pred = (eeg @ bert.T).argmax(dim=1)
            hits += float((pred == torch.arange(n_keep, device=device)).sum().item())
            n_words += n_keep
            n_shifts += 1
        n_recs += 1
    top1 = (hits / n_words) if n_words else 0.0
    chance = (float(n_shifts) / float(n_words)) if n_words else float("nan")
    return {
        "in_sentence_r1": float(top1),
        "in_sentence_chance": float(chance),
        "in_sentence_n": int(n_words),
        "n_recordings": int(n_recs),
        "n_shifts": int(n_shifts),
    }


def make_raw_corrupt(name: str, seed: int):
    def _transform(eeg: torch.Tensor, lengths: torch.Tensor, batch: dict) -> torch.Tensor:
        seeds = _seeds_for_batch(seed, batch["sentence_index"].tolist())
        if name == "within_word_time":
            return within_word_time_shuffle(eeg, lengths, seeds)
        if name == "electrode_perm":
            return electrode_permute(eeg, lengths, seeds)
        raise ValueError(name)

    return _transform


def scoped_blocks(
    pack: dict,
    sentence_bert: dict[str, torch.Tensor],
    extra: dict | None = None,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    scopes = {
        "pooled": None,
        DATASET_ZUCO1: DATASET_ZUCO1,
        DATASET_ZUCO2: DATASET_ZUCO2,
    }
    out = {}
    for scope_name, keep in scopes.items():
        scoped = pack if keep is None else subset_pack(pack, keep)
        metrics = summarize_pack(scoped, sentence_bert, n_boot=n_boot, seed=seed)
        if extra and scope_name in extra:
            metrics.update(extra[scope_name])
        out[scope_name] = metrics
    return out


def scoped_tables(pack: dict) -> dict:
    scopes = {
        "pooled": None,
        DATASET_ZUCO1: DATASET_ZUCO1,
        DATASET_ZUCO2: DATASET_ZUCO2,
    }
    out = {}
    for scope_name, keep in scopes.items():
        scoped = pack if keep is None else subset_pack(pack, keep)
        out[scope_name] = {
            "same_tt": same_tt_query_table(scoped),
            "in_sent": in_sentence_query_table(scoped),
        }
    return out


def _tables_aligned(a: dict, b: dict) -> bool:
    if a["hits"].shape != b["hits"].shape:
        return False
    if not np.array_equal(a["cluster_ids"], b["cluster_ids"]):
        return False
    if "query_keys" in a and "query_keys" in b:
        return list(a["query_keys"]) == list(b["query_keys"])
    return True


def mean_hit_table(tables: list[dict]) -> dict:
    hits = np.mean([t["hits"] for t in tables], axis=0)
    out = dict(tables[0])
    out["hits"] = np.asarray(hits, dtype=np.float64)
    return out


def apply_mean_hits_metrics(
    block: dict,
    tables: dict,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    """Replace averaged nested CIs with inference on mean hits across swap maps."""
    out = {}
    for scope_name, metrics in block.items():
        row = dict(metrics)
        tt = tables[scope_name]["same_tt"]
        ins = tables[scope_name]["in_sent"]
        tt_inf = clustered_binary_inference(
            tt["hits"], tt["chance"], tt["cluster_ids"], n_boot=n_boot, n_perm=n_boot, seed=seed
        )
        in_inf = clustered_binary_inference(
            ins["hits"], ins["chance"], ins["cluster_ids"], n_boot=n_boot, n_perm=n_boot, seed=seed
        )
        same_tt = dict(row.get("same_tt_unique_text") or {})
        same_tt["top1"] = tt_inf["r1"]
        same_tt["s_norm"] = tt_inf["s_norm"]
        same_tt["clustered"] = tt_inf
        row["same_tt_unique_text"] = same_tt
        row["in_sentence_r1"] = in_inf["r1"]
        row["in_sentence_s"] = in_inf["s_norm"]
        row["in_sentence_clustered"] = in_inf
        out[scope_name] = row
    return out


def print_control(title: str, block: dict) -> None:
    for scope_name, metrics in block.items():
        print_metrics(f"{title} {scope_name}", metrics)


def control_delta(
    clean_block: dict,
    other_block: dict,
    clean_tables: dict | None = None,
    other_tables: dict | None = None,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    out: dict = {}
    for scope_name, clean in clean_block.items():
        other = other_block[scope_name]
        clean_tt = float(clean["same_tt_unique_text"]["top1"])
        other_tt = float(other["same_tt_unique_text"]["top1"])
        chance_tt = float(clean["same_tt_unique_text"].get("chance_top1", float("nan")))
        clean_in = float(clean["in_sentence_r1"])
        other_in = float(other["in_sentence_r1"])
        chance_in = float(clean["in_sentence_chance"])
        s_clean_tt = chance_normalized_score(clean_tt, chance_tt)
        s_other_tt = chance_normalized_score(other_tt, chance_tt)
        s_clean_in = chance_normalized_score(clean_in, chance_in)
        s_other_in = chance_normalized_score(other_in, chance_in)
        row = {
            "same_tt_r1_clean": clean_tt,
            "same_tt_r1_other": other_tt,
            "same_tt_chance": chance_tt,
            "delta_eeg": clean_tt - other_tt,
            "same_tt_s_clean": s_clean_tt,
            "same_tt_s_other": s_other_tt,
            "delta_s": s_clean_tt - s_other_tt,
            "in_sentence_r1_clean": clean_in,
            "in_sentence_r1_other": other_in,
            "delta_in_sentence": clean_in - other_in,
            "in_sentence_s_clean": s_clean_in,
            "in_sentence_s_other": s_other_in,
            "delta_in_sentence_s": s_clean_in - s_other_in,
        }
        if clean_tables is not None and other_tables is not None:
            tt_a = clean_tables[scope_name]["same_tt"]
            tt_b = other_tables[scope_name]["same_tt"]
            in_a = clean_tables[scope_name]["in_sent"]
            in_b = other_tables[scope_name]["in_sent"]
            if _tables_aligned(tt_a, tt_b):
                row["same_tt_clustered"] = clustered_paired_delta_inference(
                    tt_a["hits"],
                    tt_b["hits"],
                    tt_a["chance"],
                    tt_a["cluster_ids"],
                    n_boot=n_boot,
                    n_perm=n_boot,
                    seed=seed,
                )
            if _tables_aligned(in_a, in_b):
                row["in_sentence_clustered"] = clustered_paired_delta_inference(
                    in_a["hits"],
                    in_b["hits"],
                    in_a["chance"],
                    in_a["cluster_ids"],
                    n_boot=n_boot,
                    n_perm=n_boot,
                    seed=seed,
                )
        out[scope_name] = row
    return out


def print_delta(title: str, delta_by_scope: dict, *, primary: str) -> None:
    for scope_name, row in delta_by_scope.items():
        tt_cl = row.get("same_tt_clustered") or {}
        in_cl = row.get("in_sentence_clustered") or {}
        if primary == "same_tt":
            print(
                f"{title} {scope_name}: Δ_EEG R@1 {row['delta_eeg']:.4f} "
                f"ΔS {row.get('delta_s', float('nan')):.4f} "
                f"(clean {row['same_tt_r1_clean']:.4f} S={row.get('same_tt_s_clean', float('nan')):.4f} − "
                f"ctrl {row['same_tt_r1_other']:.4f} S={row.get('same_tt_s_other', float('nan')):.4f}; "
                f"n_sent={int(tt_cl.get('n_sentences', 0))}, "
                f"ΔR@1 95% CI {_fmt_ci(tt_cl.get('delta_r1_ci'))}, "
                f"ΔS 95% CI {_fmt_ci(tt_cl.get('delta_s_ci'))}, "
                f"perm p={float(tt_cl.get('perm_p_delta_gt0', float('nan'))):.4f}) | "
                f"Δ in-sent {row['delta_in_sentence']:.4f}"
            )
        else:
            print(
                f"{title} {scope_name}: Δ in-sent R@1 {row['delta_in_sentence']:.4f} "
                f"ΔS {row.get('delta_in_sentence_s', float('nan')):.4f} "
                f"(clean {row['in_sentence_r1_clean']:.4f} − "
                f"ctrl {row['in_sentence_r1_other']:.4f}; "
                f"n_sent={int(in_cl.get('n_sentences', 0))}, "
                f"ΔR@1 95% CI {_fmt_ci(in_cl.get('delta_r1_ci'))}, "
                f"perm p={float(in_cl.get('perm_p_delta_gt0', float('nan'))):.4f}) | "
                f"Δ same-tT {row['delta_eeg']:.4f}"
            )


def swap_lengths(records: list[dict], kind: str) -> list[int]:
    if kind == "sentence":
        return [
            int(rec.get("n_sentence_words", len(rec["all_word_texts"])))
            for rec in records
        ]
    return [int(rec["n_pooled"]) for rec in records]


def main() -> None:
    args = parse_args()
    if args.output_json.name in PROTECTED_JSON_NAMES:
        raise SystemExit(f"Refusing to overwrite {args.output_json.name}")
    if (
        args.checkpoint.resolve() != DEFAULT_CHECKPOINT.resolve()
        and args.output_json.resolve() == DEFAULT_OUTPUT_JSON.resolve()
    ):
        raise SystemExit(
            "Non-default checkpoint must not overwrite "
            "reports/clip_word_temporal/eval_controls.json"
        )
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Missing checkpoint: {args.checkpoint}")
    if not args.cache_zuco1.exists() or not args.cache_zuco2.exists():
        raise SystemExit("First-pass caches missing.")

    assigned, split_meta = build_global_split(
        args.cache_zuco1,
        args.cache_zuco2,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    val_recs = filter_records(assigned, splits={"val"})
    test_recs = filter_records(assigned, splits={"test"})
    val_ds = FirstPassEegDataset(val_recs, preload=False)
    test_ds = FirstPassEegDataset(test_recs, preload=False)
    print(f"Recordings val={len(val_recs)} test={len(test_recs)}")

    word_lists = collect_unique_word_lists(assigned)
    word_bank = encode_bert_word_bank(word_lists, device)
    sentence_bert = build_sentence_bert_bank([r.text for r in assigned], device)

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = WordTemporalEncoder(
        embed_dim=int(payload.get("embed_dim", 128)),
        d_model=int(payload.get("d_model", 256)),
        dropout=float(payload.get("mlp_dropout", 0.1)),
        per_trial_norm=True,
        subject_zscore=True,
        use_pos=True,
        use_transformer=True,
        zero_eeg_tokens=False,
    ).to(device)
    model.load_trained_state(payload["model"], payload.get("subject_ids"))
    model.freeze_eegnet()
    model.to(device)
    model.eval()
    print(
        f"Loaded {args.checkpoint} (epoch {payload.get('epoch')}, "
        f"loss={payload.get('loss')}, "
        f"val_in_sentence_r1={payload.get('val_in_sentence_r1')}, "
        f"val_same_tt_r1={payload.get('val_same_tt_r1')})"
    )
    print(
        f"swap_length={args.swap_length} primary_metric={args.primary_metric} "
        f"bootstrap_n={args.bootstrap_n} cluster=sentence_recording"
    )

    eval_out: dict = {}
    scopes = {
        "pooled": None,
        DATASET_ZUCO1: DATASET_ZUCO1,
        DATASET_ZUCO2: DATASET_ZUCO2,
    }
    boot_kw = dict(n_boot=args.bootstrap_n, seed=args.bootstrap_seed)
    for split_name, split_ds in (("val", val_ds), ("test", test_ds)):
        print(f"\n=== {split_name} controls ===")
        records = encode_pooled_records(model, split_ds, device, args.eval_batch_size)
        clean_tokens = decode_record_tokens(model, records, device, args.eval_batch_size)
        clean_pack = pack_from_records(records, clean_tokens, word_bank, device)
        clean_block = scoped_blocks(clean_pack, sentence_bert, **boot_kw)
        clean_tables = scoped_tables(clean_pack)
        print_control(f"{split_name} clean", clean_block)

        nopos_tokens = decode_record_tokens(
            model, records, device, args.eval_batch_size, use_pos=False
        )
        nopos_pack = pack_from_records(records, nopos_tokens, word_bank, device)
        nopos_block = scoped_blocks(nopos_pack, sentence_bert, **boot_kw)
        print_control(f"{split_name} eval_no_pos", nopos_block)

        shift_tokens = decode_record_tokens(
            model, records, device, args.eval_batch_size, shift_tokens=1
        )
        shift_pack = pack_from_records(records, shift_tokens, word_bank, device)
        shift_block = scoped_blocks(shift_pack, sentence_bert, **boot_kw)
        shift_tables = scoped_tables(shift_pack)
        print_control(f"{split_name} token_shift_k1", shift_block)

        shift_all = {}
        for scope_name, keep in scopes.items():
            recs = records if keep is None else [r for r in records if r["dataset"] == keep]
            shift_all[scope_name] = shift_all_k_metrics(model, recs, word_bank, device)
            row = shift_all[scope_name]
            row["in_sentence_s"] = chance_normalized_score(
                row["in_sentence_r1"], row["in_sentence_chance"]
            )
            print(
                f"{split_name} token_shift_all_k {scope_name}: "
                f"in-sent R@1 {row['in_sentence_r1']:.4f} "
                f"S={row['in_sentence_s']:.4f} "
                f"(chance {row['in_sentence_chance']:.4f})"
            )

        same_pos = {}
        same_pos_t = {}
        for scope_name, keep in scopes.items():
            scoped = clean_pack if keep is None else subset_pack(clean_pack, keep)
            same_pos[scope_name] = same_position_metrics(scoped, require_same_t=False)
            same_pos_t[scope_name] = same_position_metrics(scoped, require_same_t=True)
            print(
                f"{split_name} same_position {scope_name}: "
                f"R@1 {same_pos[scope_name]['top1']:.4f} "
                f"S={same_pos[scope_name].get('s_norm', float('nan')):.4f} "
                f"R@5 {same_pos[scope_name]['top5']:.4f} "
                f"MRR {same_pos[scope_name]['mrr']:.4f} "
                f"(chance {same_pos[scope_name]['chance_top1']:.4f}, "
                f"n={same_pos[scope_name]['n_queries']})"
            )
            print(
                f"{split_name} same_position_same_T {scope_name}: "
                f"R@1 {same_pos_t[scope_name]['top1']:.4f} "
                f"S={same_pos_t[scope_name].get('s_norm', float('nan')):.4f} "
                f"R@5 {same_pos_t[scope_name]['top5']:.4f} "
                f"MRR {same_pos_t[scope_name]['mrr']:.4f} "
                f"(chance {same_pos_t[scope_name]['chance_top1']:.4f}, "
                f"n={same_pos_t[scope_name]['n_queries']})"
            )

        swap_seeds = swap_seed_list(args.seed, args.n_swap)
        swap_maps = []
        swap_mean_rows: dict[str, list[dict]] = {name: [] for name in scopes}
        swap_table_maps: list[dict] = []
        lengths = swap_lengths(records, args.swap_length)
        for seed in swap_seeds:
            donors, stats = build_swap_donors(
                [r["subject"] for r in records],
                [r["dataset"] for r in records],
                [r["text"] for r in records],
                lengths,
                seed,
            )
            swapped = swapped_records(records, donors)
            swapped_tokens = decode_record_tokens(
                model, swapped, device, args.eval_batch_size
            )
            swapped_pack = pack_from_records(records, swapped_tokens, word_bank, device)
            map_block = scoped_blocks(swapped_pack, sentence_bert, **boot_kw)
            map_tables = scoped_tables(swapped_pack)
            print_control(f"{split_name} eeg_swap seed={seed}", map_block)
            swap_maps.append({"seed": int(seed), "stats": stats, "metrics": map_block})
            swap_table_maps.append(map_tables)
            for scope_name in scopes:
                swap_mean_rows[scope_name].append(map_block[scope_name])
        swap_block = {name: _mean_floats(rows) for name, rows in swap_mean_rows.items()}
        mean_tables = {
            scope_name: {
                "same_tt": mean_hit_table([m[scope_name]["same_tt"] for m in swap_table_maps]),
                "in_sent": mean_hit_table([m[scope_name]["in_sent"] for m in swap_table_maps]),
            }
            for scope_name in scopes
        }
        swap_block = apply_mean_hits_metrics(swap_block, mean_tables, **boot_kw)
        print_control(f"{split_name} eeg_swap mean", swap_block)
        swap_delta = control_delta(
            clean_block, swap_block, clean_tables, mean_tables, **boot_kw
        )
        print_delta(f"{split_name} eeg_swap Δ_EEG", swap_delta, primary=args.primary_metric)

        shift_delta = control_delta(
            clean_block, shift_block, clean_tables, shift_tables, **boot_kw
        )
        print_delta(f"{split_name} token_shift_k1 Δ", shift_delta, primary=args.primary_metric)

        corrupt_blocks = {}
        corrupt_deltas = {}
        for corrupt_name in ("within_word_time", "electrode_perm"):
            pack = encode_split_tokens(
                model,
                split_ds,
                word_bank,
                device,
                args.eval_batch_size,
                eeg_transform=make_raw_corrupt(corrupt_name, args.seed),
            )
            block = scoped_blocks(pack, sentence_bert, **boot_kw)
            tables = scoped_tables(pack)
            print_control(f"{split_name} {corrupt_name}", block)
            delta = control_delta(clean_block, block, clean_tables, tables, **boot_kw)
            print_delta(f"{split_name} {corrupt_name} Δ", delta, primary=args.primary_metric)
            corrupt_blocks[corrupt_name] = block
            corrupt_deltas[corrupt_name] = delta

        eval_out[split_name] = {
            "clean": clean_block,
            "eeg_swap": {
                "mean": swap_block,
                "maps": swap_maps,
                "delta": swap_delta,
                "length": args.swap_length,
            },
            "token_shift_k1": shift_block,
            "token_shift_k1_delta": shift_delta,
            "token_shift_all_k": shift_all,
            "same_position": same_pos,
            "same_position_same_T": same_pos_t,
            "eval_no_pos": nopos_block,
            "within_word_time": corrupt_blocks["within_word_time"],
            "within_word_time_delta": corrupt_deltas["within_word_time"],
            "electrode_perm": corrupt_blocks["electrode_perm"],
            "electrode_perm_delta": corrupt_deltas["electrode_perm"],
        }

    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "baseline_val_in_sentence_r1": args.baseline_in_sentence,
        "baseline_val_same_tt_r1": args.baseline_same_tt,
        "loaded_val_in_sentence_r1": payload.get("val_in_sentence_r1"),
        "loaded_val_same_tt_r1": payload.get("val_same_tt_r1"),
        "loaded_epoch": payload.get("epoch"),
        "loaded_loss": payload.get("loss"),
        "n_swap": args.n_swap,
        "swap_length": args.swap_length,
        "primary_metric": args.primary_metric,
        "bootstrap_n": args.bootstrap_n,
        "bootstrap_seed": args.bootstrap_seed,
        "chance_normalized": "S=(R@1-chance)/(1-chance)",
        "cluster": "sentence_recording",
        "swap_seeds": swap_seed_list(args.seed, args.n_swap),
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "eval": eval_out,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
