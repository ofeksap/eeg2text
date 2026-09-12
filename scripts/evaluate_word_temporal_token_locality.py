#!/usr/bin/env python3
"""Causal token-locality interventions for the conditional word model.

For every query token, replace exactly one compact valid EEG token at relative
offset -3..+3 with a token from another same-subject/same-dataset sentence.
All other pooled EEG tokens, textual positions, and masks remain unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from bert_word_encoder import encode_bert_word_bank
from eeg_input_controls import (
    chance_normalized_score,
    clustered_paired_delta_inference,
)
from evaluate_clip_word_temporal_controls import (
    decode_record_tokens,
    encode_pooled_records,
)
from evaluate_word_temporal_mrrsa import (
    assert_disjoint_text_splits,
    load_model,
)
from global_text_split import build_global_split, filter_records
from train_clip_word_temporal import (
    bert_word_targets,
    collect_unique_word_lists,
)
from word_temporal_encoder import FirstPassEegDataset


OFFSETS = tuple(range(-3, 4))
DEFAULT_REPORT_DIR = Path(
    "../reports/clip_word_temporal_cond_tT/token_locality"
)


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
        "--checkpoint",
        type=Path,
        default=Path("../checkpoints/clip_word_temporal_cond_tT/best.pt"),
    )
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-donor-maps", type=int, default=5)
    parser.add_argument("--n-permutations", type=int, default=5)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--intervention-batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def record_position_columns(records: list[dict]) -> list[dict[int, int]]:
    return [
        {int(position): col for col, position in enumerate(record["positions"].tolist())}
        for record in records
    ]


def build_position_matched_donors(
    records: list[dict],
    *,
    seed: int,
) -> tuple[list[dict[int, int]], dict]:
    """Map each target recording/textual position to a matched donor recording."""
    rng = np.random.default_rng(seed)
    random_key = rng.random(len(records))
    pos_cols = record_position_columns(records)
    donors: list[dict[int, int]] = []
    exact_t = same_subject = 0
    total = 0
    unavailable = 0
    for i, record in enumerate(records):
        row: dict[int, int] = {}
        for position in pos_cols[i]:
            candidates = [
                j
                for j, other in enumerate(records)
                if j != i
                and other["text"] != record["text"]
                and other["dataset"] == record["dataset"]
                and other["subject"].upper() == record["subject"].upper()
                and position in pos_cols[j]
            ]
            if not candidates:
                unavailable += 1
                continue
            donor = min(
                candidates,
                key=lambda j: (
                    0
                    if records[j]["n_sentence_words"]
                    == record["n_sentence_words"]
                    else 1,
                    abs(
                        int(records[j]["n_sentence_words"])
                        - int(record["n_sentence_words"])
                    ),
                    abs(int(records[j]["n_pooled"]) - int(record["n_pooled"])),
                    float(random_key[j]),
                ),
            )
            row[position] = donor
            total += 1
            same_subject += int(
                records[donor]["subject"].upper() == record["subject"].upper()
            )
            exact_t += int(
                records[donor]["n_sentence_words"]
                == record["n_sentence_words"]
            )
        donors.append(row)
    return donors, {
        "n_assignments": total,
        "n_unavailable": unavailable,
        "same_subject_rate": same_subject / max(total, 1),
        "exact_textual_T_rate": exact_t / max(total, 1),
    }


@torch.no_grad()
def precompute_bert_targets(
    records: list[dict],
    word_bank: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    targets, valid_rows = [], []
    for record in tqdm(records, desc="BERT targets", leave=False):
        n = int(record["n_pooled"])
        positions = record["positions"].unsqueeze(0).to(device)
        mask = torch.ones(1, n, dtype=torch.bool, device=device)
        bert, valid = bert_word_targets(
            [record["all_word_texts"]], positions, mask, word_bank, device
        )
        targets.append(bert[0].detach().cpu())
        valid_rows.append(valid[0].detach().cpu())
    return targets, valid_rows


def build_gallery(
    records: list[dict],
    targets: list[torch.Tensor],
    valid_rows: list[torch.Tensor],
) -> dict:
    vectors: dict[tuple[str, int], torch.Tensor] = {}
    lengths: dict[tuple[str, int], set[int]] = defaultdict(set)
    by_t: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for record, bert, valid in zip(records, targets, valid_rows, strict=True):
        total = int(record["n_sentence_words"])
        for col, raw_t in enumerate(record["positions"].tolist()):
            if not bool(valid[col]):
                continue
            key = (record["text"], int(raw_t))
            if key not in vectors:
                vectors[key] = bert[col].float()
                by_t[key[1]].append(key)
            lengths[key].add(total)
    return {"vectors": vectors, "lengths": lengths, "by_t": by_t}


@torch.no_grad()
def decode_single_token_replacements(
    model,
    records: list[dict],
    donor_map: list[dict[int, int]],
    *,
    offset: int,
    device: torch.device,
    batch_size: int,
) -> tuple[dict[tuple[int, int], torch.Tensor], dict]:
    """Decode query outputs after changing exactly one pooled token per example."""
    pos_cols = record_position_columns(records)
    examples: list[tuple[int, int, int, torch.Tensor]] = []
    for record_i, record in enumerate(records):
        n = int(record["n_pooled"])
        for center_col in range(n):
            replace_col = center_col + int(offset)
            if not 0 <= replace_col < n:
                continue
            textual_position = int(record["positions"][replace_col].item())
            donor_i = donor_map[record_i].get(textual_position)
            if donor_i is None:
                continue
            donor_col = pos_cols[donor_i][textual_position]
            examples.append(
                (
                    record_i,
                    center_col,
                    replace_col,
                    records[donor_i]["pooled"][donor_col],
                )
            )
    output: dict[tuple[int, int], torch.Tensor] = {}
    for start in tqdm(
        range(0, len(examples), batch_size),
        desc=f"replace offset {offset:+d}",
        leave=False,
    ):
        chunk = examples[start : start + batch_size]
        t_max = max(int(records[item[0]]["n_pooled"]) for item in chunk)
        dim = int(records[chunk[0][0]]["pooled"].size(-1))
        pooled = torch.zeros(len(chunk), t_max, dim, device=device)
        positions = torch.zeros(len(chunk), t_max, dtype=torch.long, device=device)
        mask = torch.zeros(len(chunk), t_max, dtype=torch.bool, device=device)
        centers = []
        for row, (record_i, center_col, replace_col, donor_token) in enumerate(chunk):
            record = records[record_i]
            n = int(record["n_pooled"])
            pooled[row, :n] = record["pooled"].to(device)
            pooled[row, replace_col] = donor_token.to(device)
            positions[row, :n] = record["positions"].to(device)
            mask[row, :n] = True
            centers.append(center_col)
        decoded = model.decode_from_pooled(pooled, positions, mask)
        for row, (record_i, center_col, _, _) in enumerate(chunk):
            output[(record_i, center_col)] = decoded[
                row, centers[row]
            ].detach().cpu()
    return output, {
        "n_interventions": len(examples),
        "n_recordings_with_interventions": len(
            {record_i for record_i, _, _, _ in examples}
        ),
    }


def permuted_record_copies(
    records: list[dict], *, seed: int
) -> tuple[list[dict], dict]:
    rng = np.random.default_rng(seed)
    out = []
    n_moved = n_total = 0
    for record in records:
        n = int(record["n_pooled"])
        order = rng.permutation(n)
        if n > 1 and np.array_equal(order, np.arange(n)):
            order = np.roll(order, 1)
        row = dict(record)
        row["pooled"] = record["pooled"][torch.as_tensor(order)].clone()
        out.append(row)
        n_total += n
        n_moved += int(np.sum(order != np.arange(n)))
    return out, {
        "n_tokens": n_total,
        "n_moved": n_moved,
        "moved_rate": n_moved / max(n_total, 1),
        "preserves_token_multiset": True,
    }


def query_rows_for_map(
    records: list[dict],
    clean_tokens: list[torch.Tensor],
    corrupt: dict[tuple[int, int], torch.Tensor],
    valid_rows: list[torch.Tensor],
) -> dict[tuple[int, int], dict]:
    rows = {}
    for (record_i, center_col), vector in corrupt.items():
        if not bool(valid_rows[record_i][center_col]):
            continue
        record = records[record_i]
        rows[(record_i, center_col)] = {
            "record_i": record_i,
            "text": record["text"],
            "t": int(record["positions"][center_col].item()),
            "T": int(record["n_sentence_words"]),
            "clean": clean_tokens[record_i][center_col],
            "corrupt": vector,
        }
    return rows


def all_query_rows(
    records: list[dict],
    clean_tokens: list[torch.Tensor],
    corrupt_tokens: list[torch.Tensor],
    valid_rows: list[torch.Tensor],
) -> dict[tuple[int, int], dict]:
    rows = {}
    for record_i, record in enumerate(records):
        for col, raw_t in enumerate(record["positions"].tolist()):
            if not bool(valid_rows[record_i][col]):
                continue
            rows[(record_i, col)] = {
                "record_i": record_i,
                "text": record["text"],
                "t": int(raw_t),
                "T": int(record["n_sentence_words"]),
                "clean": clean_tokens[record_i][col],
                "corrupt": corrupt_tokens[record_i][col],
            }
    return rows


def aggregate_macro(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["text"], row["t"], row["T"])].append(row)
    output = []
    for (text, t, total), group in sorted(grouped.items()):
        output.append(
            {
                "record_i": text,
                "text": text,
                "t": t,
                "T": total,
                "clean": F.normalize(
                    torch.stack([row["clean"] for row in group]).float().mean(dim=0),
                    p=2,
                    dim=-1,
                ),
                "corrupt": F.normalize(
                    torch.stack([row["corrupt"] for row in group]).float().mean(dim=0),
                    p=2,
                    dim=-1,
                ),
            }
        )
    return output


def paired_retrieval_table(
    rows: list[dict], gallery: dict
) -> dict[str, np.ndarray]:
    clean_hits, corrupt_hits, chance, clusters, keys = [], [], [], [], []
    for row in rows:
        key = (row["text"], row["t"])
        candidates = [
            other
            for other in gallery["by_t"].get(row["t"], [])
            if row["T"] in gallery["lengths"][other]
        ]
        if key not in candidates or len(candidates) < 2:
            continue
        matrix = torch.stack([gallery["vectors"][item] for item in candidates])
        label = candidates.index(key)
        clean_pred = int((row["clean"].float() @ matrix.T).argmax().item())
        corrupt_pred = int((row["corrupt"].float() @ matrix.T).argmax().item())
        clean_hits.append(float(clean_pred == label))
        corrupt_hits.append(float(corrupt_pred == label))
        chance.append(1.0 / len(candidates))
        clusters.append(row["record_i"])
        keys.append(key)
    return {
        "clean_hits": np.asarray(clean_hits, dtype=np.float64),
        "corrupt_hits": np.asarray(corrupt_hits, dtype=np.float64),
        "chance": np.asarray(chance, dtype=np.float64),
        "clusters": np.asarray(clusters, dtype=object),
        "keys": keys,
    }


def summarize_table(
    table: dict[str, np.ndarray], *, n_boot: int, seed: int
) -> dict:
    clean = table["clean_hits"]
    corrupt = table["corrupt_hits"]
    chance = table["chance"]
    inference = clustered_paired_delta_inference(
        clean,
        corrupt,
        chance,
        table["clusters"],
        n_boot=n_boot,
        n_perm=n_boot,
        seed=seed,
    )
    clean_r1 = float(clean.mean()) if clean.size else float("nan")
    corrupt_r1 = float(corrupt.mean()) if corrupt.size else float("nan")
    chance_r1 = float(chance.mean()) if chance.size else float("nan")
    return {
        "n_queries": int(clean.size),
        "n_clusters": int(np.unique(table["clusters"]).size),
        "clean_r1": clean_r1,
        "corrupt_r1": corrupt_r1,
        "chance_r1": chance_r1,
        "influence_r1": clean_r1 - corrupt_r1,
        "clean_s": chance_normalized_score(clean_r1, chance_r1),
        "corrupt_s": chance_normalized_score(corrupt_r1, chance_r1),
        "influence_s": (
            chance_normalized_score(clean_r1, chance_r1)
            - chance_normalized_score(corrupt_r1, chance_r1)
        ),
        "clustered": inference,
    }


def summarize_rows(
    rows: list[dict],
    gallery: dict,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    recording = paired_retrieval_table(rows, gallery)
    macro = paired_retrieval_table(aggregate_macro(rows), gallery)
    return {
        "recording_weighted": summarize_table(
            recording, n_boot=n_boot, seed=seed
        ),
        "unique_text_macro": summarize_table(
            macro, n_boot=n_boot, seed=seed + 1
        ),
    }


def average_retrieval_tables(tables: list[dict]) -> dict:
    if not tables:
        return {
            "clean_hits": np.asarray([], dtype=np.float64),
            "corrupt_hits": np.asarray([], dtype=np.float64),
            "chance": np.asarray([], dtype=np.float64),
            "clusters": np.asarray([], dtype=object),
            "keys": [],
        }
    reference = tables[0]
    for table in tables[1:]:
        if table["keys"] != reference["keys"]:
            raise ValueError("Control maps produced misaligned retrieval queries")
        if not np.array_equal(table["clusters"], reference["clusters"]):
            raise ValueError("Control maps produced misaligned clusters")
    return {
        "clean_hits": reference["clean_hits"],
        "corrupt_hits": np.stack(
            [table["corrupt_hits"] for table in tables]
        ).mean(axis=0),
        "chance": reference["chance"],
        "clusters": reference["clusters"],
        "keys": reference["keys"],
    }


def summarize_map_rows(
    map_rows: list[dict[tuple[int, int], dict]],
    gallery: dict,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    if not map_rows:
        return summarize_rows([], gallery, n_boot=n_boot, seed=seed)
    common = set(map_rows[0])
    for rows in map_rows[1:]:
        common &= set(rows)
    keys = sorted(common)
    recording_tables = [
        paired_retrieval_table([rows[key] for key in keys], gallery)
        for rows in map_rows
    ]
    macro_tables = [
        paired_retrieval_table(
            aggregate_macro([rows[key] for key in keys]), gallery
        )
        for rows in map_rows
    ]
    return {
        "recording_weighted": summarize_table(
            average_retrieval_tables(recording_tables),
            n_boot=n_boot,
            seed=seed,
        ),
        "unique_text_macro": summarize_table(
            average_retrieval_tables(macro_tables),
            n_boot=n_boot,
            seed=seed + 1,
        ),
    }


def analyze_split(
    split_name: str,
    split_records,
    model,
    word_bank,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    dataset = FirstPassEegDataset(split_records, preload=False)
    records = encode_pooled_records(
        model, dataset, device, args.eval_batch_size
    )
    clean_tokens = decode_record_tokens(
        model, records, device, args.eval_batch_size
    )
    targets, valid_rows = precompute_bert_targets(records, word_bank, device)
    gallery = build_gallery(records, targets, valid_rows)
    donor_maps, donor_stats = [], []
    for map_i in range(args.n_donor_maps):
        donors, stats = build_position_matched_donors(
            records, seed=args.seed + map_i * 10007
        )
        donor_maps.append(donors)
        donor_stats.append(stats)
    offsets = {}
    for offset in OFFSETS:
        map_rows = []
        map_counts = []
        for map_i, donor_map in enumerate(donor_maps):
            corrupt, counts = decode_single_token_replacements(
                model,
                records,
                donor_map,
                offset=offset,
                device=device,
                batch_size=args.intervention_batch_size,
            )
            map_rows.append(
                query_rows_for_map(
                    records, clean_tokens, corrupt, valid_rows
                )
            )
            map_counts.append({"map": map_i, **counts})
        offsets[str(offset)] = {
            "interventions": map_counts,
            **summarize_map_rows(
                map_rows,
                gallery,
                n_boot=args.bootstrap_n,
                seed=args.seed + 100 + offset,
            ),
        }
        primary = offsets[str(offset)]["recording_weighted"]
        print(
            f"{split_name} Δ={offset:+d}: "
            f"clean={primary['clean_r1']:.4f} "
            f"replace={primary['corrupt_r1']:.4f} "
            f"I={primary['influence_r1']:.4f} "
            f"n={primary['n_queries']}"
        )
    permutation_map_rows, permute_stats = [], []
    for map_i in range(args.n_permutations):
        permuted, stats = permuted_record_copies(
            records, seed=args.seed + 500_000 + map_i * 10007
        )
        permuted_tokens = decode_record_tokens(
            model, permuted, device, args.eval_batch_size
        )
        permutation_map_rows.append(
            all_query_rows(
                records, clean_tokens, permuted_tokens, valid_rows
            )
        )
        permute_stats.append({"map": map_i, **stats})
    permutation_result = summarize_map_rows(
        permutation_map_rows,
        gallery,
        n_boot=args.bootstrap_n,
        seed=args.seed + 900,
    )
    primary = permutation_result["recording_weighted"]
    print(
        f"{split_name} random token permutation: "
        f"clean={primary['clean_r1']:.4f} "
        f"perm={primary['corrupt_r1']:.4f} "
        f"I={primary['influence_r1']:.4f}"
    )
    return {
        "n_recordings": len(records),
        "n_gallery_keys": len(gallery["vectors"]),
        "donor_maps": donor_stats,
        "offsets": offsets,
        "random_within_sentence_permutation": {
            "maps": permute_stats,
            **permutation_result,
        },
    }


def write_csv(path: Path, results: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "split",
                "control",
                "offset",
                "weighting",
                "n_queries",
                "clean_r1",
                "corrupt_r1",
                "chance_r1",
                "influence_r1",
                "influence_ci_lo",
                "influence_ci_hi",
                "influence_s",
                "perm_p_gt0",
            ],
        )
        writer.writeheader()
        for split, block in results.items():
            entries = [
                ("single_token_replace", offset, value)
                for offset, value in block["offsets"].items()
            ]
            entries.append(
                (
                    "random_within_sentence_permutation",
                    "",
                    block["random_within_sentence_permutation"],
                )
            )
            for control, offset, value in entries:
                for weighting in ("recording_weighted", "unique_text_macro"):
                    row = value[weighting]
                    inference = row["clustered"]
                    writer.writerow(
                        {
                            "split": split,
                            "control": control,
                            "offset": offset,
                            "weighting": weighting,
                            "n_queries": row["n_queries"],
                            "clean_r1": row["clean_r1"],
                            "corrupt_r1": row["corrupt_r1"],
                            "chance_r1": row["chance_r1"],
                            "influence_r1": row["influence_r1"],
                            "influence_ci_lo": inference["delta_r1_ci"][0],
                            "influence_ci_hi": inference["delta_r1_ci"][2],
                            "influence_s": row["influence_s"],
                            "perm_p_gt0": inference["perm_p_delta_gt0"],
                        }
                    )


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise SystemExit(f"Missing checkpoint: {args.checkpoint}")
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
    train_records = filter_records(assigned, splits={"train"})
    val_records = filter_records(assigned, splits={"val"})
    test_records = filter_records(assigned, splits={"test"})
    assert_disjoint_text_splits(train_records, val_records, test_records)
    word_lists = collect_unique_word_lists(assigned)
    word_bank = encode_bert_word_bank(word_lists, device)
    model, payload = load_model(args.checkpoint, device)
    if payload.get("loss") != "cond_tT":
        raise RuntimeError("Token-locality analysis requires cond_tT checkpoint")
    results = {
        "val": analyze_split(
            "val", val_records, model, word_bank, device, args
        ),
        "test": analyze_split(
            "test", test_records, model, word_bank, device, args
        ),
    }
    report = {
        "analysis": "causal single-token locality",
        "checkpoint": str(args.checkpoint.resolve()),
        "offset_definition": (
            "offset in compact valid-EEG-token sequence; donor matched at the "
            "replaced token's unchanged textual position"
        ),
        "intervention": (
            "replace exactly one pooled EEGNet token; retain all other tokens, "
            "textual position IDs, and valid-token mask"
        ),
        "gallery": "fixed unique-text BERT gallery within exact textual (t,T)",
        "donor_matching": (
            "different text, strict same subject and dataset, same textual "
            "position; prefer exact textual T then closest T and n_pooled"
        ),
        "n_donor_maps": args.n_donor_maps,
        "n_random_permutations": args.n_permutations,
        "bootstrap_n": args.bootstrap_n,
        "split": {
            key: value
            for key, value in split_meta.items()
            if key != "text_to_split"
        },
        "results": results,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    output = args.report_dir / "results.json"
    output.write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    write_csv(args.report_dir / "influence_profile.csv", results)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
