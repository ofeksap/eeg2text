#!/usr/bin/env python3
"""Lexical-offset RSA for local and final conditional word-model embeddings.

For each central observed word t, compare its EEG-derived geometry separately
with static fastText semantics at t-2 ... t+2. Items are unique sentence texts
after averaging recordings/subjects, and pairs are restricted to exact central
(t,T) slots. Inference resamples or permutes unique sentence texts.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from tqdm import tqdm

from eeg_input_controls import build_swap_donors
from evaluate_clip_word_temporal_controls import (
    decode_record_tokens,
    encode_pooled_records,
    swap_seed_list,
    swapped_records,
)
from evaluate_word_temporal_mrrsa import (
    assert_disjoint_text_splits,
    cosine_distance,
    fdr_bh,
    load_model,
    one_sided_p,
    transform_design,
    two_sided_p,
    weighted_fit,
)
from fasttext_semantics import (
    DEFAULT_FASTTEXT_MODEL,
    FastTextSemantics,
)
from global_text_split import build_global_split, filter_records
from word_temporal_encoder import FirstPassEegDataset


OFFSETS = (-2, -1, 0, 1, 2)
OFFSET_NAMES = tuple(f"k{offset:+d}" for offset in OFFSETS)
STRUCTURE_NAMES = ("fixation_pattern", "fixation_count")
PREDICTOR_NAMES = OFFSET_NAMES + STRUCTURE_NAMES
DEPENDENTS = (
    "clean_local",
    "swap_local_mean",
    "clean_final",
    "swap_final_mean",
    "zero_final",
)
DEFAULT_REPORT_DIR = Path("../reports/clip_word_temporal_cond_tT/offset_rsa")


@dataclass
class OffsetPairTable:
    x: np.ndarray
    y: dict[str, np.ndarray]
    text_a: np.ndarray
    text_b: np.ndarray
    slots: np.ndarray
    slot_weight: np.ndarray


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
    parser.add_argument(
        "--zero-checkpoint",
        type=Path,
        default=Path("../checkpoints/clip_word_temporal_cond_tT_posonly/best.pt"),
    )
    parser.add_argument("--fasttext-model", type=Path, default=DEFAULT_FASTTEXT_MODEL)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-swap", type=int, default=5)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def semantic_lookup(
    texts_to_words: dict[str, list[str]],
    encoder: FastTextSemantics,
) -> tuple[dict[tuple[str, int], np.ndarray], dict]:
    keys: list[tuple[str, int]] = []
    surfaces: list[str] = []
    for text, words in sorted(texts_to_words.items()):
        for t, word in enumerate(words):
            keys.append((text, t))
            surfaces.append(word)
    vectors, valid, normalized = encoder.encode_tokens(surfaces)
    lookup = {
        key: vectors[i] for i, key in enumerate(keys) if bool(valid[i])
    }
    return lookup, {
        "n_word_occurrences": len(keys),
        "n_valid": int(valid.sum()),
        "n_empty_after_normalization": int(
            sum(not token for token in normalized)
        ),
        "n_invalid_nonempty": int(
            sum(
                bool(token) and not valid[i]
                for i, token in enumerate(normalized)
            )
        ),
        "coverage": float(valid.mean()) if len(valid) else float("nan"),
        "model": str(encoder.path),
        "dimension": encoder.dimension,
        "placeholder_used": False,
    }


def normalized_mean(vectors: list[torch.Tensor]) -> np.ndarray:
    matrix = torch.stack(vectors).float()
    return F.normalize(matrix.mean(dim=0), p=2, dim=-1).numpy()


def prepare_tokens_and_swaps(
    model,
    zero_model,
    dataset: FirstPassEegDataset,
    device: torch.device,
    batch_size: int,
    seed: int,
    n_swap: int,
) -> tuple[list[dict], dict[str, list[torch.Tensor]], list[list[dict]], dict]:
    records = encode_pooled_records(model, dataset, device, batch_size)
    final_rows = {
        "clean_final": decode_record_tokens(
            model, records, device, batch_size
        )
    }
    zero_records = []
    for record in records:
        row = dict(record)
        row["pooled"] = torch.zeros_like(record["pooled"])
        zero_records.append(row)
    final_rows["zero_final"] = decode_record_tokens(
        zero_model, zero_records, device, batch_size
    )
    swapped_by_map = []
    swap_meta = []
    for map_i, swap_seed in enumerate(swap_seed_list(seed, n_swap)):
        donors, stats = build_swap_donors(
            [r["subject"] for r in records],
            [r["dataset"] for r in records],
            [r["text"] for r in records],
            [r["n_sentence_words"] for r in records],
            swap_seed,
        )
        swapped = swapped_records(records, donors)
        swapped_by_map.append(swapped)
        final_rows[f"swap_{map_i}_final"] = decode_record_tokens(
            model, swapped, device, batch_size
        )
        swap_meta.append({"seed": swap_seed, **stats})
    return records, final_rows, swapped_by_map, {"maps": swap_meta}


def build_macro_offset_items(
    records: list[dict],
    final_rows: dict[str, list[torch.Tensor]],
    swapped_by_map: list[list[dict]],
    semantics: dict[tuple[str, int], np.ndarray],
) -> tuple[list[dict], dict]:
    grouped: dict[tuple[str, int, int], list[tuple[int, int]]] = defaultdict(list)
    patterns: dict[str, list[np.ndarray]] = defaultdict(list)
    exclusions = defaultdict(int)
    for rec_i, record in enumerate(records):
        total = int(record["n_sentence_words"])
        pattern = np.zeros(total, dtype=np.float64)
        for raw_t in record["positions"].tolist():
            t = int(raw_t)
            if 0 <= t < total:
                pattern[t] = 1.0
        patterns[record["text"]].append(pattern)
        for col, raw_t in enumerate(record["positions"].tolist()):
            t = int(raw_t)
            if 0 <= t < total:
                grouped[(record["text"], t, total)].append((rec_i, col))
    items = []
    for (text, t, total), occurrences in sorted(grouped.items()):
        if t < 2 or t + 2 >= total:
            exclusions["boundary"] += 1
            continue
        semantic_rows = []
        if any((text, t + offset) not in semantics for offset in OFFSETS):
            exclusions["invalid_semantic_neighbor"] += 1
            continue
        for offset in OFFSETS:
            semantic_rows.append(semantics[(text, t + offset)])
        embeddings: dict[str, np.ndarray] = {
            "clean_local": normalized_mean(
                [records[r]["pooled"][col] for r, col in occurrences]
            ),
            "clean_final": normalized_mean(
                [final_rows["clean_final"][r][col] for r, col in occurrences]
            ),
            "zero_final": normalized_mean(
                [final_rows["zero_final"][r][col] for r, col in occurrences]
            ),
        }
        for map_i, swapped in enumerate(swapped_by_map):
            embeddings[f"swap_{map_i}_local"] = normalized_mean(
                [swapped[r]["pooled"][col] for r, col in occurrences]
            )
            embeddings[f"swap_{map_i}_final"] = normalized_mean(
                [
                    final_rows[f"swap_{map_i}_final"][r][col]
                    for r, col in occurrences
                ]
            )
        fixation = np.stack(patterns[text]).mean(axis=0)
        items.append(
            {
                "text": text,
                "t": t,
                "T": total,
                "semantics": semantic_rows,
                "fixation_pattern": fixation,
                "fixation_count": float(fixation.sum()),
                "embeddings": embeddings,
                "n_recordings": len(occurrences),
            }
        )
    return items, {
        "n_common_support_items": len(items),
        "exclusions": dict(exclusions),
        "n_unique_texts": len({item["text"] for item in items}),
    }


def dependent_distance(
    left: dict, right: dict, dependent: str, n_swap: int
) -> float:
    if dependent == "swap_local_mean":
        return float(
            np.mean(
                [
                    cosine_distance(
                        left["embeddings"][f"swap_{i}_local"],
                        right["embeddings"][f"swap_{i}_local"],
                    )
                    for i in range(n_swap)
                ]
            )
        )
    if dependent == "swap_final_mean":
        return float(
            np.mean(
                [
                    cosine_distance(
                        left["embeddings"][f"swap_{i}_final"],
                        right["embeddings"][f"swap_{i}_final"],
                    )
                    for i in range(n_swap)
                ]
            )
        )
    return cosine_distance(
        left["embeddings"][dependent], right["embeddings"][dependent]
    )


def build_pair_table(
    items: list[dict], n_swap: int
) -> tuple[OffsetPairTable, dict]:
    by_slot: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for item in items:
        by_slot[(item["t"], item["T"])].append(item)
    x_rows: list[list[float]] = []
    y_rows: dict[str, list[float]] = defaultdict(list)
    text_a, text_b, slots, weights = [], [], [], []
    n_slots = 0
    for slot, group in sorted(by_slot.items()):
        if len(group) < 2:
            continue
        n_slots += 1
        n_pairs = len(group) * (len(group) - 1) // 2
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                left, right = group[i], group[j]
                x_rows.append(
                    [
                        *[
                            cosine_distance(
                                left["semantics"][k], right["semantics"][k]
                            )
                            for k in range(len(OFFSETS))
                        ],
                        cosine_distance(
                            left["fixation_pattern"], right["fixation_pattern"]
                        ),
                        abs(left["fixation_count"] - right["fixation_count"]),
                    ]
                )
                for dependent in DEPENDENTS:
                    y_rows[dependent].append(
                        dependent_distance(left, right, dependent, n_swap)
                    )
                text_a.append(left["text"])
                text_b.append(right["text"])
                slots.append(f"{slot[0]},{slot[1]}")
                weights.append(1.0 / n_pairs)
    return OffsetPairTable(
        x=np.asarray(x_rows, dtype=np.float64),
        y={
            name: np.asarray(y_rows[name], dtype=np.float64)
            for name in DEPENDENTS
        },
        text_a=np.asarray(text_a, dtype=object),
        text_b=np.asarray(text_b, dtype=object),
        slots=np.asarray(slots, dtype=object),
        slot_weight=np.asarray(weights, dtype=np.float64),
    ), {
        "n_slots_total": len(by_slot),
        "n_slots_analyzed": n_slots,
        "n_pairs": len(x_rows),
    }


def offset_metrics(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray
) -> dict:
    transformed_x, transformed_y = transform_design(x, y, weights)
    marginal = {
        name: float(np.sum(weights * transformed_x[:, i] * transformed_y) / np.sum(weights))
        for i, name in enumerate(OFFSET_NAMES)
    }
    full = weighted_fit(transformed_x, transformed_y, weights)
    structure = weighted_fit(
        transformed_x,
        transformed_y,
        weights,
        list(range(len(OFFSETS), len(PREDICTOR_NAMES))),
    )
    return {
        "rho": marginal,
        "joint_beta": {
            name: float(full["beta"][i])
            for i, name in enumerate(PREDICTOR_NAMES)
        },
        "full_r2": full["r2"],
        "structure_only_r2": structure["r2"],
        "offsets_over_structure_delta_r2": float(
            full["r2"] - structure["r2"]
        ),
    }


def fit_dependents(table: OffsetPairTable, weights: np.ndarray) -> dict:
    return {
        name: offset_metrics(table.x, values, weights)
        for name, values in table.y.items()
    }


def text_multiplicity_weights(
    table: OffsetPairTable, rng: np.random.Generator
) -> np.ndarray:
    texts = sorted(set(table.text_a.tolist()) | set(table.text_b.tolist()))
    lookup = {text: i for i, text in enumerate(texts)}
    counts = rng.multinomial(len(texts), np.full(len(texts), 1.0 / len(texts)))
    ia = np.asarray([lookup[text] for text in table.text_a])
    ib = np.asarray([lookup[text] for text in table.text_b])
    return table.slot_weight * counts[ia] * counts[ib]


def summarize_values(values: list[float]) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    return [
        float(np.quantile(array, 0.025)),
        float(np.quantile(array, 0.5)),
        float(np.quantile(array, 0.975)),
    ]


def bootstrap(
    table: OffsetPairTable, *, n_bootstrap: int, seed: int
) -> dict:
    rng = np.random.default_rng(seed)
    samples = {
        dependent: {
            "rho": {name: [] for name in OFFSET_NAMES},
            "joint_beta": {name: [] for name in OFFSET_NAMES},
            "offsets_over_structure_delta_r2": [],
        }
        for dependent in DEPENDENTS
    }
    for _ in tqdm(range(n_bootstrap), desc="offset text bootstrap", leave=False):
        weights = text_multiplicity_weights(table, rng)
        keep = weights > 0
        if int(keep.sum()) <= len(PREDICTOR_NAMES) + 2:
            continue
        for dependent in DEPENDENTS:
            metrics = offset_metrics(
                table.x[keep], table.y[dependent][keep], weights[keep]
            )
            for name in OFFSET_NAMES:
                samples[dependent]["rho"][name].append(metrics["rho"][name])
                samples[dependent]["joint_beta"][name].append(
                    metrics["joint_beta"][name]
                )
            samples[dependent]["offsets_over_structure_delta_r2"].append(
                metrics["offsets_over_structure_delta_r2"]
            )
    out = {}
    for dependent in DEPENDENTS:
        out[dependent] = {
            "n_bootstrap": len(
                samples[dependent]["offsets_over_structure_delta_r2"]
            ),
            "rho_ci": {
                name: summarize_values(samples[dependent]["rho"][name])
                for name in OFFSET_NAMES
            },
            "joint_beta_ci": {
                name: summarize_values(
                    samples[dependent]["joint_beta"][name]
                )
                for name in OFFSET_NAMES
            },
            "offsets_over_structure_delta_r2_ci": summarize_values(
                samples[dependent]["offsets_over_structure_delta_r2"]
            ),
        }
    for clean, control in (
        ("clean_local", "swap_local_mean"),
        ("clean_final", "swap_final_mean"),
        ("clean_final", "zero_final"),
    ):
        key = f"{clean}_minus_{control}"
        out[key] = {"rho_ci": {}, "joint_beta_ci": {}}
        for name in OFFSET_NAMES:
            for metric in ("rho", "joint_beta"):
                delta = (
                    np.asarray(samples[clean][metric][name])
                    - np.asarray(samples[control][metric][name])
                )
                out[key][f"{metric}_ci"][name] = summarize_values(delta.tolist())
        delta_r2 = (
            np.asarray(samples[clean]["offsets_over_structure_delta_r2"])
            - np.asarray(samples[control]["offsets_over_structure_delta_r2"])
        )
        out[key]["offsets_over_structure_delta_r2_ci"] = summarize_values(
            delta_r2.tolist()
        )
    return out


def permuted_dependents(
    items: list[dict],
    priorities: dict[str, float],
    n_swap: int,
) -> dict[str, np.ndarray]:
    by_slot: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for item in items:
        by_slot[(item["t"], item["T"])].append(item)
    out: dict[str, list[float]] = defaultdict(list)
    for _, group in sorted(by_slot.items()):
        if len(group) < 2:
            continue
        order = np.argsort([priorities[item["text"]] for item in group])
        assigned = [group[int(index)] for index in order]
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                for dependent in DEPENDENTS:
                    out[dependent].append(
                        dependent_distance(
                            assigned[i], assigned[j], dependent, n_swap
                        )
                    )
    return {
        name: np.asarray(out[name], dtype=np.float64) for name in DEPENDENTS
    }


def permutation(
    table: OffsetPairTable,
    items: list[dict],
    observed: dict,
    *,
    n_swap: int,
    n_permutations: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    texts = sorted({item["text"] for item in items})
    null = {
        dependent: {
            "rho": {name: [] for name in OFFSET_NAMES},
            "joint_beta": {name: [] for name in OFFSET_NAMES},
            "offsets_over_structure_delta_r2": [],
        }
        for dependent in DEPENDENTS
    }
    for _ in tqdm(
        range(n_permutations), desc="offset text permutation", leave=False
    ):
        priorities = {text: float(rng.random()) for text in texts}
        y_perm = permuted_dependents(items, priorities, n_swap)
        for dependent in DEPENDENTS:
            metrics = offset_metrics(
                table.x, y_perm[dependent], table.slot_weight
            )
            for name in OFFSET_NAMES:
                null[dependent]["rho"][name].append(metrics["rho"][name])
                null[dependent]["joint_beta"][name].append(
                    metrics["joint_beta"][name]
                )
            null[dependent]["offsets_over_structure_delta_r2"].append(
                metrics["offsets_over_structure_delta_r2"]
            )
    out = {}
    for dependent in DEPENDENTS:
        out[dependent] = {
            "n_permutations": n_permutations,
            "rho_p": {
                name: two_sided_p(
                    observed[dependent]["rho"][name],
                    null[dependent]["rho"][name],
                )
                for name in OFFSET_NAMES
            },
            "joint_beta_p": {
                name: two_sided_p(
                    observed[dependent]["joint_beta"][name],
                    null[dependent]["joint_beta"][name],
                )
                for name in OFFSET_NAMES
            },
            "offsets_over_structure_delta_r2_p": one_sided_p(
                observed[dependent]["offsets_over_structure_delta_r2"],
                null[dependent]["offsets_over_structure_delta_r2"],
            ),
        }
        out[dependent]["rho_q"] = fdr_bh(out[dependent]["rho_p"])
        out[dependent]["joint_beta_q"] = fdr_bh(
            out[dependent]["joint_beta_p"]
        )
    for clean, control in (
        ("clean_local", "swap_local_mean"),
        ("clean_final", "swap_final_mean"),
        ("clean_final", "zero_final"),
    ):
        key = f"{clean}_minus_{control}"
        out[key] = {"rho_p": {}, "joint_beta_p": {}}
        for name in OFFSET_NAMES:
            for metric in ("rho", "joint_beta"):
                observed_delta = (
                    observed[clean][metric][name]
                    - observed[control][metric][name]
                )
                null_delta = (
                    np.asarray(null[clean][metric][name])
                    - np.asarray(null[control][metric][name])
                )
                out[key][f"{metric}_p"][name] = two_sided_p(
                    observed_delta, null_delta.tolist()
                )
        out[key]["rho_q"] = fdr_bh(out[key]["rho_p"])
        out[key]["joint_beta_q"] = fdr_bh(out[key]["joint_beta_p"])
        observed_delta_r2 = (
            observed[clean]["offsets_over_structure_delta_r2"]
            - observed[control]["offsets_over_structure_delta_r2"]
        )
        null_delta_r2 = (
            np.asarray(null[clean]["offsets_over_structure_delta_r2"])
            - np.asarray(null[control]["offsets_over_structure_delta_r2"])
        )
        out[key]["offsets_over_structure_delta_r2_p"] = one_sided_p(
            observed_delta_r2, null_delta_r2.tolist()
        )
    return out


def observed_differences(models: dict) -> dict:
    out = {}
    for clean, control in (
        ("clean_local", "swap_local_mean"),
        ("clean_final", "swap_final_mean"),
        ("clean_final", "zero_final"),
    ):
        key = f"{clean}_minus_{control}"
        out[key] = {
            "rho": {
                name: models[clean]["rho"][name] - models[control]["rho"][name]
                for name in OFFSET_NAMES
            },
            "joint_beta": {
                name: (
                    models[clean]["joint_beta"][name]
                    - models[control]["joint_beta"][name]
                )
                for name in OFFSET_NAMES
            },
            "offsets_over_structure_delta_r2": (
                models[clean]["offsets_over_structure_delta_r2"]
                - models[control]["offsets_over_structure_delta_r2"]
            ),
        }
    return out


def analyze_split(
    split_name: str,
    split_records,
    model,
    zero_model,
    semantic_vectors: dict,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    dataset = FirstPassEegDataset(split_records, preload=False)
    records, final_rows, swapped, swap_meta = prepare_tokens_and_swaps(
        model,
        zero_model,
        dataset,
        device,
        args.eval_batch_size,
        args.seed,
        args.n_swap,
    )
    items, item_counts = build_macro_offset_items(
        records, final_rows, swapped, semantic_vectors
    )
    table, pair_counts = build_pair_table(items, args.n_swap)
    if table.x.shape[0] <= len(PREDICTOR_NAMES) + 2:
        raise RuntimeError(f"{split_name}: insufficient common-support pairs")
    models = fit_dependents(table, table.slot_weight)
    boot = bootstrap(
        table, n_bootstrap=args.n_bootstrap, seed=args.seed + 301
    )
    perm = permutation(
        table,
        items,
        models,
        n_swap=args.n_swap,
        n_permutations=args.n_permutations,
        seed=args.seed + 401,
    )
    print(
        f"{split_name}: texts={item_counts['n_unique_texts']} "
        f"items={item_counts['n_common_support_items']} "
        f"slots={pair_counts['n_slots_analyzed']} pairs={pair_counts['n_pairs']}"
    )
    for dependent in DEPENDENTS:
        profile = " ".join(
            f"{name}={models[dependent]['rho'][name]:.3f}"
            for name in OFFSET_NAMES
        )
        print(f"  {dependent}: {profile}")
    return {
        "items": item_counts,
        "pairs": pair_counts,
        "swap": swap_meta,
        "models": models,
        "clean_minus_controls": observed_differences(models),
        "bootstrap": boot,
        "permutation": perm,
    }


def write_csv(path: Path, results: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "split",
                "dependent",
                "offset",
                "rho",
                "rho_ci_lo",
                "rho_ci_hi",
                "rho_q",
                "joint_beta",
                "joint_beta_ci_lo",
                "joint_beta_ci_hi",
                "joint_beta_q",
            ],
        )
        writer.writeheader()
        for split, block in results.items():
            for dependent in DEPENDENTS:
                for name in OFFSET_NAMES:
                    rho_ci = block["bootstrap"][dependent]["rho_ci"][name]
                    beta_ci = block["bootstrap"][dependent][
                        "joint_beta_ci"
                    ][name]
                    writer.writerow(
                        {
                            "split": split,
                            "dependent": dependent,
                            "offset": name,
                            "rho": block["models"][dependent]["rho"][name],
                            "rho_ci_lo": rho_ci[0],
                            "rho_ci_hi": rho_ci[2],
                            "rho_q": block["permutation"][dependent]["rho_q"][
                                name
                            ],
                            "joint_beta": block["models"][dependent][
                                "joint_beta"
                            ][name],
                            "joint_beta_ci_lo": beta_ci[0],
                            "joint_beta_ci_hi": beta_ci[2],
                            "joint_beta_q": block["permutation"][dependent][
                                "joint_beta_q"
                            ][name],
                        }
                    )


def main() -> None:
    args = parse_args()
    for path in (args.checkpoint, args.zero_checkpoint, args.fasttext_model):
        if not path.is_file():
            raise SystemExit(f"Missing required file: {path}")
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
    texts_to_words: dict[str, list[str]] = {}
    for record in val_records + test_records:
        if record.text in texts_to_words:
            continue
        with np.load(record.path, allow_pickle=False) as payload:
            texts_to_words[record.text] = [
                str(value) for value in payload["all_word_texts"].tolist()
            ]
    encoder = FastTextSemantics(args.fasttext_model)
    semantic_vectors, coverage = semantic_lookup(texts_to_words, encoder)
    model, payload = load_model(args.checkpoint, device)
    zero_model, zero_payload = load_model(
        args.zero_checkpoint, device, require_zero=True
    )
    if payload.get("loss") != "cond_tT" or zero_payload.get("loss") != "cond_tT":
        raise RuntimeError("Both checkpoints must use cond_tT")
    results = {
        "val": analyze_split(
            "val",
            val_records,
            model,
            zero_model,
            semantic_vectors,
            device,
            args,
        ),
        "test": analyze_split(
            "test",
            test_records,
            model,
            zero_model,
            semantic_vectors,
            device,
            args,
        ),
    }
    report = {
        "analysis": "word-level lexical-offset RSA",
        "offsets": list(OFFSETS),
        "dependent_stages": {
            "local": "subject-averaged 128-d pooled EEGNet token",
            "final": "subject-averaged normalized 768-d model output",
        },
        "item": "unique (text,t,T), common support for all offsets -2..+2",
        "pair_rule": "pairs only within exact central (t,T)",
        "primary_metric": "slot-balanced Spearman RSA rho",
        "semantic_space": "official Common Crawl English fastText subword vectors",
        "coverage": coverage,
        "local_zero_control": "undefined because all local zero-EEG vectors are zero",
        "n_bootstrap": args.n_bootstrap,
        "n_permutations": args.n_permutations,
        "n_swap": args.n_swap,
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
    write_csv(args.report_dir / "offset_profile.csv", results)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
