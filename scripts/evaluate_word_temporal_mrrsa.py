#!/usr/bin/env python3
"""Held-out word-level multiple-regression RSA for conditional (t,T) CLIP.

Items are unique (text, t, T) occurrences after averaging model outputs across
recordings/subjects.  Only pairs within the same exact (t,T) slot enter the
regression.  Inference resamples unique texts, never individual RDM pairs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from torch.utils.data import DataLoader
from tqdm import tqdm

from eeg_input_controls import (
    _seeds_for_batch,
    build_swap_donors,
    electrode_permute,
    within_word_time_shuffle,
)
from evaluate_clip_word_temporal_controls import (
    decode_record_tokens,
    encode_pooled_records,
    swapped_records,
    swap_seed_list,
)
from fasttext_semantics import DEFAULT_FASTTEXT_MODEL, FastTextSemantics
from global_text_split import (
    DATASET_ZUCO1,
    DATASET_ZUCO2,
    build_global_split,
    filter_records,
)
from lemma_vocab import annotate_words, lemma_and_pos, load_spacy, normalize_surface
from text_space_diagnostic import encode_glove
from word_temporal_encoder import (
    FirstPassEegDataset,
    WordTemporalEncoder,
    collate_first_pass_batch,
)

try:
    from wordfreq import zipf_frequency as _zipf_frequency
except ImportError:
    _zipf_frequency = None


PREDICTORS = (
    "target_semantics",
    "context_semantics",
    "pos",
    "lemma_identity",
    "frequency",
    "length",
    "fixation_pattern",
    "fixation_count",
)
LINGUISTIC = PREDICTORS[:6]
STRUCTURAL = PREDICTORS[6:]
DEFAULT_CHECKPOINT = Path("../checkpoints/clip_word_temporal_cond_tT/best.pt")
DEFAULT_ZERO_CHECKPOINT = Path(
    "../checkpoints/clip_word_temporal_cond_tT_posonly/best.pt"
)
DEFAULT_REPORT_DIR = Path("../reports/clip_word_temporal_cond_tT/mrrsa")


@dataclass
class PairTable:
    x: np.ndarray
    y: dict[str, np.ndarray]
    text_a: np.ndarray
    text_b: np.ndarray
    slots: np.ndarray
    slot_weight: np.ndarray
    pair_weight: np.ndarray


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
    parser.add_argument(
        "--zero-checkpoint", type=Path, default=DEFAULT_ZERO_CHECKPOINT
    )
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--semantic-space",
        choices=("fasttext", "glove"),
        default="fasttext",
        help="Independent static semantic space; fastText is coverage-safe primary.",
    )
    parser.add_argument(
        "--fasttext-model", type=Path, default=DEFAULT_FASTTEXT_MODEL
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-swap", type=int, default=5)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def load_model(
    checkpoint: Path,
    device: torch.device,
    *,
    require_zero: bool = False,
) -> tuple[WordTemporalEncoder, dict]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    is_zero = bool(payload.get("zero_eeg_tokens", False))
    if require_zero and not is_zero:
        raise ValueError(f"{checkpoint} is not a zero-EEG checkpoint")
    model = WordTemporalEncoder(
        embed_dim=int(payload.get("embed_dim", 128)),
        d_model=int(payload.get("d_model", 256)),
        dropout=float(payload.get("mlp_dropout", 0.1)),
        per_trial_norm=True,
        subject_zscore=not is_zero,
        use_pos=bool(payload.get("use_pos", True)),
        use_transformer=bool(payload.get("use_transformer", True)),
        zero_eeg_tokens=is_zero,
        learned_blank=bool(payload.get("learned_blank", is_zero)),
    ).to(device)
    model.load_trained_state(payload["model"], payload.get("subject_ids"))
    model.freeze_eegnet()
    model.eval()
    return model, payload


def make_raw_corrupt(name: str, seed: int):
    def transform(eeg: torch.Tensor, lengths: torch.Tensor, batch: dict):
        seeds = _seeds_for_batch(seed, batch["sentence_index"].tolist())
        if name == "within_word_time":
            return within_word_time_shuffle(eeg, lengths, seeds)
        if name == "electrode_perm":
            return electrode_permute(eeg, lengths, seeds)
        raise ValueError(name)

    return transform


@torch.no_grad()
def encode_pooled_records_transformed(
    model: WordTemporalEncoder,
    dataset: FirstPassEegDataset,
    device: torch.device,
    batch_size: int,
    transform,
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
    for batch in tqdm(loader, desc="raw EEG control", leave=False):
        eeg = batch["eeg"].to(device)
        lengths = batch["epoch_lengths"].to(device)
        eeg = transform(eeg, lengths, batch)
        pooled, positions, word_mask = model.encode_pooled_words(
            eeg,
            lengths,
            batch["word_indices"].to(device),
            batch["subject_ids"],
        )
        for row in range(pooled.size(0)):
            keep = word_mask[row]
            records.append(
                {
                    "pooled": pooled[row][keep].detach().cpu(),
                    "positions": positions[row][keep].detach().cpu(),
                    "n_pooled": int(keep.sum().item()),
                    "n_sentence_words": len(batch["all_word_texts"][row]),
                    "subject": batch["subject_ids"][row],
                    "dataset": batch["datasets"][row],
                    "text": batch["sentence_texts"][row],
                    "all_word_texts": batch["all_word_texts"][row],
                    "sentence_index": int(batch["sentence_index"][row].item()),
                }
            )
    return records


def assert_record_alignment(reference: list[dict], other: list[dict]) -> None:
    if len(reference) != len(other):
        raise ValueError("Control recording count differs from clean")
    for clean, control in zip(reference, other, strict=True):
        for key in ("text", "subject", "dataset", "n_pooled", "n_sentence_words"):
            if clean[key] != control[key]:
                raise ValueError(f"Control misalignment at {key}")
        if not torch.equal(clean["positions"], control["positions"]):
            raise ValueError("Control changed valid fixation positions")


def zero_records(records: list[dict]) -> list[dict]:
    out = []
    for record in records:
        row = dict(record)
        row["pooled"] = torch.zeros_like(record["pooled"])
        out.append(row)
    return out


def encode_controls(
    model: WordTemporalEncoder,
    zero_model: WordTemporalEncoder,
    dataset: FirstPassEegDataset,
    device: torch.device,
    batch_size: int,
    *,
    seed: int,
    n_swap: int,
) -> tuple[list[dict], dict[str, list[torch.Tensor]], dict]:
    records = encode_pooled_records(model, dataset, device, batch_size)
    tokens: dict[str, list[torch.Tensor]] = {
        "clean": decode_record_tokens(model, records, device, batch_size)
    }
    for name in ("within_word_time", "electrode_perm"):
        transformed = encode_pooled_records_transformed(
            model,
            dataset,
            device,
            batch_size,
            make_raw_corrupt(name, seed),
        )
        assert_record_alignment(records, transformed)
        tokens[name] = decode_record_tokens(model, transformed, device, batch_size)
    swap_stats = []
    for map_i, swap_seed in enumerate(swap_seed_list(seed, n_swap)):
        donors, stats = build_swap_donors(
            [r["subject"] for r in records],
            [r["dataset"] for r in records],
            [r["text"] for r in records],
            [r["n_sentence_words"] for r in records],
            swap_seed,
        )
        swapped = swapped_records(records, donors)
        tokens[f"swap_{map_i}"] = decode_record_tokens(
            model, swapped, device, batch_size
        )
        swap_stats.append({"seed": swap_seed, **stats})
    tokens["zero_eeg"] = decode_record_tokens(
        zero_model, zero_records(records), device, batch_size
    )
    return records, tokens, {"maps": swap_stats}


def training_frequency(train_records) -> tuple[dict[str, float], float]:
    unique: dict[str, list[str]] = {}
    for record in train_records:
        if record.text in unique:
            continue
        with np.load(record.path, allow_pickle=False) as payload:
            words = [str(x) for x in payload["all_word_texts"].tolist()]
        unique[record.text] = words
    counts: Counter[str] = Counter()
    for words in unique.values():
        counts.update(
            key for word in words if (key := normalize_surface(word).lower())
        )
    values = {
        word: math.log10((count + 1.0) / (sum(counts.values()) + len(counts)))
        for word, count in counts.items()
    }
    default = math.log10(1.0 / (sum(counts.values()) + len(counts)))
    return values, default


def word_frequency(word: str, corpus: dict[str, float], default: float) -> float:
    key = normalize_surface(word).lower()
    if _zipf_frequency is not None and key:
        value = float(_zipf_frequency(key, "en"))
        if np.isfinite(value):
            return value
    return float(corpus.get(key, default))


def linguistic_annotations(
    texts_to_words: dict[str, list[str]],
    train_freq: dict[str, float],
    default_freq: float,
    device: torch.device,
    *,
    semantic_space: str,
    fasttext_model: Path,
) -> tuple[dict[tuple[str, int], dict], dict]:
    nlp, Doc = load_spacy()
    raw: dict[tuple[str, int], dict] = {}
    target_strings: list[str] = []
    context_word_lists: list[list[str]] = []
    keys: list[tuple[str, int]] = []
    for text, words in sorted(texts_to_words.items()):
        doc = annotate_words(nlp, Doc, words)
        for t, token in enumerate(doc):
            surface = normalize_surface(words[t]).lower()
            lemma, pos = lemma_and_pos(token)
            key = (text, t)
            keys.append(key)
            target_strings.append(surface)
            context_word_lists.append(words[:t] + words[t + 1 :])
            raw[key] = {
                "surface": surface,
                "lemma": lemma or surface,
                "pos": pos or "X",
                "frequency": word_frequency(surface, train_freq, default_freq),
                "length": len(surface),
            }
    if semantic_space == "fasttext":
        encoder = FastTextSemantics(fasttext_model)
        target, target_valid, normalized = encoder.encode_tokens(target_strings)
        context, context_valid = encoder.encode_contexts(context_word_lists)
        semantic_source = str(encoder.path)
    elif semantic_space == "glove":
        target = encode_glove(target_strings, device)
        context = encode_glove(
            [" ".join(words).strip() for words in context_word_lists], device
        )
        target_valid = np.linalg.norm(target, axis=1) > 1e-12
        context_valid = np.linalg.norm(context, axis=1) > 1e-12
        normalized = target_strings
        semantic_source = (
            "sentence-transformers/average_word_embeddings_glove.6B.300d"
        )
    else:
        raise ValueError(semantic_space)
    for i, key in enumerate(keys):
        raw[key]["target_glove"] = target[i]
        raw[key]["context_glove"] = context[i]
        raw[key]["target_glove_valid"] = bool(target_valid[i])
        raw[key]["context_glove_valid"] = bool(context_valid[i])
    coverage = {
        "n_items": len(keys),
        "semantic_space": semantic_space,
        "semantic_source": semantic_source,
        "target_valid": int(target_valid.sum()),
        "target_empty_after_normalization": int(
            sum(not value for value in normalized)
        ),
        "target_invalid_nonempty": int(
            sum(
                bool(value) and not target_valid[i]
                for i, value in enumerate(normalized)
            )
        ),
        "context_valid": int(context_valid.sum()),
        "context_invalid": int((~context_valid).sum()),
        "target_glove_valid": int(target_valid.sum()),
        "context_glove_valid": int(context_valid.sum()),
        "frequency_source": "wordfreq_zipf" if _zipf_frequency is not None else "train_unigram_log10",
        "pos_counts": dict(Counter(row["pos"] for row in raw.values())),
    }
    return raw, coverage


def build_macro_items(
    records: list[dict],
    token_rows: dict[str, list[torch.Tensor]],
    annotations: dict[tuple[str, int], dict],
) -> list[dict]:
    grouped: dict[tuple[str, int, int], list[tuple[int, int]]] = defaultdict(list)
    text_patterns: dict[str, list[np.ndarray]] = defaultdict(list)
    texts_to_words: dict[str, list[str]] = {}
    for rec_i, record in enumerate(records):
        total = int(record["n_sentence_words"])
        texts_to_words.setdefault(record["text"], record["all_word_texts"])
        pattern = np.zeros(total, dtype=np.float64)
        for t in record["positions"].tolist():
            if 0 <= int(t) < total:
                pattern[int(t)] = 1.0
        text_patterns[record["text"]].append(pattern)
        for col, t_raw in enumerate(record["positions"].tolist()):
            t = int(t_raw)
            if 0 <= t < total and (record["text"], t) in annotations:
                grouped[(record["text"], t, total)].append((rec_i, col))
    items = []
    for (text, t, total), occurrences in sorted(grouped.items()):
        ann = annotations[(text, t)]
        if not ann["target_glove_valid"] or not ann["context_glove_valid"]:
            continue
        embeddings = {}
        for name, rows in token_rows.items():
            matrix = torch.stack([rows[r][c] for r, c in occurrences]).float()
            embeddings[name] = F.normalize(matrix.mean(dim=0), p=2, dim=-1).numpy()
        fixation = np.stack(text_patterns[text]).mean(axis=0)
        items.append(
            {
                "text": text,
                "t": t,
                "T": total,
                "surface": ann["surface"],
                "lemma": ann["lemma"],
                "pos": ann["pos"],
                "frequency": ann["frequency"],
                "length": ann["length"],
                "target_glove": ann["target_glove"],
                "context_glove": ann["context_glove"],
                "fixation_pattern": fixation,
                "fixation_count": float(fixation.sum()),
                "n_recordings": len(occurrences),
                "embeddings": embeddings,
            }
        )
    return items


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - np.dot(a, b) / denom)


def build_pair_table(items: list[dict]) -> tuple[PairTable, dict]:
    by_slot: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for item in items:
        by_slot[(item["t"], item["T"])].append(item)
    x_rows = []
    y_rows: dict[str, list[float]] = defaultdict(list)
    text_a, text_b, slots, slot_weights = [], [], [], []
    histogram: Counter[int] = Counter()
    swap_names = sorted(
        name for name in items[0]["embeddings"] if name.startswith("swap_")
    )
    output_names = [
        "clean",
        "swap_mean",
        "within_word_time",
        "electrode_perm",
        "zero_eeg",
    ]
    for slot, group in sorted(by_slot.items()):
        k = len(group)
        if k < 2:
            continue
        histogram[k] += 1
        n_pairs = k * (k - 1) // 2
        for i in range(k):
            for j in range(i + 1, k):
                left, right = group[i], group[j]
                x_rows.append(
                    [
                        cosine_distance(left["target_glove"], right["target_glove"]),
                        cosine_distance(left["context_glove"], right["context_glove"]),
                        float(left["pos"] != right["pos"]),
                        float(left["lemma"] != right["lemma"]),
                        abs(float(left["frequency"]) - float(right["frequency"])),
                        abs(float(left["length"]) - float(right["length"])),
                        cosine_distance(
                            left["fixation_pattern"], right["fixation_pattern"]
                        ),
                        abs(
                            float(left["fixation_count"])
                            - float(right["fixation_count"])
                        ),
                    ]
                )
                y_rows["clean"].append(
                    cosine_distance(
                        left["embeddings"]["clean"], right["embeddings"]["clean"]
                    )
                )
                swap_dist = [
                    cosine_distance(
                        left["embeddings"][name], right["embeddings"][name]
                    )
                    for name in swap_names
                ]
                y_rows["swap_mean"].append(float(np.mean(swap_dist)))
                for name in ("within_word_time", "electrode_perm", "zero_eeg"):
                    y_rows[name].append(
                        cosine_distance(
                            left["embeddings"][name], right["embeddings"][name]
                        )
                    )
                text_a.append(left["text"])
                text_b.append(right["text"])
                slots.append(f"{slot[0]},{slot[1]}")
                slot_weights.append(1.0 / n_pairs)
    table = PairTable(
        x=np.asarray(x_rows, dtype=np.float64),
        y={name: np.asarray(y_rows[name], dtype=np.float64) for name in output_names},
        text_a=np.asarray(text_a, dtype=object),
        text_b=np.asarray(text_b, dtype=object),
        slots=np.asarray(slots, dtype=object),
        slot_weight=np.asarray(slot_weights, dtype=np.float64),
        pair_weight=np.ones(len(x_rows), dtype=np.float64),
    )
    return table, {
        "n_items": len(items),
        "n_unique_texts": len({item["text"] for item in items}),
        "n_slots_total": len(by_slot),
        "n_slots_analyzed": int(sum(histogram.values())),
        "n_pairs": len(x_rows),
        "slot_size_histogram": {str(k): v for k, v in sorted(histogram.items())},
    }


def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * x) / np.sum(w))


def transform_design(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    xr = np.column_stack([rankdata(x[:, col], method="average") for col in range(x.shape[1])])
    yr = rankdata(y, method="average").astype(np.float64)
    for col in range(xr.shape[1]):
        mean = weighted_mean(xr[:, col], weights)
        sd = math.sqrt(weighted_mean((xr[:, col] - mean) ** 2, weights))
        xr[:, col] = (xr[:, col] - mean) / max(sd, 1e-12)
    y_mean = weighted_mean(yr, weights)
    y_sd = math.sqrt(weighted_mean((yr - y_mean) ** 2, weights))
    yr = (yr - y_mean) / max(y_sd, 1e-12)
    return xr, yr


def weighted_fit(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    columns: list[int] | None = None,
) -> dict:
    if columns is None:
        columns = list(range(x.shape[1]))
    design = np.column_stack([np.ones(x.shape[0]), x[:, columns]])
    root_w = np.sqrt(np.maximum(weights, 0.0))
    coef, *_ = np.linalg.lstsq(design * root_w[:, None], y * root_w, rcond=None)
    pred = design @ coef
    y_mean = weighted_mean(y, weights)
    sse = float(np.sum(weights * (y - pred) ** 2))
    sst = float(np.sum(weights * (y - y_mean) ** 2))
    r2 = 1.0 - sse / max(sst, 1e-12)
    n, p = x.shape[0], len(columns)
    adjusted = 1.0 - (1.0 - r2) * (n - 1) / max(n - p - 1, 1)
    full_beta = np.full(x.shape[1], np.nan, dtype=np.float64)
    full_beta[columns] = coef[1:]
    return {
        "intercept": float(coef[0]),
        "beta": full_beta,
        "r2": float(r2),
        "adjusted_r2": float(adjusted),
        "prediction": pred,
    }


def regression_summary(
    table: PairTable,
    y: np.ndarray,
    base_weights: np.ndarray,
    *,
    n_folds: int,
    seed: int,
) -> dict:
    x, target = transform_design(table.x, y, base_weights)
    full = weighted_fit(x, target, base_weights)
    structure_cols = [PREDICTORS.index(name) for name in STRUCTURAL]
    structure = weighted_fit(x, target, base_weights, structure_cols)
    drop_one = {}
    for col, name in enumerate(PREDICTORS):
        reduced = weighted_fit(
            x,
            target,
            base_weights,
            [i for i in range(len(PREDICTORS)) if i != col],
        )
        drop_one[name] = float(full["r2"] - reduced["r2"])
    single = {}
    for col, name in enumerate(PREDICTORS):
        single[name] = float(
            weighted_fit(x, target, base_weights, [col])["r2"]
        )
    active = np.std(x, axis=0) > 1e-12
    corr = np.full((len(PREDICTORS), len(PREDICTORS)), np.nan)
    vif = np.full(len(PREDICTORS), np.nan)
    condition = float("nan")
    if int(active.sum()) >= 2:
        active_corr = np.corrcoef(x[:, active], rowvar=False)
        corr[np.ix_(active, active)] = active_corr
        try:
            vif[active] = np.diag(np.linalg.pinv(active_corr))
            condition = float(np.linalg.cond(active_corr))
        except np.linalg.LinAlgError:
            pass
    cv = grouped_cross_validated_r2(
        table.x,
        y,
        base_weights,
        table.text_a,
        table.text_b,
        n_folds,
        seed,
    )
    return {
        "beta": {name: float(full["beta"][i]) for i, name in enumerate(PREDICTORS)},
        "r2": full["r2"],
        "adjusted_r2": full["adjusted_r2"],
        "structure_only_r2": structure["r2"],
        "linguistic_over_structure_delta_r2": float(full["r2"] - structure["r2"]),
        "drop_one_delta_r2": drop_one,
        "single_predictor_r2": single,
        "cross_validated_r2": cv,
        "predictor_correlation": corr.tolist(),
        "vif": {name: float(vif[i]) for i, name in enumerate(PREDICTORS)},
        "condition_number": condition,
        "zero_variance_predictors": [
            name for i, name in enumerate(PREDICTORS) if not active[i]
        ],
    }


def stable_fold(text: str, n_folds: int, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % n_folds


def empirical_train_test_transform(
    train_values: np.ndarray,
    test_values: np.ndarray,
    train_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank/standardize using training values only, then map held-out values."""
    train_values = np.asarray(train_values, dtype=np.float64)
    test_values = np.asarray(test_values, dtype=np.float64)
    if train_values.ndim == 1:
        train_values = train_values[:, None]
        test_values = test_values[:, None]
        squeeze = True
    else:
        squeeze = False
    train_out = np.empty_like(train_values)
    test_out = np.empty_like(test_values)
    for col in range(train_values.shape[1]):
        source = train_values[:, col]
        train_rank = rankdata(source, method="average")
        ordered = np.sort(source)
        left = np.searchsorted(ordered, test_values[:, col], side="left")
        right = np.searchsorted(ordered, test_values[:, col], side="right")
        test_rank = 0.5 * (left + right + 1.0)
        mean = weighted_mean(train_rank, train_weights)
        sd = math.sqrt(
            weighted_mean((train_rank - mean) ** 2, train_weights)
        )
        train_out[:, col] = (train_rank - mean) / max(sd, 1e-12)
        test_out[:, col] = (test_rank - mean) / max(sd, 1e-12)
    if squeeze:
        return train_out[:, 0], test_out[:, 0]
    return train_out, test_out


def grouped_cross_validated_r2(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    text_a: np.ndarray,
    text_b: np.ndarray,
    n_folds: int,
    seed: int,
) -> dict:
    fold_by_text = {
        text: stable_fold(str(text), n_folds, seed)
        for text in set(text_a.tolist()) | set(text_b.tolist())
    }
    sse = 0.0
    sst = 0.0
    n_test = 0
    fold_rows = []
    for fold in range(n_folds):
        train = np.asarray(
            [
                fold_by_text[a] != fold and fold_by_text[b] != fold
                for a, b in zip(text_a, text_b, strict=True)
            ]
        )
        test = np.asarray(
            [
                fold_by_text[a] == fold and fold_by_text[b] == fold
                for a, b in zip(text_a, text_b, strict=True)
            ]
        )
        mixed = ~(train | test)
        train_texts = {
            str(text)
            for text, assigned in fold_by_text.items()
            if assigned != fold
        }
        test_texts = {
            str(text)
            for text, assigned in fold_by_text.items()
            if assigned == fold
        }
        if train_texts & test_texts:
            raise AssertionError("Cross-validation item leakage")
        if train.sum() <= x.shape[1] + 1 or test.sum() == 0:
            continue
        x_train, x_test = empirical_train_test_transform(
            x[train], x[test], weights[train]
        )
        y_train, y_test = empirical_train_test_transform(
            y[train], y[test], weights[train]
        )
        fit = weighted_fit(x_train, y_train, weights[train])
        design_test = np.column_stack([np.ones(test.sum()), x_test])
        coef = np.r_[fit["intercept"], [fit["beta"][i] for i in range(x.shape[1])]]
        pred = design_test @ coef
        baseline = weighted_mean(y_train, weights[train])
        fold_sse = float(np.sum(weights[test] * (y_test - pred) ** 2))
        fold_sst = float(np.sum(weights[test] * (y_test - baseline) ** 2))
        sse += fold_sse
        sst += fold_sst
        n_test += int(test.sum())
        fold_rows.append(
            {
                "fold": fold,
                "n_train_pairs": int(train.sum()),
                "n_test_pairs": int(test.sum()),
                "n_mixed_pairs_excluded": int(mixed.sum()),
                "n_train_texts": len(train_texts),
                "n_test_texts": len(test_texts),
                "r2": 1.0 - fold_sse / max(fold_sst, 1e-12),
            }
        )
    return {
        "r2": float(1.0 - sse / max(sst, 1e-12)) if n_test else float("nan"),
        "n_test_pairs": n_test,
        "folds": fold_rows,
    }


def fit_all_dependents(
    table: PairTable,
    weights: np.ndarray,
    *,
    n_folds: int,
    seed: int,
) -> dict[str, dict]:
    return {
        name: regression_summary(
            table, y, weights, n_folds=n_folds, seed=seed
        )
        for name, y in table.y.items()
    }


def bootstrap_inference(
    table: PairTable,
    observed: dict[str, dict],
    base_weights: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict:
    texts = sorted(set(table.text_a.tolist()) | set(table.text_b.tolist()))
    index = {text: i for i, text in enumerate(texts)}
    ia = np.asarray([index[x] for x in table.text_a], dtype=np.int64)
    ib = np.asarray([index[x] for x in table.text_b], dtype=np.int64)
    rng = np.random.default_rng(seed)
    metrics = ["linguistic_over_structure_delta_r2"]
    samples = {
        dep: {
            "beta": {name: [] for name in PREDICTORS},
            "drop_one_delta_r2": {name: [] for name in PREDICTORS},
            **{metric: [] for metric in metrics},
        }
        for dep in table.y
    }
    for _ in tqdm(range(n_boot), desc="text bootstrap", leave=False):
        counts = rng.multinomial(len(texts), np.full(len(texts), 1.0 / len(texts)))
        weights = base_weights * counts[ia] * counts[ib]
        keep = weights > 0
        if int(keep.sum()) <= len(PREDICTORS) + 2:
            continue
        for dep, y in table.y.items():
            x_t, y_t = transform_design(table.x[keep], y[keep], weights[keep])
            full = weighted_fit(x_t, y_t, weights[keep])
            struct_cols = [PREDICTORS.index(name) for name in STRUCTURAL]
            struct = weighted_fit(x_t, y_t, weights[keep], struct_cols)
            samples[dep]["linguistic_over_structure_delta_r2"].append(
                full["r2"] - struct["r2"]
            )
            for col, name in enumerate(PREDICTORS):
                samples[dep]["beta"][name].append(full["beta"][col])
                reduced = weighted_fit(
                    x_t,
                    y_t,
                    weights[keep],
                    [i for i in range(len(PREDICTORS)) if i != col],
                )
                samples[dep]["drop_one_delta_r2"][name].append(
                    full["r2"] - reduced["r2"]
                )
    return summarize_bootstrap(samples, observed)


def quantiles(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    return [
        float(np.quantile(arr, 0.025)),
        float(np.quantile(arr, 0.50)),
        float(np.quantile(arr, 0.975)),
    ]


def summarize_bootstrap(samples: dict, observed: dict) -> dict:
    out = {}
    for dep, dep_samples in samples.items():
        out[dep] = {
            "n_boot": len(dep_samples["linguistic_over_structure_delta_r2"]),
            "linguistic_over_structure_delta_r2_ci": quantiles(
                dep_samples["linguistic_over_structure_delta_r2"]
            ),
            "beta_ci": {
                name: quantiles(dep_samples["beta"][name]) for name in PREDICTORS
            },
            "drop_one_delta_r2_ci": {
                name: quantiles(dep_samples["drop_one_delta_r2"][name])
                for name in PREDICTORS
            },
        }
    for control in ("swap_mean", "within_word_time", "electrode_perm", "zero_eeg"):
        out[f"clean_minus_{control}"] = {
            "beta_ci": {},
            "drop_one_delta_r2_ci": {},
        }
        for name in PREDICTORS:
            clean = np.asarray(samples["clean"]["beta"][name])
            other = np.asarray(samples[control]["beta"][name])
            out[f"clean_minus_{control}"]["beta_ci"][name] = quantiles(
                (clean - other).tolist()
            )
            clean_d = np.asarray(samples["clean"]["drop_one_delta_r2"][name])
            other_d = np.asarray(samples[control]["drop_one_delta_r2"][name])
            out[f"clean_minus_{control}"]["drop_one_delta_r2_ci"][name] = quantiles(
                (clean_d - other_d).tolist()
            )
        clean_l = np.asarray(
            samples["clean"]["linguistic_over_structure_delta_r2"]
        )
        other_l = np.asarray(
            samples[control]["linguistic_over_structure_delta_r2"]
        )
        out[f"clean_minus_{control}"][
            "linguistic_over_structure_delta_r2_ci"
        ] = quantiles((clean_l - other_l).tolist())
    return out


def induced_permutation_indices(
    items: list[dict], rng: np.random.Generator
) -> dict[tuple[int, int], np.ndarray]:
    priority = {
        text: rng.random() for text in sorted({item["text"] for item in items})
    }
    by_slot: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for item in items:
        by_slot[(item["t"], item["T"])].append(item)
    return {
        slot: np.argsort([priority[item["text"]] for item in group])
        for slot, group in sorted(by_slot.items())
        if len(group) >= 2
    }


def permuted_dependents(
    items: list[dict],
    permutations: dict[tuple[int, int], np.ndarray],
) -> dict[str, np.ndarray]:
    by_slot: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for item in items:
        by_slot[(item["t"], item["T"])].append(item)
    out: dict[str, list[float]] = defaultdict(list)
    swap_names = sorted(
        name for name in items[0]["embeddings"] if name.startswith("swap_")
    )
    for slot, group in sorted(by_slot.items()):
        if len(group) < 2:
            continue
        perm = permutations[slot]
        assigned = [group[int(i)] for i in perm]
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                left, right = assigned[i], assigned[j]
                out["clean"].append(
                    cosine_distance(
                        left["embeddings"]["clean"], right["embeddings"]["clean"]
                    )
                )
                out["swap_mean"].append(
                    float(
                        np.mean(
                            [
                                cosine_distance(
                                    left["embeddings"][name],
                                    right["embeddings"][name],
                                )
                                for name in swap_names
                            ]
                        )
                    )
                )
                for name in ("within_word_time", "electrode_perm", "zero_eeg"):
                    out[name].append(
                        cosine_distance(
                            left["embeddings"][name], right["embeddings"][name]
                        )
                    )
    return {name: np.asarray(values) for name, values in out.items()}


def permutation_inference(
    table: PairTable,
    items: list[dict],
    observed: dict[str, dict],
    weights: np.ndarray,
    *,
    n_perm: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    null = {
        dep: {
            "beta": {name: [] for name in PREDICTORS},
            "linguistic_over_structure_delta_r2": [],
        }
        for dep in table.y
    }
    for _ in tqdm(range(n_perm), desc="text permutation", leave=False):
        y_perm = permuted_dependents(items, induced_permutation_indices(items, rng))
        for dep, y in y_perm.items():
            x_t, y_t = transform_design(table.x, y, weights)
            full = weighted_fit(x_t, y_t, weights)
            struct_cols = [PREDICTORS.index(name) for name in STRUCTURAL]
            struct = weighted_fit(x_t, y_t, weights, struct_cols)
            null[dep]["linguistic_over_structure_delta_r2"].append(
                full["r2"] - struct["r2"]
            )
            for col, name in enumerate(PREDICTORS):
                null[dep]["beta"][name].append(full["beta"][col])
    out = {}
    for dep in table.y:
        out[dep] = {
            "n_permutations": n_perm,
            "beta_p_two_sided": {},
            "linguistic_over_structure_p": one_sided_p(
                observed[dep]["linguistic_over_structure_delta_r2"],
                null[dep]["linguistic_over_structure_delta_r2"],
            ),
        }
        for name in PREDICTORS:
            out[dep]["beta_p_two_sided"][name] = two_sided_p(
                observed[dep]["beta"][name], null[dep]["beta"][name]
            )
        out[dep]["beta_p_fdr_bh"] = fdr_bh(
            out[dep]["beta_p_two_sided"]
        )
    for control in ("swap_mean", "within_word_time", "electrode_perm", "zero_eeg"):
        out[f"clean_minus_{control}"] = {
            "beta_p_two_sided": {},
            "linguistic_over_structure_p": one_sided_p(
                observed["clean"]["linguistic_over_structure_delta_r2"]
                - observed[control]["linguistic_over_structure_delta_r2"],
                (
                    np.asarray(null["clean"]["linguistic_over_structure_delta_r2"])
                    - np.asarray(null[control]["linguistic_over_structure_delta_r2"])
                ).tolist(),
            ),
        }
        for name in PREDICTORS:
            obs = observed["clean"]["beta"][name] - observed[control]["beta"][name]
            null_delta = (
                np.asarray(null["clean"]["beta"][name])
                - np.asarray(null[control]["beta"][name])
            )
            out[f"clean_minus_{control}"]["beta_p_two_sided"][name] = two_sided_p(
                obs, null_delta.tolist()
            )
        out[f"clean_minus_{control}"]["beta_p_fdr_bh"] = fdr_bh(
            out[f"clean_minus_{control}"]["beta_p_two_sided"]
        )
    return out


def one_sided_p(observed: float, null: list[float]) -> float:
    arr = np.asarray(null, dtype=np.float64)
    return float((1 + np.sum(arr >= observed)) / (arr.size + 1))


def two_sided_p(observed: float, null: list[float]) -> float:
    arr = np.asarray(null, dtype=np.float64)
    null_mean = float(np.mean(arr))
    centered = arr - null_mean
    observed_centered = float(observed) - null_mean
    return float(
        (1 + np.sum(np.abs(centered) >= abs(observed_centered))) / (arr.size + 1)
    )


def fdr_bh(pvalues: dict[str, float]) -> dict[str, float]:
    names = list(pvalues)
    values = np.asarray([pvalues[name] for name in names])
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 1.0
    for rank_i in range(len(values) - 1, -1, -1):
        original_i = order[rank_i]
        candidate = values[original_i] * len(values) / (rank_i + 1)
        running = min(running, candidate)
        adjusted[original_i] = min(1.0, running)
    return {name: float(adjusted[i]) for i, name in enumerate(names)}


def control_differences(results: dict[str, dict]) -> dict:
    out = {}
    for control in ("swap_mean", "within_word_time", "electrode_perm", "zero_eeg"):
        out[f"clean_minus_{control}"] = {
            "beta": {
                name: results["clean"]["beta"][name] - results[control]["beta"][name]
                for name in PREDICTORS
            },
            "drop_one_delta_r2": {
                name: (
                    results["clean"]["drop_one_delta_r2"][name]
                    - results[control]["drop_one_delta_r2"][name]
                )
                for name in PREDICTORS
            },
            "linguistic_over_structure_delta_r2": (
                results["clean"]["linguistic_over_structure_delta_r2"]
                - results[control]["linguistic_over_structure_delta_r2"]
            ),
        }
    return out


def write_coefficients(path: Path, split_results: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "split",
                "weighting",
                "dependent",
                "predictor",
                "beta",
                "drop_one_delta_r2",
                "beta_p_fdr_bh",
            ],
        )
        writer.writeheader()
        for split, block in split_results.items():
            for weighting in ("slot_balanced", "pair_weighted"):
                for dep, result in block[weighting]["models"].items():
                    for predictor in PREDICTORS:
                        writer.writerow(
                            {
                                "split": split,
                                "weighting": weighting,
                                "dependent": dep,
                                "predictor": predictor,
                                "beta": result["beta"][predictor],
                                "drop_one_delta_r2": result[
                                    "drop_one_delta_r2"
                                ][predictor],
                                "beta_p_fdr_bh": (
                                    block[weighting]
                                    .get("permutation", {})
                                    .get(dep, {})
                                    .get("beta_p_fdr_bh", {})
                                    .get(predictor)
                                ),
                            }
                        )


def analyze_split(
    split_name: str,
    records,
    model: WordTemporalEncoder,
    zero_model: WordTemporalEncoder,
    annotations: dict,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    dataset = FirstPassEegDataset(records, preload=False)
    clean_records, token_rows, swap_meta = encode_controls(
        model,
        zero_model,
        dataset,
        device,
        args.eval_batch_size,
        seed=args.seed,
        n_swap=args.n_swap,
    )
    items = build_macro_items(clean_records, token_rows, annotations)
    table, counts = build_pair_table(items)
    if table.x.shape[0] <= len(PREDICTORS) + 2:
        raise RuntimeError(f"{split_name}: insufficient within-slot pairs")
    out = {"counts": counts, "swap": swap_meta}
    for weighting, weights in (
        ("slot_balanced", table.slot_weight),
        ("pair_weighted", table.pair_weight),
    ):
        models = fit_all_dependents(
            table, weights, n_folds=args.n_folds, seed=args.seed
        )
        block = {
            "models": models,
            "clean_minus_controls": control_differences(models),
        }
        if weighting == "slot_balanced":
            block["bootstrap"] = bootstrap_inference(
                table,
                models,
                weights,
                n_boot=args.n_bootstrap,
                seed=args.seed + 101,
            )
            block["permutation"] = permutation_inference(
                table,
                items,
                models,
                weights,
                n_perm=args.n_permutations,
                seed=args.seed + 202,
            )
        out[weighting] = block
    print(
        f"{split_name}: texts={counts['n_unique_texts']} "
        f"items={counts['n_items']} slots={counts['n_slots_analyzed']} "
        f"pairs={counts['n_pairs']}"
    )
    for dep, result in out["slot_balanced"]["models"].items():
        print(
            f"  {dep}: R2={result['r2']:.4f} "
            f"ling|structure ΔR2={result['linguistic_over_structure_delta_r2']:.4f} "
            f"CV R2={result['cross_validated_r2']['r2']:.4f}"
        )
    return out


def assert_disjoint_text_splits(train_records, val_records, test_records) -> None:
    groups = [
        {record.text for record in train_records},
        {record.text for record in val_records},
        {record.text for record in test_records},
    ]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise RuntimeError("Unique sentence text appears in more than one split")


def main() -> None:
    args = parse_args()
    if args.report_dir.resolve() in {
        Path("../reports/clip_word_temporal").resolve(),
        Path("../reports/clip_word_temporal_cond_tT").resolve(),
    }:
        raise SystemExit("mrRSA must write to an isolated report subdirectory")
    for path in (args.checkpoint, args.zero_checkpoint):
        if not path.is_file():
            raise SystemExit(f"Missing checkpoint: {path}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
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
                str(x) for x in payload["all_word_texts"].tolist()
            ]
    train_freq, default_freq = training_frequency(train_records)
    annotations, coverage = linguistic_annotations(
        texts_to_words,
        train_freq,
        default_freq,
        device,
        semantic_space=args.semantic_space,
        fasttext_model=args.fasttext_model,
    )
    model, payload = load_model(args.checkpoint, device)
    zero_model, zero_payload = load_model(
        args.zero_checkpoint, device, require_zero=True
    )
    if payload.get("loss") != "cond_tT" or zero_payload.get("loss") != "cond_tT":
        raise RuntimeError("Both checkpoints must use cond_tT")
    results = {
        "val": analyze_split(
            "val", val_records, model, zero_model, annotations, device, args
        ),
        "test": analyze_split(
            "test", test_records, model, zero_model, annotations, device, args
        ),
    }
    summary = {
        "analysis": "word-level exact-(t,T) multiple-regression RSA",
        "checkpoint": str(args.checkpoint.resolve()),
        "zero_checkpoint": str(args.zero_checkpoint.resolve()),
        "dependent": "cosine distance of subject-averaged 768-d model outputs",
        "item": "unique (text,t,T), model output averaged across recordings/subjects",
        "pair_rule": "pairs only within exact textual (t,T)",
        "predictors": list(PREDICTORS),
        "linguistic_predictors": list(LINGUISTIC),
        "structural_nuisances": list(STRUCTURAL),
        "primary_weighting": "equal total weight per (t,T) slot",
        "inference_unit": "unique sentence text",
        "semantic_space": args.semantic_space,
        "n_bootstrap": args.n_bootstrap,
        "n_permutations": args.n_permutations,
        "n_swap": args.n_swap,
        "coverage": coverage,
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "results": results,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    output_json = args.report_dir / "results.json"
    output_json.write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    write_coefficients(args.report_dir / "coefficients.csv", results)
    print(f"Wrote {output_json}")


if __name__ == "__main__":
    main()
