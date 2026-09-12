#!/usr/bin/env python3
"""Fixed-EEGNet generalization for conditional word-temporal InfoNCE.

Subcommands:
  preflight   Build auditable held-text, cross-dataset, and LOSO manifests.
  run         Train full/position-only heads and evaluate one protocol.
  aggregate   Aggregate completed LOSO folds with subject/text blocking.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from bert_word_encoder import encode_bert_word_bank
from clip_loss import conditional_tt_infonce
from dual_head_clip import GroupedTextBatchSampler
from eeg_input_controls import (
    build_swap_donors,
    chance_normalized_score,
    clustered_binary_inference,
    clustered_paired_delta_inference,
)
from evaluate_clip_word_temporal_controls import (
    decode_record_tokens,
    encode_pooled_records,
    swapped_records,
)
from evaluate_word_temporal_mrrsa import (
    assert_record_alignment,
    encode_pooled_records_transformed,
    make_raw_corrupt,
)
from global_text_split import (
    DATASET_ZUCO1,
    DATASET_ZUCO2,
    Recording,
    build_global_split,
)
from train_clip_word_temporal import (
    build_cond_tt_galleries,
    collect_unique_word_lists,
)
from word_temporal_encoder import (
    FirstPassEegDataset,
    WordTemporalEncoder,
    collate_first_pass_batch,
)


DATASETS = (DATASET_ZUCO1, DATASET_ZUCO2)
NORMALIZATIONS = ("strict", "adapted")
DEFAULT_REPORT_ROOT = Path(
    "../reports/clip_word_temporal_cond_tT/generalization"
)
DEFAULT_CHECKPOINT_ROOT = Path(
    "../checkpoints/clip_word_temporal_cond_tT_generalization"
)


@dataclass(frozen=True)
class Protocol:
    protocol_id: str
    kind: str
    source_dataset: str | None
    target_dataset: str | None
    heldout_subject: str | None
    train_indices: tuple[int, ...]
    val_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    calibration_indices: tuple[int, ...]


def split_records_and_meta(args) -> tuple[list[Recording], dict]:
    return build_global_split(
        args.cache_zuco1,
        args.cache_zuco2,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )


def _indices(
    records: list[Recording],
    *,
    dataset: str | None = None,
    split: str | None = None,
    subject: str | None = None,
    exclude_subject: str | None = None,
) -> tuple[int, ...]:
    output = []
    for index, record in enumerate(records):
        if dataset is not None and record.dataset != dataset:
            continue
        if split is not None and record.split != split:
            continue
        if subject is not None and record.subject_id.upper() != subject.upper():
            continue
        if (
            exclude_subject is not None
            and record.subject_id.upper() == exclude_subject.upper()
        ):
            continue
        output.append(index)
    return tuple(output)


def build_protocols(records: list[Recording]) -> dict[str, Protocol]:
    protocols: dict[str, Protocol] = {}
    protocols["heldout_combined"] = Protocol(
        protocol_id="heldout_combined",
        kind="heldout_text",
        source_dataset=None,
        target_dataset=None,
        heldout_subject=None,
        train_indices=_indices(records, split="train"),
        val_indices=_indices(records, split="val"),
        test_indices=_indices(records, split="test"),
        calibration_indices=(),
    )
    for source, target in (
        (DATASET_ZUCO1, DATASET_ZUCO2),
        (DATASET_ZUCO2, DATASET_ZUCO1),
    ):
        protocol_id = f"cross_{source}_to_{target}"
        protocols[protocol_id] = Protocol(
            protocol_id=protocol_id,
            kind="cross_dataset",
            source_dataset=source,
            target_dataset=target,
            heldout_subject=None,
            train_indices=_indices(records, dataset=source, split="train"),
            val_indices=_indices(records, dataset=source, split="val"),
            test_indices=_indices(records, dataset=target, split="test"),
            calibration_indices=_indices(
                records, dataset=target, split="train"
            ),
        )
    for dataset in DATASETS:
        subjects = sorted(
            {
                record.subject_id.upper()
                for record in records
                if record.dataset == dataset
            }
        )
        for subject in subjects:
            protocol_id = f"loso_{dataset}_{subject.lower()}"
            protocols[protocol_id] = Protocol(
                protocol_id=protocol_id,
                kind="loso",
                source_dataset=dataset,
                target_dataset=dataset,
                heldout_subject=subject,
                train_indices=_indices(
                    records,
                    dataset=dataset,
                    split="train",
                    exclude_subject=subject,
                ),
                val_indices=_indices(
                    records,
                    dataset=dataset,
                    split="val",
                    exclude_subject=subject,
                ),
                test_indices=_indices(
                    records,
                    dataset=dataset,
                    split="test",
                    subject=subject,
                ),
                calibration_indices=_indices(
                    records,
                    dataset=dataset,
                    split="train",
                    subject=subject,
                ),
            )
    validate_protocols(records, protocols)
    return protocols


def records_at(
    records: list[Recording], indices: Iterable[int]
) -> list[Recording]:
    return [records[int(index)] for index in indices]


def validate_protocols(
    records: list[Recording], protocols: dict[str, Protocol]
) -> None:
    for protocol in protocols.values():
        train = records_at(records, protocol.train_indices)
        val = records_at(records, protocol.val_indices)
        test = records_at(records, protocol.test_indices)
        calibration = records_at(records, protocol.calibration_indices)
        train_texts = {record.text for record in train}
        val_texts = {record.text for record in val}
        test_texts = {record.text for record in test}
        if train_texts & val_texts or train_texts & test_texts:
            raise RuntimeError(
                f"{protocol.protocol_id}: train text leaked into evaluation"
            )
        if val_texts & test_texts:
            raise RuntimeError(
                f"{protocol.protocol_id}: validation/test text overlap"
            )
        if any(record.split != "train" for record in calibration):
            raise RuntimeError(
                f"{protocol.protocol_id}: calibration includes val/test text"
            )
        if protocol.kind == "cross_dataset":
            if any(
                record.dataset != protocol.source_dataset for record in train + val
            ):
                raise RuntimeError(
                    f"{protocol.protocol_id}: target dataset leaked into head fit"
                )
            if any(
                record.dataset != protocol.target_dataset for record in test
            ):
                raise RuntimeError(
                    f"{protocol.protocol_id}: wrong target dataset"
                )
        if protocol.kind == "loso":
            held = str(protocol.heldout_subject).upper()
            if any(record.subject_id.upper() == held for record in train + val):
                raise RuntimeError(
                    f"{protocol.protocol_id}: held subject leaked into head fit"
                )
            if any(record.subject_id.upper() != held for record in test):
                raise RuntimeError(
                    f"{protocol.protocol_id}: test contains non-held subject"
                )


def record_word_list(record: Recording) -> list[str]:
    with np.load(record.path, allow_pickle=False) as payload:
        return [str(value) for value in payload["all_word_texts"].tolist()]


def text_word_lists(
    records: list[Recording],
) -> dict[str, list[str]]:
    output: dict[str, list[str]] = {}
    for record in records:
        if record.text not in output:
            output[record.text] = record_word_list(record)
    return output


def slot_set(texts: Iterable[str], words: dict[str, list[str]]) -> set[tuple[int, int]]:
    output = set()
    for text in set(texts):
        sentence = words[text]
        output.update((position, len(sentence)) for position in range(len(sentence)))
    return output


def protocol_preflight(
    protocol: Protocol,
    records: list[Recording],
    words: dict[str, list[str]],
    union_test_texts: set[str],
) -> dict:
    train = records_at(records, protocol.train_indices)
    val = records_at(records, protocol.val_indices)
    test = records_at(records, protocol.test_indices)
    calibration = records_at(records, protocol.calibration_indices)
    train_texts = {record.text for record in train}
    test_texts = {record.text for record in test}
    train_slots = slot_set(train_texts, words)
    union_slots = slot_set(union_test_texts, words)
    target_slots = slot_set(test_texts, words)
    union_sizes: dict[tuple[int, int], int] = defaultdict(int)
    target_sizes: dict[tuple[int, int], int] = defaultdict(int)
    for text in union_test_texts:
        sentence = words[text]
        for position in range(len(sentence)):
            union_sizes[(position, len(sentence))] += 1
    for text in test_texts:
        sentence = words[text]
        for position in range(len(sentence)):
            target_sizes[(position, len(sentence))] += 1
    query_total = query_train_covered = union_non_singleton = 0
    target_non_singleton = 0
    for record in test:
        sentence = words[record.text]
        with np.load(record.path, allow_pickle=False) as payload:
            positions = np.unique(payload["word_indices"].astype(np.int64))
        for position in positions.tolist():
            if position < 0 or position >= len(sentence):
                continue
            slot = (int(position), len(sentence))
            query_total += 1
            query_train_covered += int(slot in train_slots)
            union_non_singleton += int(union_sizes[slot] >= 2)
            target_non_singleton += int(target_sizes[slot] >= 2)

    def describe(items: list[Recording]) -> dict:
        return {
            "n_recordings": len(items),
            "n_unique_texts": len({record.text for record in items}),
            "n_subjects": len({record.subject_id for record in items}),
            "datasets": sorted({record.dataset for record in items}),
        }

    union_k = [size for size in union_sizes.values() if size >= 2]
    target_k = [size for size in target_sizes.values() if size >= 2]
    return {
        "protocol": {
            key: value
            for key, value in asdict(protocol).items()
            if not key.endswith("_indices")
        },
        "train": describe(train),
        "val": describe(val),
        "test": describe(test),
        "calibration": describe(calibration),
        "text_disjoint": True,
        "n_train_slots": len(train_slots),
        "n_union_test_slots": len(union_slots),
        "n_target_test_slots": len(target_slots),
        "n_union_slots_seen_in_train": len(union_slots & train_slots),
        "n_target_slots_seen_in_train": len(target_slots & train_slots),
        "word_queries": {
            "n_total_observed": query_total,
            "train_slot_coverage": query_train_covered / max(query_total, 1),
            "union_gallery_non_singleton_rate": union_non_singleton
            / max(query_total, 1),
            "target_gallery_non_singleton_rate": target_non_singleton
            / max(query_total, 1),
        },
        "union_gallery_k": {
            "n_slots": len(union_k),
            "mean": float(np.mean(union_k)) if union_k else float("nan"),
            "median": float(np.median(union_k)) if union_k else float("nan"),
            "max": max(union_k, default=0),
        },
        "target_gallery_k": {
            "n_slots": len(target_k),
            "mean": float(np.mean(target_k)) if target_k else float("nan"),
            "median": float(np.median(target_k)) if target_k else float("nan"),
            "max": max(target_k, default=0),
        },
    }


def protocol_json(
    protocol: Protocol, records: list[Recording], preflight: dict
) -> dict:
    def rows(indices):
        return [
            {
                "global_index": int(index),
                "path": records[index].path,
                "subject": records[index].subject_id,
                "dataset": records[index].dataset,
                "text": records[index].text,
                "split": records[index].split,
            }
            for index in indices
        ]

    return {
        "protocol": {
            key: value
            for key, value in asdict(protocol).items()
            if not key.endswith("_indices")
        },
        "train": rows(protocol.train_indices),
        "val": rows(protocol.val_indices),
        "test": rows(protocol.test_indices),
        "calibration": rows(protocol.calibration_indices),
        "preflight": preflight,
    }


def run_preflight(args) -> None:
    records, split_meta = split_records_and_meta(args)
    protocols = build_protocols(records)
    words = text_word_lists(records)
    union_test_texts = {
        record.text for record in records if record.split == "test"
    }
    manifests = args.report_root / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for protocol_id, protocol in protocols.items():
        summary = protocol_preflight(
            protocol, records, words, union_test_texts
        )
        summaries[protocol_id] = summary
        (manifests / f"{protocol_id}.json").write_text(
            json.dumps(
                protocol_json(protocol, records, summary),
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
    output = {
        "analysis": "fixed-feature cond_tT generalization preflight",
        "strict_scope_caveat": (
            "EEGNet was pretrained on both datasets/all subjects; protocols "
            "hold out the conditional head only"
        ),
        "split": {
            key: value
            for key, value in split_meta.items()
            if key != "text_to_split"
        },
        "n_protocols": len(protocols),
        "protocol_ids": sorted(protocols),
        "summaries": summaries,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    path = args.report_root / "preflight.json"
    path.write_text(json.dumps(output, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {path}")


def make_feature_model(eegnet_init: Path, device: torch.device) -> WordTemporalEncoder:
    model = WordTemporalEncoder(
        embed_dim=128,
        d_model=256,
        dropout=0.1,
        per_trial_norm=True,
        subject_zscore=False,
        use_pos=True,
        use_transformer=True,
        zero_eeg_tokens=False,
    ).to(device)
    model.load_eegnet_probe(eegnet_init)
    model.freeze_eegnet()
    model.eval()
    return model


def raw_pooled_records(
    feature_model: WordTemporalEncoder,
    infos: list[Recording],
    device: torch.device,
    batch_size: int,
    *,
    transform=None,
) -> list[dict]:
    dataset = FirstPassEegDataset(infos, preload=False)
    if transform is None:
        return encode_pooled_records(
            feature_model, dataset, device, batch_size
        )
    return encode_pooled_records_transformed(
        feature_model, dataset, device, batch_size, transform
    )


def token_moments(
    records: list[dict],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    if not records:
        raise ValueError("Cannot fit normalization on empty records")
    total = torch.zeros(records[0]["pooled"].size(-1), dtype=torch.float64)
    square = torch.zeros_like(total)
    count = 0
    for record in records:
        tokens = record["pooled"].double()
        total += tokens.sum(dim=0)
        square += tokens.square().sum(dim=0)
        count += int(tokens.size(0))
    mean = total / max(count, 1)
    var = square / max(count, 1) - mean.square()
    return mean.float(), var.clamp_min(0).sqrt().clamp_min(1e-6).float(), count


def build_normalization_stats(
    source_train: list[dict],
    calibration: list[dict],
    *,
    policy: str,
    all_subjects: Iterable[tuple[str, str]],
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict]:
    if policy not in NORMALIZATIONS:
        raise ValueError(policy)
    global_mean, global_std, global_count = token_moments(source_train)
    subjects = sorted(
        {
            f"{str(dataset)}::{str(subject).upper()}"
            for dataset, subject in all_subjects
        }
    )
    if policy == "strict":
        stats = {
            subject: (global_mean.clone(), global_std.clone())
            for subject in subjects
        }
        return stats, {
            "policy": policy,
            "source_global_token_count": global_count,
            "n_subject_rows": len(stats),
            "target_calibration_token_count": 0,
            "uses_target_distribution": False,
        }
    by_subject: dict[str, list[dict]] = defaultdict(list)
    for record in source_train + calibration:
        by_subject[
            f"{record['dataset']}::{record['subject'].upper()}"
        ].append(record)
    stats = {}
    calibrated_tokens = 0
    calibration_subjects = {
        f"{record['dataset']}::{record['subject'].upper()}"
        for record in calibration
    }
    for subject in subjects:
        rows = by_subject.get(subject)
        if rows:
            mean, std, count = token_moments(rows)
            stats[subject] = (mean, std)
            if subject in calibration_subjects:
                calibrated_tokens += count
        else:
            stats[subject] = (global_mean.clone(), global_std.clone())
    return stats, {
        "policy": policy,
        "source_global_token_count": global_count,
        "n_subject_rows": len(stats),
        "target_calibration_token_count": calibrated_tokens,
        "n_target_calibration_subjects": len(calibration_subjects),
        "uses_target_distribution": bool(calibration),
        "calibration_is_unlabeled_train_text_only": True,
    }


def normalize_pooled_records(
    records: list[dict],
    stats: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> list[dict]:
    output = []
    for record in records:
        subject = f"{record['dataset']}::{record['subject'].upper()}"
        if subject not in stats:
            raise KeyError(f"Missing normalization row for {subject}")
        mean, std = stats[subject]
        row = dict(record)
        row["pooled"] = (record["pooled"] - mean) / std.clamp_min(1e-6)
        output.append(row)
    return output


def zero_pooled_records(records: list[dict]) -> list[dict]:
    output = []
    for record in records:
        row = dict(record)
        row["pooled"] = torch.zeros_like(record["pooled"])
        output.append(row)
    return output


def group_record_indices(records: list[dict]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if int(record["n_pooled"]) > 0:
            grouped[record["text"]].append(index)
    return grouped


def collate_pooled_records(records: list[dict]) -> dict:
    t_max = max(int(record["n_pooled"]) for record in records)
    dim = int(records[0]["pooled"].size(-1))
    pooled = torch.zeros(len(records), t_max, dim)
    positions = torch.zeros(len(records), t_max, dtype=torch.long)
    mask = torch.zeros(len(records), t_max, dtype=torch.bool)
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
        "all_word_texts": [record["all_word_texts"] for record in records],
    }


def fresh_head_model(
    *,
    zero_eeg: bool,
    device: torch.device,
) -> WordTemporalEncoder:
    model = WordTemporalEncoder(
        embed_dim=128,
        d_model=256,
        dropout=0.1,
        per_trial_norm=True,
        subject_zscore=False,
        use_pos=True,
        use_transformer=True,
        zero_eeg_tokens=zero_eeg,
        learned_blank=False,
    ).to(device)
    model.freeze_eegnet()
    return model


def pooled_conditional_loss(
    model: WordTemporalEncoder,
    batch: dict,
    galleries,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    pooled = batch["pooled"].to(device)
    positions = batch["positions"].to(device)
    mask = batch["mask"].to(device)
    if model.zero_eeg_tokens:
        pooled = torch.zeros_like(pooled)
    tokens = model.decode_from_pooled(pooled, positions, mask)
    groups: dict[tuple[int, int], list[tuple[torch.Tensor, str]]] = defaultdict(list)
    from bert_word_encoder import words_key

    for row, words in enumerate(batch["all_word_texts"]):
        text = words_key(words)
        total = len(words)
        for col in range(mask.size(1)):
            if not bool(mask[row, col]):
                continue
            position = int(positions[row, col].item())
            gallery = galleries.get((position, total))
            if gallery is None or text not in gallery.key_to_row:
                continue
            groups[(position, total)].append((tokens[row, col], text))
    if not groups:
        return tokens.sum() * 0.0, 0.0
    weighted = tokens.new_zeros(())
    correct = 0
    count = 0
    for slot, items in groups.items():
        gallery = galleries[slot]
        eeg = torch.stack([item[0] for item in items])
        labels = torch.tensor(
            [gallery.key_to_row[item[1]] for item in items],
            device=device,
            dtype=torch.long,
        )
        loss = conditional_tt_infonce(
            eeg, gallery.bert, labels, model.logit_scale
        )
        weighted = weighted + loss * eeg.size(0)
        correct += int((eeg @ gallery.bert.T).argmax(dim=1).eq(labels).sum())
        count += int(eeg.size(0))
    return weighted / max(count, 1), correct / max(count, 1)


def make_pooled_loader(
    records: list[dict],
    *,
    n_texts: int,
    n_views: int,
    seed: int,
) -> DataLoader:
    grouped = group_record_indices(records)
    usable_texts = sum(len(rows) >= n_views for rows in grouped.values())
    local_n_texts = min(int(n_texts), int(usable_texts))
    if local_n_texts < 2:
        raise ValueError("Protocol has fewer than two usable training texts")
    sampler = GroupedTextBatchSampler(
        grouped,
        n_texts=local_n_texts,
        n_views=n_views,
        seed=seed,
    )
    return DataLoader(
        records,
        batch_sampler=sampler,
        collate_fn=collate_pooled_records,
    )


@torch.no_grad()
def decode_records(
    model: WordTemporalEncoder,
    records: list[dict],
    device: torch.device,
    batch_size: int,
) -> list[torch.Tensor]:
    return decode_record_tokens(model, records, device, batch_size)


def fixed_gallery_from_texts(
    texts: Iterable[str],
    words: dict[str, list[str]],
    word_bank: dict[str, torch.Tensor],
) -> dict:
    vectors: dict[tuple[str, int], torch.Tensor] = {}
    by_slot: dict[tuple[int, int], list[tuple[str, int]]] = defaultdict(list)
    from bert_word_encoder import words_key

    for text in sorted(set(texts)):
        sentence = words[text]
        matrix = word_bank.get(words_key(sentence))
        if matrix is None:
            continue
        total = len(sentence)
        for position in range(min(total, int(matrix.size(0)))):
            vector = matrix[position].float().cpu()
            if float(vector.norm()) <= 0:
                continue
            key = (text, position)
            vectors[key] = vector
            by_slot[(position, total)].append(key)
    return {"vectors": vectors, "by_slot": dict(by_slot)}


def build_query_rows(
    records: list[dict],
    token_rows: list[torch.Tensor],
) -> list[dict]:
    output = []
    for record_i, (record, tokens) in enumerate(
        zip(records, token_rows, strict=True)
    ):
        for col, position in enumerate(record["positions"].tolist()):
            output.append(
                {
                    "record_i": record_i,
                    "subject": record["subject"].upper(),
                    "dataset": record["dataset"],
                    "text": record["text"],
                    "t": int(position),
                    "T": int(record["n_sentence_words"]),
                    "embedding": tokens[col],
                }
            )
    return output


def aggregate_query_rows(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["text"], row["t"], row["T"])].append(row)
    output = []
    for (text, position, total), group in sorted(grouped.items()):
        output.append(
            {
                "record_i": text,
                "subject": "macro",
                "dataset": group[0]["dataset"],
                "text": text,
                "t": position,
                "T": total,
                "embedding": F.normalize(
                    torch.stack([row["embedding"] for row in group])
                    .float()
                    .mean(dim=0),
                    p=2,
                    dim=-1,
                ),
            }
        )
    return output


def retrieval_table(rows: list[dict], gallery: dict) -> dict:
    hits, chance, ranks = [], [], []
    recordings, texts, subjects, keys = [], [], [], []
    for row in rows:
        key = (row["text"], row["t"])
        candidates = gallery["by_slot"].get((row["t"], row["T"]), [])
        if key not in candidates or len(candidates) < 2:
            continue
        matrix = torch.stack([gallery["vectors"][candidate] for candidate in candidates])
        label = candidates.index(key)
        order = torch.argsort(row["embedding"].float() @ matrix.T, descending=True)
        rank = int((order == label).nonzero(as_tuple=False)[0].item()) + 1
        hits.append(float(rank == 1))
        chance.append(1.0 / len(candidates))
        ranks.append(rank)
        recordings.append(row["record_i"])
        texts.append(row["text"])
        subjects.append(row["subject"])
        keys.append((row["record_i"], row["text"], row["t"], row["T"]))
    return {
        "hits": np.asarray(hits, dtype=np.float64),
        "chance": np.asarray(chance, dtype=np.float64),
        "ranks": np.asarray(ranks, dtype=np.float64),
        "reciprocal_ranks": 1.0 / np.asarray(ranks, dtype=np.float64),
        "recording_clusters": np.asarray(recordings, dtype=object),
        "text_clusters": np.asarray(texts, dtype=object),
        "subject_clusters": np.asarray(subjects, dtype=object),
        "keys": keys,
    }


def table_metrics(
    table: dict,
    *,
    cluster: str,
    n_boot: int,
    seed: int,
) -> dict:
    cluster_ids = table[f"{cluster}_clusters"]
    inference = clustered_binary_inference(
        table["hits"],
        table["chance"],
        cluster_ids,
        n_boot=n_boot,
        n_perm=n_boot,
        seed=seed,
    )
    inference["cluster"] = cluster
    n = int(table["hits"].size)
    r1 = float(table["hits"].mean()) if n else float("nan")
    chance = float(table["chance"].mean()) if n else float("nan")
    return {
        "n_queries": n,
        "n_clusters": int(np.unique(cluster_ids).size),
        "r1": r1,
        "chance_r1": chance,
        "s_norm": chance_normalized_score(r1, chance),
        "mrr": (
            float(np.mean(table["reciprocal_ranks"]))
            if table["reciprocal_ranks"].size
            else float("nan")
        ),
        "mean_k": (
            float(np.mean(1.0 / table["chance"]))
            if table["chance"].size
            else float("nan")
        ),
        "clustered": inference,
    }


def aligned_average_tables(tables: list[dict]) -> dict:
    if not tables:
        raise ValueError("No control tables")
    reference = tables[0]
    for table in tables[1:]:
        if table["keys"] != reference["keys"]:
            raise ValueError("Control maps have unaligned query keys")
    output = dict(reference)
    output["hits"] = np.stack([table["hits"] for table in tables]).mean(axis=0)
    output["ranks"] = np.stack([table["ranks"] for table in tables]).mean(axis=0)
    output["reciprocal_ranks"] = np.stack(
        [table["reciprocal_ranks"] for table in tables]
    ).mean(axis=0)
    return output


def evaluate_token_rows(
    records: list[dict],
    token_rows: list[torch.Tensor],
    galleries: dict[str, dict],
    *,
    n_boot: int,
    seed: int,
) -> tuple[dict, dict]:
    rows = build_query_rows(records, token_rows)
    macro_rows = aggregate_query_rows(rows)
    metrics, tables = {}, {}
    for gallery_name, gallery in galleries.items():
        recording_table = retrieval_table(rows, gallery)
        macro_table = retrieval_table(macro_rows, gallery)
        tables[f"{gallery_name}_recording_weighted"] = recording_table
        tables[f"{gallery_name}_unique_text_macro"] = macro_table
        metrics[f"{gallery_name}_recording_weighted"] = table_metrics(
            recording_table,
            cluster="recording",
            n_boot=n_boot,
            seed=seed,
        )
        metrics[f"{gallery_name}_unique_text_macro"] = table_metrics(
            macro_table,
            cluster="text",
            n_boot=n_boot,
            seed=seed + 1,
        )
    return metrics, tables


def validation_macro_r1(
    model: WordTemporalEncoder,
    records: list[dict],
    gallery: dict,
    device: torch.device,
    batch_size: int,
) -> float:
    eval_records = zero_pooled_records(records) if model.zero_eeg_tokens else records
    tokens = decode_records(model, eval_records, device, batch_size)
    rows = aggregate_query_rows(build_query_rows(records, tokens))
    table = retrieval_table(rows, gallery)
    return (
        float(table["hits"].mean())
        if table["hits"].size
        else -math.inf
    )


def train_head(
    train_records: list[dict],
    val_records: list[dict],
    train_galleries,
    val_gallery: dict,
    *,
    zero_eeg: bool,
    eegnet_state: dict[str, torch.Tensor],
    checkpoint: Path,
    device: torch.device,
    args,
) -> tuple[WordTemporalEncoder, dict]:
    model = fresh_head_model(zero_eeg=zero_eeg, device=device)
    model.eegnet.load_state_dict(eegnet_state)
    loader = make_pooled_loader(
        train_records,
        n_texts=args.n_texts,
        n_views=args.n_views,
        seed=args.seed,
    )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=args.lr, weight_decay=args.weight_decay
    )
    best, best_epoch = -math.inf, 0
    history = []
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, accuracies = [], []
        for batch in tqdm(
            loader,
            desc=f"{'pos' if zero_eeg else 'full'} epoch {epoch:02d}",
            leave=False,
        ):
            optimizer.zero_grad(set_to_none=True)
            loss, accuracy = pooled_conditional_loss(
                model, batch, train_galleries, device
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
            accuracies.append(float(accuracy))
        val_r1 = validation_macro_r1(
            model,
            val_records,
            val_gallery,
            device,
            args.eval_batch_size,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "train_top1": float(np.mean(accuracies)),
                "val_union_macro_r1": val_r1,
            }
        )
        print(
            f"{'pos' if zero_eeg else 'full'} epoch {epoch:02d}: "
            f"L={np.mean(losses):.4f} train={np.mean(accuracies):.3f} "
            f"val union macro R@1={val_r1:.4f}"
        )
        if val_r1 > best:
            best, best_epoch = val_r1, epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "zero_eeg_tokens": zero_eeg,
                    "epoch": epoch,
                    "val_union_macro_r1": val_r1,
                    "loss": "cond_tT",
                    "fixed_feature_generalization": True,
                },
                checkpoint,
            )
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, {
        "checkpoint": str(checkpoint.resolve()),
        "best_epoch": best_epoch,
        "best_val_union_macro_r1": best,
        "history": history,
    }


def randomly_permute_records(
    records: list[dict], *, seed: int
) -> list[dict]:
    rng = np.random.default_rng(seed)
    output = []
    for record in records:
        n = int(record["n_pooled"])
        order = rng.permutation(n)
        if n > 1 and np.array_equal(order, np.arange(n)):
            order = np.roll(order, 1)
        row = dict(record)
        row["pooled"] = record["pooled"][torch.as_tensor(order)].clone()
        output.append(row)
    return output


def structural_prototype_tokens(
    train_texts: set[str],
    test_records: list[dict],
    words: dict[str, list[str]],
    word_bank: dict[str, torch.Tensor],
) -> list[torch.Tensor]:
    from bert_word_encoder import words_key

    sums: dict[tuple[int, int], torch.Tensor] = {}
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for text in train_texts:
        sentence = words[text]
        matrix = word_bank.get(words_key(sentence))
        if matrix is None:
            continue
        for position in range(min(len(sentence), int(matrix.size(0)))):
            slot = (position, len(sentence))
            sums[slot] = sums.get(slot, torch.zeros_like(matrix[position])) + matrix[
                position
            ].cpu()
            counts[slot] += 1
    prototypes = {
        slot: F.normalize(total / counts[slot], p=2, dim=-1)
        for slot, total in sums.items()
    }
    output = []
    for record in test_records:
        rows = []
        for position in record["positions"].tolist():
            slot = (int(position), int(record["n_sentence_words"]))
            rows.append(
                prototypes.get(
                    slot,
                    torch.zeros(next(iter(word_bank.values())).size(-1)),
                )
            )
        output.append(torch.stack(rows) if rows else torch.empty(0, 768))
    return output


def paired_delta(
    clean: dict,
    control: dict,
    *,
    cluster: str,
    n_boot: int,
    seed: int,
) -> dict:
    if clean["keys"] != control["keys"]:
        raise ValueError("Paired control query keys are not aligned")
    inference = clustered_paired_delta_inference(
        clean["hits"],
        control["hits"],
        clean["chance"],
        clean[f"{cluster}_clusters"],
        n_boot=n_boot,
        n_perm=n_boot,
        seed=seed,
    )
    inference["cluster"] = cluster
    return inference


def control_summary(
    clean_tables: dict[str, dict],
    control_tables: dict[str, dict],
    *,
    n_boot: int,
    seed: int,
) -> dict:
    output = {}
    for name, clean in clean_tables.items():
        cluster = "text" if name.endswith("unique_text_macro") else "recording"
        output[name] = paired_delta(
            clean,
            control_tables[name],
            cluster=cluster,
            n_boot=n_boot,
            seed=seed,
        )
    return output


def serialize_table(table: dict) -> dict:
    return {
        "hits": table["hits"].tolist(),
        "chance": table["chance"].tolist(),
        "ranks": table["ranks"].tolist(),
        "reciprocal_ranks": table["reciprocal_ranks"].tolist(),
        "recording_clusters": table["recording_clusters"].tolist(),
        "text_clusters": table["text_clusters"].tolist(),
        "subject_clusters": table["subject_clusters"].tolist(),
        "keys": [list(key) for key in table["keys"]],
    }


def average_control_evaluation(
    model: WordTemporalEncoder,
    control_record_maps: list[list[dict]],
    galleries: dict[str, dict],
    device: torch.device,
    args,
    *,
    seed: int,
) -> tuple[dict, dict]:
    table_maps: list[dict[str, dict]] = []
    for records in control_record_maps:
        tokens = decode_records(model, records, device, args.eval_batch_size)
        _metrics, tables = evaluate_token_rows(
            records,
            tokens,
            galleries,
            n_boot=1,
            seed=seed,
        )
        table_maps.append(tables)
    mean_tables = {
        name: aligned_average_tables([tables[name] for tables in table_maps])
        for name in table_maps[0]
    }
    metrics = {}
    for name, table in mean_tables.items():
        cluster = "text" if name.endswith("unique_text_macro") else "recording"
        metrics[name] = table_metrics(
            table,
            cluster=cluster,
            n_boot=args.bootstrap_n,
            seed=seed,
        )
    return metrics, mean_tables


def run_protocol(args) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    records, split_meta = split_records_and_meta(args)
    protocols = build_protocols(records)
    if args.protocol not in protocols:
        raise ValueError(
            f"Unknown protocol {args.protocol!r}; choose from "
            f"{', '.join(sorted(protocols))}"
        )
    protocol = protocols[args.protocol]
    out_dir = args.report_root / protocol.protocol_id / args.normalization
    checkpoint_dir = (
        args.checkpoint_root / protocol.protocol_id / args.normalization
    )
    result_path = out_dir / "results.json"
    if result_path.exists() and not args.force:
        print(f"Already complete: {result_path}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    train_infos = records_at(records, protocol.train_indices)
    val_infos = records_at(records, protocol.val_indices)
    test_infos = records_at(records, protocol.test_indices)
    calibration_infos = records_at(records, protocol.calibration_indices)
    if not train_infos or not val_infos or not test_infos:
        raise RuntimeError(f"{protocol.protocol_id}: empty train/val/test partition")
    all_words = text_word_lists(records)
    all_word_lists = list(all_words.values())
    word_bank = encode_bert_word_bank(
        all_word_lists, device, batch_size=args.bert_batch_size
    )
    feature_model = make_feature_model(args.eegnet_init, device)
    print("Encoding frozen EEGNet features...")
    train_raw = raw_pooled_records(
        feature_model, train_infos, device, args.eval_batch_size
    )
    val_raw = raw_pooled_records(
        feature_model, val_infos, device, args.eval_batch_size
    )
    test_raw = raw_pooled_records(
        feature_model, test_infos, device, args.eval_batch_size
    )
    calibration_raw = (
        raw_pooled_records(
            feature_model,
            calibration_infos,
            device,
            args.eval_batch_size,
        )
        if calibration_infos
        else []
    )
    stats, normalization_audit = build_normalization_stats(
        train_raw,
        calibration_raw,
        policy=args.normalization,
        all_subjects={
            (record.dataset, record.subject_id) for record in records
        },
    )
    train_pooled = normalize_pooled_records(train_raw, stats)
    val_pooled = normalize_pooled_records(val_raw, stats)
    test_pooled = normalize_pooled_records(test_raw, stats)
    train_texts = {record.text for record in train_infos}
    val_texts = {record.text for record in val_infos}
    test_texts = {record.text for record in test_infos}
    union_test_texts = {
        record.text for record in records if record.split == "test"
    }
    train_galleries = build_cond_tt_galleries(
        [all_words[text] for text in sorted(train_texts)],
        word_bank,
        device,
    )
    val_gallery = fixed_gallery_from_texts(val_texts, all_words, word_bank)
    galleries = {
        "fixed_union": fixed_gallery_from_texts(
            union_test_texts, all_words, word_bank
        ),
        "target_present": fixed_gallery_from_texts(
            test_texts, all_words, word_bank
        ),
    }
    eegnet_state = {
        key: value.detach().cpu().clone()
        for key, value in feature_model.eegnet.state_dict().items()
    }
    full_model, full_training = train_head(
        train_pooled,
        val_pooled,
        train_galleries,
        val_gallery,
        zero_eeg=False,
        eegnet_state=eegnet_state,
        checkpoint=checkpoint_dir / "full.pt",
        device=device,
        args=args,
    )
    pos_model, pos_training = train_head(
        train_pooled,
        val_pooled,
        train_galleries,
        val_gallery,
        zero_eeg=True,
        eegnet_state=eegnet_state,
        checkpoint=checkpoint_dir / "pos_only.pt",
        device=device,
        args=args,
    )
    clean_tokens = decode_records(
        full_model, test_pooled, device, args.eval_batch_size
    )
    clean_metrics, clean_tables = evaluate_token_rows(
        test_pooled,
        clean_tokens,
        galleries,
        n_boot=args.bootstrap_n,
        seed=args.seed,
    )
    pos_tokens = decode_records(
        pos_model,
        zero_pooled_records(test_pooled),
        device,
        args.eval_batch_size,
    )
    pos_metrics, pos_tables = evaluate_token_rows(
        test_pooled,
        pos_tokens,
        galleries,
        n_boot=args.bootstrap_n,
        seed=args.seed + 10,
    )
    controls = {
        "pos_only": {
            "metrics": pos_metrics,
            "delta_from_clean": control_summary(
                clean_tables,
                pos_tables,
                n_boot=args.bootstrap_n,
                seed=args.seed + 10,
            ),
        }
    }
    control_tables: dict[str, dict[str, dict]] = {"pos_only": pos_tables}
    donor_stats = []
    swap_maps = []
    for map_i in range(args.control_maps):
        donors, audit = build_swap_donors(
            [record["subject"] for record in test_pooled],
            [record["dataset"] for record in test_pooled],
            [record["text"] for record in test_pooled],
            [record["n_sentence_words"] for record in test_pooled],
            args.seed + 1000 + map_i,
        )
        swapped = swapped_records(test_pooled, donors)
        assert_record_alignment(test_pooled, swapped)
        swap_maps.append(swapped)
        donor_stats.append({"map": map_i, **audit})
    swap_metrics, swap_tables = average_control_evaluation(
        full_model,
        swap_maps,
        galleries,
        device,
        args,
        seed=args.seed + 1000,
    )
    controls["whole_sentence_swap"] = {
        "metrics": swap_metrics,
        "delta_from_clean": control_summary(
            clean_tables,
            swap_tables,
            n_boot=args.bootstrap_n,
            seed=args.seed + 1000,
        ),
        "donor_audit": donor_stats,
    }
    control_tables["whole_sentence_swap"] = swap_tables
    permutation_maps = [
        randomly_permute_records(test_pooled, seed=args.seed + 2000 + map_i)
        for map_i in range(args.control_maps)
    ]
    for permuted in permutation_maps:
        assert_record_alignment(test_pooled, permuted)
    perm_metrics, perm_tables = average_control_evaluation(
        full_model,
        permutation_maps,
        galleries,
        device,
        args,
        seed=args.seed + 2000,
    )
    controls["within_sentence_token_permutation"] = {
        "metrics": perm_metrics,
        "delta_from_clean": control_summary(
            clean_tables,
            perm_tables,
            n_boot=args.bootstrap_n,
            seed=args.seed + 2000,
        ),
    }
    control_tables["within_sentence_token_permutation"] = perm_tables
    for control_i, control_name in enumerate(
        ("within_word_time", "electrode_perm")
    ):
        transformed_maps = []
        for map_i in range(args.raw_control_maps):
            transformed_raw = raw_pooled_records(
                feature_model,
                test_infos,
                device,
                args.eval_batch_size,
                transform=make_raw_corrupt(
                    control_name,
                    args.seed + 3000 + 100 * control_i + map_i,
                ),
            )
            assert_record_alignment(test_raw, transformed_raw)
            transformed_maps.append(
                normalize_pooled_records(transformed_raw, stats)
            )
        raw_metrics, raw_tables = average_control_evaluation(
            full_model,
            transformed_maps,
            galleries,
            device,
            args,
            seed=args.seed + 3000 + 100 * control_i,
        )
        controls[control_name] = {
            "metrics": raw_metrics,
            "delta_from_clean": control_summary(
                clean_tables,
                raw_tables,
                n_boot=args.bootstrap_n,
                seed=args.seed + 3000 + 100 * control_i,
            ),
        }
        control_tables[control_name] = raw_tables
    prototype_tokens = structural_prototype_tokens(
        train_texts,
        test_pooled,
        all_words,
        word_bank,
    )
    prototype_metrics, prototype_tables = evaluate_token_rows(
        test_pooled,
        prototype_tokens,
        galleries,
        n_boot=args.bootstrap_n,
        seed=args.seed + 4000,
    )
    controls["structural_prototype"] = {
        "metrics": prototype_metrics,
        "delta_from_clean": control_summary(
            clean_tables,
            prototype_tables,
            n_boot=args.bootstrap_n,
            seed=args.seed + 4000,
        ),
    }
    control_tables["structural_prototype"] = prototype_tables
    tables_json = {
        "clean": {
            name: serialize_table(table) for name, table in clean_tables.items()
        },
        **{
            control_name: {
                name: serialize_table(table) for name, table in tables.items()
            }
            for control_name, tables in control_tables.items()
        },
    }
    (out_dir / "query_tables.json").write_text(
        json.dumps(tables_json, indent=2, default=str), encoding="utf-8"
    )
    preflight = protocol_preflight(
        protocol, records, all_words, union_test_texts
    )
    result = {
        "analysis": "conditional tT fixed-feature generalization",
        "scope": (
            "Fresh conditional heads over frozen combined EEGNet features. "
            "This is not strict EEGNet-held-out transfer."
        ),
        "protocol": {
            key: value
            for key, value in asdict(protocol).items()
            if not key.endswith("_indices")
        },
        "normalization": normalization_audit,
        "preflight": preflight,
        "split_seed": args.split_seed,
        "training_seed": args.seed,
        "clean": clean_metrics,
        "controls": controls,
        "training": {
            "full": full_training,
            "pos_only": pos_training,
        },
        "query_tables": str((out_dir / "query_tables.json").resolve()),
        "split_meta": {
            key: value
            for key, value in split_meta.items()
            if key != "text_to_split"
        },
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }
    result_path.write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    print(f"Wrote {result_path}")


def deserialize_table(payload: dict) -> dict:
    return {
        "hits": np.asarray(payload["hits"], dtype=np.float64),
        "chance": np.asarray(payload["chance"], dtype=np.float64),
        "ranks": np.asarray(payload["ranks"], dtype=np.float64),
        "reciprocal_ranks": np.asarray(
            payload["reciprocal_ranks"], dtype=np.float64
        ),
        "recording_clusters": np.asarray(
            payload["recording_clusters"], dtype=object
        ),
        "text_clusters": np.asarray(payload["text_clusters"], dtype=object),
        "subject_clusters": np.asarray(
            payload["subject_clusters"], dtype=object
        ),
        "keys": [tuple(key) for key in payload["keys"]],
    }


def concatenate_tables(tables: list[dict]) -> dict:
    output = {}
    for key in (
        "hits",
        "chance",
        "ranks",
        "reciprocal_ranks",
        "recording_clusters",
        "text_clusters",
        "subject_clusters",
    ):
        output[key] = np.concatenate([table[key] for table in tables])
    output["keys"] = [
        key for table in tables for key in table["keys"]
    ]
    return output


def run_aggregate(args) -> None:
    records, _meta = split_records_and_meta(args)
    protocols = build_protocols(records)
    selected = [
        protocol
        for protocol in protocols.values()
        if protocol.kind == "loso"
        and (
            args.dataset is None
            or protocol.target_dataset == args.dataset
        )
    ]
    by_condition: dict[str, list[dict]] = defaultdict(list)
    fold_summaries = []
    for protocol in selected:
        root = args.report_root / protocol.protocol_id / args.normalization
        result_path = root / "results.json"
        tables_path = root / "query_tables.json"
        if not result_path.exists() or not tables_path.exists():
            raise FileNotFoundError(
                f"Incomplete LOSO fold: {protocol.protocol_id}"
            )
        result = json.loads(result_path.read_text(encoding="utf-8"))
        payload = json.loads(tables_path.read_text(encoding="utf-8"))
        fold_summaries.append(
            {
                "protocol": protocol.protocol_id,
                "subject": protocol.heldout_subject,
                "clean": result["clean"],
                "controls": result["controls"],
            }
        )
        for condition, table_map in payload.items():
            by_condition[condition].append(
                deserialize_table(table_map["fixed_union_recording_weighted"])
            )
    merged = {
        condition: concatenate_tables(tables)
        for condition, tables in by_condition.items()
    }
    clean = merged["clean"]
    summary = {}
    for cluster in ("subject", "text"):
        summary[f"clean_{cluster}_blocked"] = table_metrics(
            clean,
            cluster=cluster,
            n_boot=args.bootstrap_n,
            seed=args.seed,
        )
    controls = {}
    for condition, table in merged.items():
        if condition == "clean":
            continue
        controls[condition] = {}
        for cluster in ("subject", "text"):
            controls[condition][f"{cluster}_blocked"] = {
                "metrics": table_metrics(
                    table,
                    cluster=cluster,
                    n_boot=args.bootstrap_n,
                    seed=args.seed + 100,
                ),
                "delta_from_clean": paired_delta(
                    clean,
                    table,
                    cluster=cluster,
                    n_boot=args.bootstrap_n,
                    seed=args.seed + 100,
                ),
            }
    output = {
        "analysis": "LOSO fixed-feature generalization aggregation",
        "normalization": args.normalization,
        "dataset": args.dataset or "both",
        "n_folds": len(selected),
        "scope_caveat": (
            "Subject is held out from conditional-head fitting, not from the "
            "combined pretrained EEGNet."
        ),
        "summary": summary,
        "controls": controls,
        "folds": fold_summaries,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }
    name = f"loso_{args.dataset or 'both'}_{args.normalization}.json"
    output_path = args.report_root / "aggregate" / name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, default=str), encoding="utf-8"
    )
    print(f"Wrote {output_path}")


def add_common_args(parser: argparse.ArgumentParser) -> None:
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
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--report-root", type=Path, default=DEFAULT_REPORT_ROOT
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight = subparsers.add_parser("preflight")
    add_common_args(preflight)
    run = subparsers.add_parser("run")
    add_common_args(run)
    run.add_argument("--protocol", required=True)
    run.add_argument(
        "--normalization", choices=NORMALIZATIONS, default="strict"
    )
    run.add_argument(
        "--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT
    )
    run.add_argument(
        "--eegnet-init",
        type=Path,
        default=Path("../checkpoints/eegnet_probe_combined/best.pt"),
    )
    run.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    run.add_argument("--epochs", type=int, default=15)
    run.add_argument("--lr", type=float, default=3e-4)
    run.add_argument("--weight-decay", type=float, default=1e-4)
    run.add_argument("--n-texts", type=int, default=16)
    run.add_argument("--n-views", type=int, default=2)
    run.add_argument("--eval-batch-size", type=int, default=32)
    run.add_argument("--bert-batch-size", type=int, default=16)
    run.add_argument("--control-maps", type=int, default=5)
    run.add_argument("--raw-control-maps", type=int, default=3)
    run.add_argument("--bootstrap-n", type=int, default=2000)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--force", action="store_true")
    aggregate = subparsers.add_parser("aggregate")
    add_common_args(aggregate)
    aggregate.add_argument(
        "--normalization", choices=NORMALIZATIONS, default="strict"
    )
    aggregate.add_argument("--dataset", choices=DATASETS)
    aggregate.add_argument("--bootstrap-n", type=int, default=10000)
    aggregate.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "preflight":
        run_preflight(args)
    elif args.command == "run":
        run_protocol(args)
    elif args.command == "aggregate":
        run_aggregate(args)
    else:  # pragma: no cover
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
