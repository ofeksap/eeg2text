#!/usr/bin/env python3
"""Token-level unique CLIP: first-pass EEGNet + temporal Transformer vs BERT words.

Isolation: writes checkpoints/clip_word_temporal and reports/clip_word_temporal/.
Does not touch first-landing caches, dual-head CLIP, or mix-KL runs.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from bert_word_encoder import BERT_DIM, encode_bert_word_bank, words_key
from clip_loss import (
    conditional_tt_infonce,
    conditional_tt_top1,
    retrieval_metrics,
    unique_text_batch_accuracy,
    unique_text_clip_loss,
)
from dual_head_clip import GroupedTextBatchSampler, encode_input_text, group_indices_by_text
from eeg_input_controls import (
    chance_normalized_score,
    clustered_binary_inference,
    rank_metrics,
)
from global_text_split import (
    DATASET_ZUCO1,
    DATASET_ZUCO2,
    Recording,
    build_global_split,
    filter_records,
)
from text_space_diagnostic import encode_bert_layers
from word_temporal_encoder import (
    FirstPassEegDataset,
    WordTemporalEncoder,
    _npz_str_list,
    collate_first_pass_batch,
)


DEFAULT_CHECKPOINT_DIR = Path("../checkpoints/clip_word_temporal")
DEFAULT_PLOT_DIR = Path("../reports/clip_word_temporal")
DEFAULT_OUTPUT_JSON = Path("../reports/clip_word_temporal.json")
COND_TT_CHECKPOINT_DIR = Path("../checkpoints/clip_word_temporal_cond_tT")
COND_TT_PLOT_DIR = Path("../reports/clip_word_temporal_cond_tT")
COND_TT_OUTPUT_JSON = Path("../reports/clip_word_temporal_cond_tT/clip_word_temporal_cond_tT.json")
ABLATIONS = ("full", "pos_only", "no_pos", "mlp", "mlp_pos")
LOSSES = ("unique_clip", "cond_tT")


@dataclass
class CondTTGallery:
    keys: list[str]
    bert: torch.Tensor
    key_to_row: dict[str, int]

    @property
    def size(self) -> int:
        return int(self.bert.size(0))


def build_cond_tt_galleries(
    word_lists: list[list[str]],
    word_bank: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[tuple[int, int], CondTTGallery]:
    """Unique-text BERT galleries keyed by (textual position t, sentence length T)."""
    slots: dict[tuple[int, int], list[tuple[str, torch.Tensor]]] = defaultdict(list)
    for words in word_lists:
        key = words_key(words)
        mat = word_bank.get(key)
        if mat is None:
            continue
        n_sentence = len(words)
        if mat.size(0) < n_sentence:
            n_sentence = int(mat.size(0))
        for pos in range(n_sentence):
            vec = mat[pos]
            if float(vec.norm().item()) <= 0.0:
                continue
            slots[(pos, len(words))].append((key, vec))
    galleries: dict[tuple[int, int], CondTTGallery] = {}
    for slot, rows in slots.items():
        if len(rows) < 2:
            continue
        keys = [key for key, _vec in rows]
        bert = torch.stack([vec for _key, vec in rows], dim=0).to(
            device=device, dtype=torch.float32
        )
        galleries[slot] = CondTTGallery(
            keys=keys,
            bert=bert,
            key_to_row={key: i for i, key in enumerate(keys)},
        )
    return galleries


def summarize_cond_galleries(galleries: dict[tuple[int, int], CondTTGallery]) -> dict[str, float]:
    sizes = [gal.size for gal in galleries.values()]
    if not sizes:
        return {"n_slots": 0.0, "mean_k": float("nan"), "max_k": 0.0}
    return {
        "n_slots": float(len(sizes)),
        "mean_k": float(np.mean(sizes)),
        "median_k": float(np.median(sizes)),
        "max_k": float(max(sizes)),
        "min_k": float(min(sizes)),
    }


def ablation_config(name: str) -> dict[str, bool]:
    table = {
        "full": dict(use_pos=True, use_transformer=True, zero_eeg_tokens=False),
        "pos_only": dict(use_pos=True, use_transformer=True, zero_eeg_tokens=True),
        "no_pos": dict(use_pos=False, use_transformer=True, zero_eeg_tokens=False),
        "mlp": dict(use_pos=False, use_transformer=False, zero_eeg_tokens=False),
        "mlp_pos": dict(use_pos=True, use_transformer=False, zero_eeg_tokens=False),
    }
    if name not in table:
        raise ValueError(f"Unknown ablation {name!r}. Expected one of {ABLATIONS}.")
    return table[name]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Word-level CLIP: temporal Transformer vs frozen BERT words.",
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
        "--eegnet-init",
        type=Path,
        default=Path("../checkpoints/eegnet_probe_combined/best.pt"),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=DEFAULT_PLOT_DIR,
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
    )
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=ABLATIONS,
        help="Architecture ablation. Isolated dirs required unless full.",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="unique_clip",
        choices=LOSSES,
        help="unique_clip is 843218. cond_tT is restricted InfoNCE over (t, T).",
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--n-texts", type=int, default=16)
    parser.add_argument("--n-views", type=int, default=2)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--mlp-dropout", type=float, default=0.1)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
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
    dataset: FirstPassEegDataset,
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
        collate_fn=collate_first_pass_batch,
        num_workers=0,
    )


def collect_unique_word_lists(records: list[Recording]) -> list[list[str]]:
    unique: list[list[str]] = []
    seen: set[str] = set()
    for rec in records:
        with np.load(rec.path, allow_pickle=False) as payload:
            words = _npz_str_list(payload["all_word_texts"])
        key = words_key(words)
        if key in seen:
            continue
        seen.add(key)
        unique.append(list(words))
    return unique


def bert_word_targets(
    all_word_texts: list[list[str]],
    positions: torch.Tensor,
    word_mask: torch.Tensor,
    bank: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, t_max = positions.shape
    targets = torch.zeros(batch, t_max, BERT_DIM, device=device, dtype=torch.float32)
    valid = word_mask.clone()
    for row, words in enumerate(all_word_texts):
        mat = bank.get(words_key(words))
        if mat is None:
            valid[row] = False
            continue
        mat = mat.to(device=device, dtype=torch.float32)
        for col in range(t_max):
            if not bool(word_mask[row, col]):
                continue
            word_index = int(positions[row, col].item())
            if word_index < 0 or word_index >= mat.size(0):
                valid[row, col] = False
                continue
            vec = mat[word_index]
            if float(vec.norm().item()) <= 0.0:
                valid[row, col] = False
                continue
            targets[row, col] = vec
    return targets, valid


def flatten_word_batch(
    eeg_tokens: torch.Tensor,
    bert_tokens: torch.Tensor,
    texts: list[str],
    positions: torch.Tensor,
    token_mask: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    eeg = eeg_tokens[token_mask]
    bert = bert_tokens[token_mask]
    keys: list[tuple[str, int]] = []
    batch, t_max = token_mask.shape
    for row in range(batch):
        for col in range(t_max):
            if bool(token_mask[row, col]):
                keys.append((texts[row], int(positions[row, col].item())))
    if not keys:
        empty = eeg_tokens.new_zeros(0, eeg_tokens.size(-1))
        return empty, empty, eeg_tokens.new_zeros(0, dtype=torch.long)
    order: list[tuple[str, int]] = []
    seen: dict[tuple[str, int], int] = {}
    for key in keys:
        if key not in seen:
            seen[key] = len(order)
            order.append(key)
    brain_to_text = torch.tensor([seen[key] for key in keys], device=device, dtype=torch.long)
    unique_rows = [bert[keys.index(key)] for key in order]
    unique_bert = torch.stack(unique_rows, dim=0)
    return eeg, unique_bert, brain_to_text


def train_step(
    model: WordTemporalEncoder,
    batch: dict,
    bank: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    tokens, positions, word_mask = model(
        batch["eeg"].to(device),
        batch["epoch_lengths"].to(device),
        batch["word_indices"].to(device),
        batch["subject_ids"],
    )
    bert_tokens, valid = bert_word_targets(
        batch["all_word_texts"], positions, word_mask, bank, device
    )
    eeg, unique_bert, brain_to_text = flatten_word_batch(
        tokens, bert_tokens, batch["sentence_texts"], positions, valid, device
    )
    if eeg.size(0) < 2 or unique_bert.size(0) < 2:
        return tokens.sum() * 0.0, 0.0
    loss = unique_text_clip_loss(eeg, unique_bert, brain_to_text, model.logit_scale)
    acc = unique_text_batch_accuracy(eeg, unique_bert, brain_to_text, model.logit_scale)
    return loss, acc


def train_step_cond_tT(
    model: WordTemporalEncoder,
    batch: dict,
    galleries: dict[tuple[int, int], CondTTGallery],
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    tokens, positions, word_mask = model(
        batch["eeg"].to(device),
        batch["epoch_lengths"].to(device),
        batch["word_indices"].to(device),
        batch["subject_ids"],
    )
    groups: dict[tuple[int, int], list[tuple[torch.Tensor, str]]] = defaultdict(list)
    batch_size, t_max = word_mask.shape
    for row in range(batch_size):
        words = batch["all_word_texts"][row]
        key = words_key(words)
        n_sentence = len(words)
        for col in range(t_max):
            if not bool(word_mask[row, col]):
                continue
            pos = int(positions[row, col].item())
            gallery = galleries.get((pos, n_sentence))
            if gallery is None or key not in gallery.key_to_row:
                continue
            groups[(pos, n_sentence)].append((tokens[row, col], key))
    if not groups:
        return tokens.sum() * 0.0, 0.0
    weighted_loss = tokens.new_zeros(())
    correct = 0.0
    n_anchors = 0
    for slot, items in groups.items():
        gallery = galleries[slot]
        eeg = torch.stack([item[0] for item in items], dim=0)
        labels = torch.tensor(
            [gallery.key_to_row[item[1]] for item in items],
            device=device,
            dtype=torch.long,
        )
        loss = conditional_tt_infonce(eeg, gallery.bert, labels, model.logit_scale)
        weighted_loss = weighted_loss + loss * float(eeg.size(0))
        correct += conditional_tt_top1(eeg, gallery.bert, labels, model.logit_scale) * float(
            eeg.size(0)
        )
        n_anchors += int(eeg.size(0))
    if n_anchors == 0:
        return tokens.sum() * 0.0, 0.0
    return weighted_loss / float(n_anchors), float(correct / float(n_anchors))


def mean_pool_tokens(tokens: torch.Tensor) -> torch.Tensor:
    pooled = tokens.mean(dim=0)
    return torch.nn.functional.normalize(pooled, p=2, dim=-1).detach().cpu()


@torch.no_grad()
def encode_split_tokens(
    model: WordTemporalEncoder,
    dataset: FirstPassEegDataset,
    bank: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
    *,
    use_pos: bool | None = None,
    use_transformer: bool | None = None,
    shift_tokens: int = 0,
    eeg_transform=None,
) -> dict:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_first_pass_batch,
        num_workers=0,
    )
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

    for batch in loader:
        eeg = batch["eeg"].to(device)
        epoch_lengths = batch["epoch_lengths"].to(device)
        if eeg_transform is not None:
            eeg = eeg_transform(eeg, epoch_lengths, batch)
        tokens, positions, word_mask = model(
            eeg,
            epoch_lengths,
            batch["word_indices"].to(device),
            batch["subject_ids"],
            use_pos=use_pos,
            use_transformer=use_transformer,
            shift_tokens=shift_tokens,
        )
        bert_tokens, valid = bert_word_targets(
            batch["all_word_texts"], positions, word_mask, bank, device
        )
        for row in range(tokens.size(0)):
            keep = valid[row]
            n_words = int(keep.sum().item())
            if n_words < 2:
                continue
            eeg_row = tokens[row][keep]
            bert_row = bert_tokens[row][keep]
            pos_row = positions[row][keep]
            text = batch["sentence_texts"][row]
            dataset_name = batch["datasets"][row]
            for col in range(n_words):
                query_eeg.append(eeg_row[col].detach().cpu())
                query_bert.append(bert_row[col].detach().cpu())
                query_keys.append((text, int(pos_row[col].item())))
                query_datasets.append(dataset_name)
            sent_eeg.append(mean_pool_tokens(eeg_row))
            sent_texts.append(text)
            sent_datasets.append(dataset_name)
            sent_n_words.append(n_words)
            sent_n_pooled.append(int(word_mask[row].sum().item()))
            sent_n_sentence_words.append(len(batch["all_word_texts"][row]))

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


def global_word_metrics(
    query_eeg: list[torch.Tensor],
    query_bert: list[torch.Tensor],
    query_keys: list[tuple[str, int]],
) -> dict[str, float]:
    if not query_eeg:
        return {
            "top1": 0.0,
            "top5": 0.0,
            "mrr": 0.0,
            "chance_top1": float("nan"),
            "n_queries": 0,
            "n_gallery": 0,
        }
    brain = torch.stack(query_eeg, dim=0)
    order: list[tuple[str, int]] = []
    seen: dict[tuple[str, int], int] = {}
    gallery_rows: list[torch.Tensor] = []
    for key, bert_vec in zip(query_keys, query_bert, strict=True):
        if key in seen:
            continue
        seen[key] = len(order)
        order.append(key)
        gallery_rows.append(bert_vec)
    labels = torch.tensor([seen[key] for key in query_keys], dtype=torch.long)
    gallery = torch.stack(gallery_rows, dim=0)
    metrics = retrieval_metrics(brain, gallery, ks=(1, 5), query_to_gallery=labels)
    metrics["n_queries"] = float(brain.size(0))
    metrics["n_gallery"] = float(gallery.size(0))
    metrics["chance_top1"] = (1.0 / float(gallery.size(0))) if gallery.size(0) else float("nan")
    return metrics


def sentence_pool_metrics(
    sent_eeg: list[torch.Tensor],
    sent_texts: list[str],
    sentence_bert: dict[str, torch.Tensor],
) -> dict[str, float]:
    if not sent_eeg:
        return {"top1": 0.0, "top5": 0.0, "mrr": 0.0, "chance_top1": float("nan"), "n_queries": 0, "n_gallery": 0}
    brain = torch.stack(sent_eeg, dim=0)
    order: list[str] = []
    seen: dict[str, int] = {}
    for text in sent_texts:
        if text not in seen:
            seen[text] = len(order)
            order.append(text)
    labels = torch.tensor([seen[t] for t in sent_texts], dtype=torch.long)
    gallery = torch.stack([sentence_bert[t].float() for t in order], dim=0)
    metrics = retrieval_metrics(brain, gallery, ks=(1, 5), query_to_gallery=labels)
    metrics["n_queries"] = float(brain.size(0))
    metrics["n_gallery"] = float(gallery.size(0))
    metrics["chance_top1"] = (1.0 / float(gallery.size(0))) if gallery.size(0) else float("nan")
    return metrics


def subset_pack(pack: dict, keep: str | None) -> dict:
    if keep is None:
        return pack
    sent_idx = [i for i, name in enumerate(pack["sent_datasets"]) if name == keep]
    word_idx: list[int] = []
    q = 0
    kept_n_words: list[int] = []
    kept_n_pooled: list[int] = []
    kept_n_sentence: list[int] = []
    pooled = pack.get("sent_n_pooled", pack["sent_n_words"])
    sentence_len = pack.get("sent_n_sentence_words", pack["sent_n_words"])
    for i, t_count in enumerate(pack["sent_n_words"]):
        if i in sent_idx:
            word_idx.extend(range(q, q + t_count))
            kept_n_words.append(t_count)
            kept_n_pooled.append(int(pooled[i]))
            kept_n_sentence.append(int(sentence_len[i]))
        q += t_count
    return {
        "query_eeg": [pack["query_eeg"][i] for i in word_idx],
        "query_bert": [pack["query_bert"][i] for i in word_idx],
        "query_keys": [pack["query_keys"][i] for i in word_idx],
        "query_datasets": [pack["query_datasets"][i] for i in word_idx],
        "sent_eeg": [pack["sent_eeg"][i] for i in sent_idx],
        "sent_texts": [pack["sent_texts"][i] for i in sent_idx],
        "sent_datasets": [pack["sent_datasets"][i] for i in sent_idx],
        "sent_n_words": kept_n_words,
        "sent_n_pooled": kept_n_pooled,
        "sent_n_sentence_words": kept_n_sentence,
    }


def _query_cluster_ids(pack: dict) -> list[int]:
    ids: list[int] = []
    for i, n_words in enumerate(pack["sent_n_words"]):
        ids.extend([int(i)] * int(n_words))
    return ids


def in_sentence_query_table(pack: dict) -> dict[str, np.ndarray]:
    hits: list[float] = []
    chance: list[float] = []
    clusters: list[int] = []
    q = 0
    for i, t_count in enumerate(pack["sent_n_words"]):
        t_count = int(t_count)
        if t_count < 2:
            q += t_count
            continue
        eeg = torch.stack(pack["query_eeg"][q : q + t_count], dim=0)
        bert = torch.stack(pack["query_bert"][q : q + t_count], dim=0)
        q += t_count
        pred = (eeg @ bert.T).argmax(dim=1)
        hit = (pred == torch.arange(t_count)).to(dtype=torch.float64)
        p_chance = 1.0 / float(t_count)
        for value in hit.tolist():
            hits.append(float(value))
            chance.append(p_chance)
            clusters.append(int(i))
    return {
        "hits": np.asarray(hits, dtype=np.float64),
        "chance": np.asarray(chance, dtype=np.float64),
        "cluster_ids": np.asarray(clusters, dtype=np.int64),
    }


def in_sentence_from_pack(pack: dict) -> tuple[float, float, int]:
    table = in_sentence_query_table(pack)
    n_words = int(table["hits"].size)
    if n_words == 0:
        return 0.0, float("nan"), 0
    top1 = float(table["hits"].mean())
    chance = float(table["chance"].mean())
    return top1, chance, n_words


def same_tt_query_table(
    pack: dict,
    *,
    macro_by_text: bool = False,
) -> dict[str, np.ndarray | list]:
    """Per-query same-(t,T) ranks, optionally averaging EEG by unique text first."""
    query_keys: list[tuple[str, int]] = pack["query_keys"]
    empty = {
        "hits": np.asarray([], dtype=np.float64),
        "chance": np.asarray([], dtype=np.float64),
        "cluster_ids": np.asarray([], dtype=np.int64),
        "ranks": np.asarray([], dtype=np.float64),
        "k": np.asarray([], dtype=np.float64),
        "query_keys": [],
    }
    if not query_keys:
        return empty
    sentence_len = pack.get("sent_n_sentence_words", pack.get("sent_n_pooled", pack["sent_n_words"]))
    word_t: list[int] = []
    for n_words, n_sentence in zip(pack["sent_n_words"], sentence_len, strict=True):
        word_t.extend([int(n_sentence)] * int(n_words))
    cluster_all = _query_cluster_ids(pack)
    ts_by_key: dict[tuple[str, int], set[int]] = defaultdict(set)
    bert_by_key: dict[tuple[str, int], torch.Tensor] = {}
    keys_by_t: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for key, bert, n_sentence in zip(query_keys, pack["query_bert"], word_t, strict=True):
        if key not in bert_by_key:
            bert_by_key[key] = bert
            keys_by_t[key[1]].append(key)
        ts_by_key[key].add(int(n_sentence))
    ranks: list[int] = []
    k_gallery: list[int] = []
    kept_keys: list[tuple[str, int]] = []
    kept_clusters: list[object] = []
    query_rows = list(
        zip(query_keys, pack["query_eeg"], word_t, cluster_all, strict=True)
    )
    if macro_by_text:
        grouped: dict[tuple[str, int], list[tuple]] = defaultdict(list)
        for row in query_rows:
            grouped[row[0]].append(row)
        query_rows = []
        for key, group in grouped.items():
            eeg = torch.nn.functional.normalize(
                torch.stack([row[1] for row in group]).float().mean(dim=0),
                p=2,
                dim=-1,
            )
            n_sentence = int(group[0][2])
            query_rows.append((key, eeg, n_sentence, key[0]))
    for key, eeg, n_sentence, cluster in query_rows:
        cands = [
            other
            for other in keys_by_t[key[1]]
            if int(n_sentence) in ts_by_key[other]
        ]
        if key not in cands or len(cands) < 2:
            continue
        gallery = torch.stack([bert_by_key[item] for item in cands], dim=0)
        label = cands.index(key)
        sims = eeg.float() @ gallery.float().T
        order = torch.argsort(sims, descending=True)
        rank = int((order == label).nonzero(as_tuple=False)[0].item()) + 1
        ranks.append(rank)
        k_gallery.append(len(cands))
        kept_keys.append(key)
        kept_clusters.append(cluster)
    k_arr = np.asarray(k_gallery, dtype=np.float64)
    rank_arr = np.asarray(ranks, dtype=np.float64)
    return {
        "hits": (rank_arr <= 1.0).astype(np.float64) if rank_arr.size else rank_arr,
        "chance": (1.0 / k_arr) if k_arr.size else k_arr,
        "cluster_ids": np.asarray(
            kept_clusters, dtype=object if macro_by_text else np.int64
        ),
        "ranks": rank_arr,
        "k": k_arr,
        "query_keys": kept_keys,
    }


def same_tt_unique_text_metrics(
    pack: dict,
    *,
    n_boot: int = 2000,
    seed: int = 42,
    macro_by_text: bool = False,
) -> dict[str, float]:
    """Unique-text retrieval among other sentences at the same t and textual T."""
    table = same_tt_query_table(pack, macro_by_text=macro_by_text)
    metrics = rank_metrics(table["ranks"], k_gallery=table["k"])
    clustered = clustered_binary_inference(
        table["hits"],
        table["chance"],
        table["cluster_ids"],
        n_boot=n_boot,
        n_perm=n_boot,
        seed=seed,
    )
    metrics["s_norm"] = clustered["s_norm"]
    metrics["clustered"] = clustered
    return metrics


def summarize_pack(
    pack: dict,
    sentence_bert: dict[str, torch.Tensor],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    in_table = in_sentence_query_table(pack)
    in_n = int(in_table["hits"].size)
    in_r1 = float(in_table["hits"].mean()) if in_n else 0.0
    in_chance = float(in_table["chance"].mean()) if in_n else float("nan")
    in_clustered = clustered_binary_inference(
        in_table["hits"],
        in_table["chance"],
        in_table["cluster_ids"],
        n_boot=n_boot,
        n_perm=n_boot,
        seed=seed,
    )
    global_m = global_word_metrics(pack["query_eeg"], pack["query_bert"], pack["query_keys"])
    sent_m = sentence_pool_metrics(pack["sent_eeg"], pack["sent_texts"], sentence_bert)
    same_tt = same_tt_unique_text_metrics(pack, n_boot=n_boot, seed=seed)
    same_tt_macro = same_tt_unique_text_metrics(
        pack, n_boot=n_boot, seed=seed, macro_by_text=True
    )
    return {
        "n_recordings": len(pack["sent_texts"]),
        "n_word_queries": len(pack["query_keys"]),
        "in_sentence_n": in_n,
        "in_sentence_r1": in_r1,
        "in_sentence_chance": in_chance,
        "in_sentence_s": in_clustered["s_norm"],
        "in_sentence_clustered": in_clustered,
        "same_tt_unique_text": same_tt,
        "same_tt_unique_text_macro": same_tt_macro,
        "global_word": global_m,
        "sentence_pool": sent_m,
    }


def build_sentence_bert_bank(
    texts: list[str],
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, torch.Tensor]:
    unique = sorted(set(texts))
    encode_inputs = [encode_input_text(t) for t in unique]
    print(f"Encoding sentence BERT-L12 for {len(unique)} unique texts...")
    mat = encode_bert_layers(encode_inputs, device, (12,), batch_size)[12]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(norms, 1e-12)
    return {
        text: torch.from_numpy(np.asarray(mat[i], dtype=np.float32))
        for i, text in enumerate(unique)
    }


def _fmt_ci(ci: list | tuple | None) -> str:
    if not ci or len(ci) < 3:
        return "[nan, nan]"
    lo, _mid, hi = ci[0], ci[1], ci[2]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "[nan, nan]"
    return f"[{float(lo):.4f}, {float(hi):.4f}]"


def print_metrics(title: str, metrics: dict) -> None:
    gw = metrics["global_word"]
    sp = metrics["sentence_pool"]
    same_tt = metrics.get("same_tt_unique_text", {})
    same_tt_macro = metrics.get("same_tt_unique_text_macro", {})
    in_s = metrics.get("in_sentence_s")
    if in_s is None:
        in_s = chance_normalized_score(
            metrics["in_sentence_r1"], metrics["in_sentence_chance"]
        )
    in_cl = metrics.get("in_sentence_clustered") or {}
    tt_cl = same_tt.get("clustered") or {}
    tt_s = same_tt.get("s_norm", tt_cl.get("s_norm", float("nan")))
    print(
        f"{title}: recs={metrics['n_recordings']} words={metrics['n_word_queries']} | "
        f"in-sent R@1 {metrics['in_sentence_r1']:.4f} "
        f"S={float(in_s):.4f} "
        f"(chance {metrics['in_sentence_chance']:.4f}, "
        f"n_sent={int(in_cl.get('n_sentences', 0))}, "
        f"R@1 95% CI {_fmt_ci(in_cl.get('r1_ci'))}, "
        f"perm p={float(in_cl.get('perm_p_r1_gt_chance', float('nan'))):.4f}) | "
        f"same-tT R@1 {same_tt.get('top1', 0):.4f} "
        f"S={float(tt_s) if np.isfinite(tt_s) else float('nan'):.4f} "
        f"(chance {same_tt.get('chance_top1', float('nan')):.4f}, "
        f"k={same_tt.get('mean_k', float('nan')):.1f}, "
        f"n_sent={int(tt_cl.get('n_sentences', 0))}, "
        f"R@1 95% CI {_fmt_ci(tt_cl.get('r1_ci'))}, "
        f"S 95% CI {_fmt_ci(tt_cl.get('s_norm_ci'))}, "
        f"perm p={float(tt_cl.get('perm_p_r1_gt_chance', float('nan'))):.4f}) | "
        f"same-tT macro R@1 {same_tt_macro.get('top1', 0):.4f} "
        f"S={same_tt_macro.get('s_norm', float('nan')):.4f} "
        f"(n={int(same_tt_macro.get('n_queries', 0))}) | "
        f"global word R@1 {gw['top1']:.4f} R@5 {gw.get('top5', 0):.4f} "
        f"MRR {gw['mrr']:.4f} (chance {gw['chance_top1']:.4f}, U={gw['n_gallery']}) | "
        f"sent-pool R@1 {sp['top1']:.4f} MRR {sp['mrr']:.4f}"
    )


def main() -> None:
    args = parse_args()
    if args.checkpoint is not None:
        args.skip_train = True
    cfg = ablation_config(args.ablation)
    learned_blank = bool(cfg["zero_eeg_tokens"] and args.loss != "cond_tT")
    isolated = args.ablation != "full" or args.loss != "unique_clip"
    if isolated:
        if args.checkpoint_dir.resolve() == DEFAULT_CHECKPOINT_DIR.resolve():
            raise SystemExit("Isolated run must write to a non-default --checkpoint-dir.")
        if args.plot_dir.resolve() == DEFAULT_PLOT_DIR.resolve():
            raise SystemExit("Isolated run must write to a non-default --plot-dir.")
        if args.output_json.resolve() == DEFAULT_OUTPUT_JSON.resolve():
            raise SystemExit("Isolated run must write to a non-default --output-json.")
    if args.ablation != "full":
        if args.checkpoint_dir.resolve() == COND_TT_CHECKPOINT_DIR.resolve():
            raise SystemExit("Ablation must not overwrite clip_word_temporal_cond_tT/.")
        if args.plot_dir.resolve() == COND_TT_PLOT_DIR.resolve():
            raise SystemExit("Ablation must not overwrite reports/clip_word_temporal_cond_tT/.")
        if args.output_json.resolve() == COND_TT_OUTPUT_JSON.resolve():
            raise SystemExit("Ablation must not overwrite clip_word_temporal_cond_tT.json.")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    print(
        f"Ablation: {args.ablation} | loss={args.loss} | use_pos={cfg['use_pos']} "
        f"use_transformer={cfg['use_transformer']} zero_eeg_tokens={cfg['zero_eeg_tokens']} "
        f"learned_blank={learned_blank}"
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if not cfg["zero_eeg_tokens"] and not args.eegnet_init.exists():
        raise SystemExit(f"EEGNet probe checkpoint not found: {args.eegnet_init}")
    if not args.cache_zuco1.exists() or not args.cache_zuco2.exists():
        raise SystemExit(
            "First-pass caches missing. Submit "
            "sbatch_preprocess_first_pass_zuco1.sh and "
            "sbatch_preprocess_first_pass_zuco2.sh first."
        )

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

    train_ds = FirstPassEegDataset(train_recs, preload=args.preload)
    val_ds = FirstPassEegDataset(val_recs, preload=args.preload)
    test_ds = FirstPassEegDataset(test_recs, preload=False)
    train_loader = make_train_loader(
        train_ds, train_recs, args.n_texts, args.n_views, args.seed
    )
    print(f"CLIP batches/epoch: {len(train_loader)} ({args.n_texts} texts × {args.n_views} views)")

    word_lists = collect_unique_word_lists(assigned)
    word_bank = encode_bert_word_bank(word_lists, device)
    sentence_bert = build_sentence_bert_bank([r.text for r in assigned], device)
    print(f"Word BERT bank n={len(word_bank)} | sentence BERT n={len(sentence_bert)}")
    cond_galleries: dict[tuple[int, int], CondTTGallery] | None = None
    if args.loss == "cond_tT":
        train_word_lists = collect_unique_word_lists(train_recs)
        cond_galleries = build_cond_tt_galleries(train_word_lists, word_bank, device)
        gal_stats = summarize_cond_galleries(cond_galleries)
        print(
            f"cond_tT train galleries: slots={int(gal_stats['n_slots'])} "
            f"mean k={gal_stats['mean_k']:.1f} median k={gal_stats['median_k']:.1f} "
            f"max k={gal_stats['max_k']:.0f}"
        )

    model = WordTemporalEncoder(
        embed_dim=args.embed_dim,
        d_model=args.d_model,
        dropout=args.mlp_dropout,
        per_trial_norm=True,
        subject_zscore=not cfg["zero_eeg_tokens"],
        use_pos=cfg["use_pos"],
        use_transformer=cfg["use_transformer"],
        zero_eeg_tokens=cfg["zero_eeg_tokens"],
        learned_blank=learned_blank,
    ).to(device)
    model.freeze_eegnet()
    if cfg["zero_eeg_tokens"]:
        fill = "learned blank" if learned_blank else "literal zeros"
        print(
            f"pos_only: {fill} replace EEGNet tokens; skipping EEGNet load, "
            "subject z-score, and EEGNet forward"
        )
    else:
        model.load_eegnet_probe(args.eegnet_init)
        print(f"Loaded frozen EEGNet: {args.eegnet_init}")
        print("Fitting train-only 128-d subject mean/std on pooled first-pass words...")
        model.fit_subject_stats(train_ds, batch_size=args.eval_batch_size, device=device)
        print(f"Subject z-score: {len(model._subject_ids)} subjects")

    n_eegnet = sum(p.numel() for p in model.eegnet.parameters())
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    print(
        f"EEGNet frozen params={n_eegnet:,} | trainable {args.ablation}={n_train:,} / {n_all:,}"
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
        best_r1 = -1.0
        best_epoch = 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses: list[float] = []
            top1s: list[float] = []
            for batch in tqdm(train_loader, desc=f"epoch {epoch:03d}", leave=False):
                optimizer.zero_grad(set_to_none=True)
                if args.loss == "cond_tT":
                    assert cond_galleries is not None
                    loss, acc = train_step_cond_tT(model, batch, cond_galleries, device)
                else:
                    loss, acc = train_step(model, batch, word_bank, device)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
                top1s.append(acc)
            pack = encode_split_tokens(
                model, val_ds, word_bank, device, args.eval_batch_size
            )
            val_metrics = summarize_pack(
                pack, sentence_bert, n_boot=args.bootstrap_n, seed=args.bootstrap_seed
            )
            if args.loss == "cond_tT":
                r1 = float(val_metrics["same_tt_unique_text"].get("top1", 0.0))
            else:
                r1 = float(val_metrics["in_sentence_r1"])
            tt = val_metrics["same_tt_unique_text"]
            print(
                f"Epoch {epoch:03d} | train L={float(np.mean(losses)):.4f} "
                f"batch top1={float(np.mean(top1s)):.3f} | "
                f"val in-sent R@1={val_metrics['in_sentence_r1']:.4f} "
                f"S={float(val_metrics.get('in_sentence_s', float('nan'))):.4f} "
                f"same-tT R@1={tt.get('top1', 0):.4f} "
                f"S={float(tt.get('s_norm', float('nan'))):.4f} "
                f"(chance {tt.get('chance_top1', float('nan')):.4f}) "
                f"global word R@1={val_metrics['global_word']['top1']:.4f} | "
                f"tau {float(model.logit_scale.detach().exp()):.3f}"
            )
            if r1 > best_r1:
                best_r1 = r1
                best_epoch = epoch
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "loss": args.loss,
                        "val_in_sentence_r1": float(val_metrics["in_sentence_r1"]),
                        "val_same_tt_r1": float(
                            val_metrics["same_tt_unique_text"].get("top1", 0.0)
                        ),
                        "val_metrics": val_metrics,
                        "embed_dim": args.embed_dim,
                        "d_model": args.d_model,
                        "mlp_dropout": args.mlp_dropout,
                        "ablation": args.ablation,
                        "use_pos": cfg["use_pos"],
                        "use_transformer": cfg["use_transformer"],
                        "zero_eeg_tokens": cfg["zero_eeg_tokens"],
                        "learned_blank": learned_blank,
                        "eegnet_init": str(args.eegnet_init.resolve()),
                        "subject_ids": model._subject_ids,
                    },
                    best_path,
                )
                print(f"Saved best checkpoint: {best_path}")
        metric_name = "same-tT unique-text R@1" if args.loss == "cond_tT" else "in-sentence R@1"
        print(f"Best val {metric_name} {best_r1:.4f} at epoch {best_epoch}")
    elif not best_path.is_file():
        raise SystemExit(f"--skip-train but missing {best_path}")

    payload = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_trained_state(payload["model"], payload.get("subject_ids"))
    model.freeze_eegnet()
    model.to(device)
    print(
        f"Loaded {best_path} (epoch {payload.get('epoch')}, "
        f"loss={payload.get('loss', args.loss)}, "
        f"val_in_sentence_r1={payload.get('val_in_sentence_r1')}, "
        f"val_same_tt_r1={payload.get('val_same_tt_r1')})"
    )

    scopes = {
        "pooled": None,
        DATASET_ZUCO1: DATASET_ZUCO1,
        DATASET_ZUCO2: DATASET_ZUCO2,
    }
    eval_out: dict = {}
    print("\n=== Word-level retrieval (every EEG word is a query) ===")
    for split_name, split_ds in (("val", val_ds), ("test", test_ds)):
        pack = encode_split_tokens(
            model, split_ds, word_bank, device, args.eval_batch_size
        )
        split_block = {}
        for scope_name, keep in scopes.items():
            scoped = pack if keep is None else subset_pack(pack, keep)
            metrics = summarize_pack(
                scoped, sentence_bert, n_boot=args.bootstrap_n, seed=args.bootstrap_seed
            )
            split_block[scope_name] = metrics
            print_metrics(f"{split_name} {scope_name}", metrics)
        eval_out[split_name] = split_block

    summary = {
        "eegnet_init": str(args.eegnet_init.resolve()),
        "checkpoint": str(best_path.resolve()),
        "ablation": args.ablation,
        "loss": args.loss,
        "cond_tT_train_galleries": (
            summarize_cond_galleries(cond_galleries) if cond_galleries is not None else None
        ),
        "use_pos": cfg["use_pos"],
        "use_transformer": cfg["use_transformer"],
        "zero_eeg_tokens": cfg["zero_eeg_tokens"],
        "learned_blank": learned_blank,
        "frozen_eegnet": True,
        "per_trial_zscore": True,
        "eegnet_subject_zscore": not cfg["zero_eeg_tokens"],
        "d_model": args.d_model,
        "embed_dim": args.embed_dim,
        "n_texts": args.n_texts,
        "n_views": args.n_views,
        "bootstrap_n": args.bootstrap_n,
        "bootstrap_seed": args.bootstrap_seed,
        "chance_normalized": "S=(R@1-chance)/(1-chance)",
        "cluster": "sentence_recording",
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "eval": eval_out,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {args.output_json}")
    report_copy = args.plot_dir / "clip_word_temporal.json"
    report_copy.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {report_copy}")


if __name__ == "__main__":
    main()
