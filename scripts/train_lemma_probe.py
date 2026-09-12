#!/usr/bin/env python3
"""Lemma classification on word-locked EEGNet tokens (no CLIP / TT / Q-Former).

Frozen path: Linear(128, V) CE on cached 128-d (Stage 7 / 7b).
Unfrozen path: EEGNet + head with

    L = L_lemma-CE + λ L_EEG-EEG

EEG–EEG positives are the same word *occurrence* across subjects:
``(sentence_index, word_index)`` equal, ``subject`` different. Different
sentences that share a lemma (every 'become') are **not** EEG–EEG positives.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler, TensorDataset
from tqdm import tqdm

from eegnet import EEGNetWordEncoder, per_trial_zscore
from lemma_vocab import (
    DEFAULT_SPLIT,
    content_lemmas_for_texts,
    index_cache,
    lemma_to_id,
    load_spacy,
    load_vocab,
    split_records,
    split_subjects,
)
from train_eegnet_probe import extract_eegnet_state_dict, supervised_contrastive_loss

BALANCED_ACC_BAR = 0.05


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lemma probe: frozen Linear(128,V) CE, or unfrozen EEGNet with "
        "L = lemma-CE + λ EEG–EEG (positives = same sentence+word, different subject).",
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--vocab-json", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--eegnet-init",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "checkpoints" / "eegnet_probe" / "best.pt",
    )
    parser.add_argument("--head", type=str, default="linear", choices=["linear", "sbert"])
    parser.add_argument(
        "--unfreeze-eegnet",
        action="store_true",
        help="Train EEGNet conv/proj with lemma CE + occurrence EEG–EEG (BN frozen).",
    )
    parser.add_argument(
        "--eeg-eeg-weight",
        type=float,
        default=1.0,
        help="λ on L_EEG-EEG. Positives = same (sentence, word), different subject.",
    )
    parser.add_argument("--n-slots", type=int, default=16, help="Occurrences per EEG–EEG batch.")
    parser.add_argument(
        "--n-views",
        type=int,
        default=4,
        help="Subjects per occurrence in an EEG–EEG batch (need ≥2).",
    )
    parser.add_argument("--eegnet-lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--encode-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument(
        "--split",
        type=str,
        default=DEFAULT_SPLIT,
        choices=["within_subject", "mixed_subject", "loso", "held_out_subjects"],
        help="held_out_subjects: eval people, same sentences/word positions.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--spacy-model", type=str, default="en_core_web_sm")
    return parser.parse_args()


def freeze_eegnet(encoder: EEGNetWordEncoder) -> None:
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    freeze_eegnet_batchnorm(encoder)


def freeze_eegnet_batchnorm(encoder: EEGNetWordEncoder) -> None:
    for module in encoder.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
            module.weight.requires_grad = False
            module.bias.requires_grad = False


def set_encoder_mode(encoder: EEGNetWordEncoder, training: bool) -> None:
    encoder.train(training)
    freeze_eegnet_batchnorm(encoder)


def occurrence_id(sentence_index: int, word_index: int) -> int:
    return int(sentence_index) * 10_000 + int(word_index)


def collect_labeled_epochs(
    records: list[tuple[Path, str, int]],
    nlp,
    Doc,
    lemma_ids: dict[str, int],
) -> dict[str, list]:
    eegs: list[np.ndarray] = []
    subjects: list[str] = []
    labels: list[int] = []
    surfaces: list[str] = []
    n_chars: list[int] = []
    sentences: list[int] = []
    word_indices: list[int] = []
    for path, subject_id, sentence_index in tqdm(records, desc="label epochs"):
        with np.load(path, allow_pickle=False) as payload:
            eeg = payload["eeg"].astype(np.float32)
            if "word_texts" not in payload.files:
                raise SystemExit(
                    f"{path.name} has no word_texts. Run attach_word_texts.py first."
                )
            texts = [str(item) for item in payload["word_texts"].tolist()]
        tagged = content_lemmas_for_texts(nlp, Doc, texts)
        n = min(len(texts), int(eeg.shape[0]), len(tagged))
        for i in range(n):
            item = tagged[i]
            if item is None:
                continue
            lemma_id = lemma_ids.get(item[0])
            if lemma_id is None:
                continue
            eegs.append(np.ascontiguousarray(eeg[i]))
            subjects.append(subject_id)
            labels.append(int(lemma_id))
            surfaces.append(texts[i])
            n_chars.append(len(texts[i].strip()))
            sentences.append(int(sentence_index))
            word_indices.append(int(i))
    return {
        "eeg": eegs,
        "subject_id": subjects,
        "label": labels,
        "surface": surfaces,
        "n_chars": n_chars,
        "sentence_index": sentences,
        "word_index": word_indices,
    }


@torch.no_grad()
def encode_epochs(
    encoder: EEGNetWordEncoder,
    eegs: list[np.ndarray],
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    encoder.eval()
    vectors: list[torch.Tensor] = []
    for start in tqdm(range(0, len(eegs), batch_size), desc="encode EEGNet"):
        chunk = eegs[start : start + batch_size]
        batch = torch.from_numpy(np.stack(chunk, axis=0)).to(device)
        batch = per_trial_zscore(batch)
        vectors.append(encoder(batch).cpu())
    if not vectors:
        return torch.empty(0, encoder.embed_dim)
    return torch.cat(vectors, dim=0)


def fit_subject_zscore(
    vectors: torch.Tensor,
    subjects: list[str],
    eps: float = 1e-6,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    subject_arr = np.asarray(subjects)
    for sid in sorted(set(subjects)):
        rows = vectors[subject_arr == sid]
        mean = rows.mean(dim=0)
        std = rows.std(dim=0).clamp_min(eps)
        stats[sid] = (mean, std)
    return stats


def apply_subject_zscore(
    vectors: torch.Tensor,
    subjects: list[str],
    stats: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    out = vectors.clone()
    subject_arr = np.asarray(subjects)
    for sid, (mean, std) in stats.items():
        mask = subject_arr == sid
        if not np.any(mask):
            continue
        idx = torch.from_numpy(mask.nonzero()[0])
        out[idx] = (out[idx] - mean) / std
    return out


def subject_zscore_with_heldout(
    vectors: torch.Tensor,
    subjects: list[str],
    train_stats: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Train subjects use train-only stats; held-out subjects use their own embeddings."""
    stats = dict(train_stats)
    missing = sorted(set(subjects) - set(train_stats))
    if missing:
        extra = fit_subject_zscore(vectors, subjects)
        for sid in missing:
            stats[sid] = extra[sid]
        print(f"Subject z-score: fitted held-out {missing} from their own embeddings")
    return apply_subject_zscore(vectors, subjects, stats)


def inverse_sqrt_class_weights(labels: list[int], n_classes: int) -> torch.Tensor:
    counts = Counter(labels)
    weights = torch.ones(n_classes, dtype=torch.float32)
    for cls in range(n_classes):
        weights[cls] = 1.0 / np.sqrt(max(counts.get(cls, 1), 1))
    return weights * (n_classes / weights.sum().clamp_min(1e-8))


def classification_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    n_classes: int,
) -> dict[str, float]:
    if labels.numel() == 0:
        return {"accuracy": 0.0, "balanced_accuracy": 0.0, "macro_f1": 0.0, "top5": 0.0}
    pred = logits.argmax(dim=1)
    y_true = labels.cpu().numpy()
    y_pred = pred.cpu().numpy()
    acc = float((y_pred == y_true).mean())
    recalls: list[float] = []
    f1s: list[float] = []
    for cls in range(n_classes):
        support = int((y_true == cls).sum())
        if support == 0:
            continue
        tp = int(((y_pred == cls) & (y_true == cls)).sum())
        fp = int(((y_pred == cls) & (y_true != cls)).sum())
        recall = tp / support
        precision = tp / max(tp + fp, 1)
        recalls.append(recall)
        if precision + recall == 0:
            f1s.append(0.0)
        else:
            f1s.append(2 * precision * recall / (precision + recall))
    topk = min(5, n_classes)
    top5 = float(
        (logits.topk(topk, dim=1).indices == labels.unsqueeze(1)).any(dim=1).float().mean()
    )
    return {
        "accuracy": acc,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "top5": top5,
        "n": int(labels.numel()),
    }


def majority_metrics(labels: np.ndarray, majority: int, n_classes: int) -> dict[str, float]:
    pred = np.full_like(labels, majority)
    logits = torch.zeros(len(labels), n_classes)
    logits[torch.arange(len(labels)), torch.from_numpy(pred.astype(np.int64))] = 1.0
    return classification_metrics(
        logits, torch.from_numpy(labels.astype(np.int64)), n_classes
    )


class SbertLemmaHead(torch.nn.Module):
    """Map EEGNet tokens to frozen SBERT lemma gallery."""

    def __init__(self, in_dim: int, gallery: torch.Tensor):
        super().__init__()
        dim = int(gallery.size(1))
        self.proj = torch.nn.Linear(in_dim, dim)
        self.logit_scale = torch.nn.Parameter(torch.tensor(float(np.log(1.0 / 0.07))))
        self.register_buffer("gallery", gallery)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        query = F.normalize(self.proj(features), dim=-1)
        scale = self.logit_scale.exp().clamp(max=100.0)
        return scale * query @ self.gallery.T


def build_head(
    head_name: str,
    n_classes: int,
    lemmas: list[str],
    device: torch.device,
    in_dim: int,
):
    if head_name == "linear":
        return torch.nn.Linear(in_dim, n_classes).to(device), None
    from brain_qformer import FrozenSentenceEncoder

    text_encoder = FrozenSentenceEncoder(device=device)
    gallery = text_encoder.encode(lemmas).to(device)
    return SbertLemmaHead(in_dim, gallery).to(device), text_encoder


def train_head(
    head: torch.nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    n_classes: int,
) -> tuple[torch.nn.Module, dict[str, float], int]:
    dataset = TensorDataset(features, labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    best_bal = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    for epoch in range(1, epochs + 1):
        head.train()
        losses: list[float] = []
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = head(batch_x)
            loss = F.cross_entropy(logits, batch_y, weight=class_weights)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        head.eval()
        with torch.no_grad():
            val_logits = head(val_features)
            val_metrics = classification_metrics(val_logits, val_labels, n_classes)
            val_loss = float(
                F.cross_entropy(val_logits, val_labels, weight=class_weights).item()
            )
        print(
            f"Epoch {epoch:03d} | train CE {np.mean(losses):.4f} | "
            f"val CE {val_loss:.4f} | val acc {val_metrics['accuracy']:.4f} | "
            f"val bal-acc {val_metrics['balanced_accuracy']:.4f} | "
            f"val top5 {val_metrics['top5']:.4f}"
        )
        if val_metrics["balanced_accuracy"] > best_bal:
            best_bal = val_metrics["balanced_accuracy"]
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, best_val_metrics, best_epoch


def train_length_baseline(
    n_chars_train: torch.Tensor,
    y_train: torch.Tensor,
    class_weights: torch.Tensor,
    n_classes: int,
    device: torch.device,
) -> torch.nn.Module:
    head = torch.nn.Linear(1, n_classes).to(device)
    x_train = n_chars_train.unsqueeze(1).to(dtype=torch.float32)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=0.0)
    for _ in range(200):
        head.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(x_train), y_train, weight=class_weights)
        loss.backward()
        optimizer.step()
    head.eval()
    return head


class WordEpochDataset(Dataset):
    def __init__(
        self,
        eeg: torch.Tensor,
        labels: torch.Tensor,
        occurrence_ids: torch.Tensor,
    ):
        self.eeg = eeg
        self.labels = labels
        self.occurrence_ids = occurrence_ids

    def __len__(self) -> int:
        return int(self.labels.numel())

    def __getitem__(self, index: int):
        return self.eeg[index], self.labels[index], self.occurrence_ids[index]


class TwoViewOccurrenceSampler(Sampler[list[int]]):
    """Each batch: n_slots word occurrences × n_views subjects.

    Positives for EEG–EEG are rows that share ``(sentence, word)``, not lemma.
    """

    def __init__(
        self,
        occurrence_to_indices: dict[int, list[int]],
        n_slots: int = 16,
        n_views: int = 4,
        seed: int = 42,
    ):
        self.usable = {
            occ: idxs
            for occ, idxs in occurrence_to_indices.items()
            if len(idxs) >= n_views
        }
        if not self.usable:
            raise SystemExit(
                "No (sentence, word) occurrence has enough subjects for EEG–EEG batches."
            )
        self.n_slots = min(n_slots, len(self.usable))
        self.n_views = n_views
        self.rng = np.random.default_rng(seed)
        self.epoch_slots = list(self.usable.keys())

    def __len__(self) -> int:
        return max(1, len(self.usable) // self.n_slots)

    def __iter__(self):
        slots = self.epoch_slots[:]
        self.rng.shuffle(slots)
        for start in range(0, len(slots) - self.n_slots + 1, self.n_slots):
            batch: list[int] = []
            for occ in slots[start : start + self.n_slots]:
                idxs = self.usable[occ]
                chosen = self.rng.choice(idxs, size=self.n_views, replace=False)
                batch.extend(int(i) for i in chosen)
            yield batch


def occurrence_contrastive_loss(
    embeddings: torch.Tensor,
    occurrence_ids: torch.Tensor,
    logit_scale: torch.Tensor,
) -> torch.Tensor:
    """SupCon on L2-normalized 128-d; positives = same (sentence, word) slot."""
    return supervised_contrastive_loss(
        F.normalize(embeddings, dim=-1),
        occurrence_ids,
        logit_scale,
    )


def train_unfrozen_joint(
    encoder: EEGNetWordEncoder,
    head: torch.nn.Module,
    logit_scale: torch.nn.Parameter,
    train_dataset: WordEpochDataset,
    sampler: TwoViewOccurrenceSampler,
    class_weights: torch.Tensor,
    *,
    val_eegs: list[np.ndarray],
    val_labels: torch.Tensor,
    n_classes: int,
    epochs: int,
    lr: float,
    eegnet_lr: float,
    weight_decay: float,
    eeg_eeg_weight: float,
    encode_batch_size: int,
    device: torch.device,
) -> tuple[EEGNetWordEncoder, torch.nn.Module, dict[str, float], int]:
    loader = DataLoader(train_dataset, batch_sampler=sampler, num_workers=0)
    eegnet_params = [p for p in encoder.parameters() if p.requires_grad]
    head_params = [p for p in head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": eegnet_params, "lr": eegnet_lr},
            {"params": head_params, "lr": lr},
            {"params": [logit_scale], "lr": lr},
        ],
        weight_decay=weight_decay,
    )
    best_state = {
        "encoder": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
        "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        "logit_scale": logit_scale.detach().cpu().clone(),
    }
    best_bal = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    val_labels = val_labels.to(device)
    for epoch in range(1, epochs + 1):
        set_encoder_mode(encoder, True)
        head.train()
        ce_losses: list[float] = []
        eeg_losses: list[float] = []
        for batch_eeg, batch_y, batch_occ in loader:
            optimizer.zero_grad(set_to_none=True)
            batch_eeg = per_trial_zscore(batch_eeg.to(device, dtype=torch.float32))
            batch_y = batch_y.to(device)
            batch_occ = batch_occ.to(device)
            features = encoder(batch_eeg)
            loss_ce = F.cross_entropy(head(features), batch_y, weight=class_weights)
            loss_eeg = occurrence_contrastive_loss(features, batch_occ, logit_scale)
            loss = loss_ce + eeg_eeg_weight * loss_eeg
            loss.backward()
            optimizer.step()
            ce_losses.append(float(loss_ce.item()))
            eeg_losses.append(float(loss_eeg.item()))
        encoder.eval()
        head.eval()
        with torch.no_grad():
            val_z = encode_epochs(encoder, val_eegs, device, batch_size=encode_batch_size).to(
                device
            )
            val_logits = head(val_z)
            val_metrics = classification_metrics(val_logits, val_labels, n_classes)
            val_ce = float(F.cross_entropy(val_logits, val_labels, weight=class_weights).item())
        print(
            f"Epoch {epoch:03d} | train CE {np.mean(ce_losses):.4f} | "
            f"train EEG-EEG {np.mean(eeg_losses):.4f} | "
            f"val CE {val_ce:.4f} | val acc {val_metrics['accuracy']:.4f} | "
            f"val bal-acc {val_metrics['balanced_accuracy']:.4f} | "
            f"val top5 {val_metrics['top5']:.4f} | tau {float(logit_scale.exp()):.3f}"
        )
        if val_metrics["balanced_accuracy"] > best_bal:
            best_bal = val_metrics["balanced_accuracy"]
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            best_state = {
                "encoder": {
                    k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()
                },
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                "logit_scale": logit_scale.detach().cpu().clone(),
            }
    encoder.load_state_dict(best_state["encoder"])
    head.load_state_dict(best_state["head"])
    with torch.no_grad():
        logit_scale.copy_(best_state["logit_scale"].to(device=logit_scale.device))
    return encoder, head, best_val_metrics, best_epoch


def gate_verdict(
    val_metrics: dict[str, float],
    majority: dict[str, float],
    length: dict[str, float],
    n_classes: int,
) -> str:
    chance = 1.0 / max(n_classes, 1)
    beat_chance = val_metrics["balanced_accuracy"] >= max(BALANCED_ACC_BAR, 5 * chance)
    beat_majority = val_metrics["accuracy"] > majority["accuracy"] + 1e-6
    beat_length = val_metrics["balanced_accuracy"] > length["balanced_accuracy"] + 1e-6
    if beat_chance and beat_majority and beat_length:
        return (
            f"PASS — val balanced acc {val_metrics['balanced_accuracy']:.4f} "
            f"(bar {max(BALANCED_ACC_BAR, 5 * chance):.4f}), "
            "beats majority accuracy and length-only balanced acc"
        )
    return (
        f"FAIL — val balanced acc {val_metrics['balanced_accuracy']:.4f}; "
        f"majority acc {majority['accuracy']:.4f}; "
        f"length bal-acc {length['balanced_accuracy']:.4f}"
    )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device} | head={args.head} | unfreeze_eegnet={args.unfreeze_eegnet}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    vocab = load_vocab(args.vocab_json)
    lemmas: list[str] = list(vocab["lemmas"])
    n_classes = len(lemmas)
    lemma_ids = lemma_to_id(vocab)
    print(f"Vocab {args.vocab_json} | V={n_classes}")

    nlp, Doc = load_spacy(args.spacy_model)
    records = index_cache(args.cache_dir)
    splits = split_records(
        records,
        split=args.split,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        split_seed=args.split_seed,
    )
    print(
        f"Split {args.split} | train subjects={split_subjects(splits['train'])} | "
        f"val={split_subjects(splits['val'])} | test={split_subjects(splits['test'])}"
    )

    labeled = {
        name: collect_labeled_epochs(rows, nlp, Doc, lemma_ids)
        for name, rows in splits.items()
    }
    for name, payload in labeled.items():
        print(f"{name} in-vocab word epochs: {len(payload['label'])}")
        if name != "train" and not payload["label"]:
            raise SystemExit(f"No in-vocab epochs in {name} split.")

    encoder = EEGNetWordEncoder(
        embed_dim=args.embed_dim, dropout=args.dropout, normalize=False
    ).to(device)
    payload = torch.load(args.eegnet_init, map_location="cpu", weights_only=False)
    encoder.load_state_dict(extract_eegnet_state_dict(payload), strict=True)
    if args.unfreeze_eegnet:
        freeze_eegnet_batchnorm(encoder)
        print(
            f"Loaded EEGNet from {args.eegnet_init} | unfrozen conv/proj, "
            f"BN frozen | λ_EEG-EEG={args.eeg_eeg_weight:g} | "
            f"EEG–EEG positives = same (sentence, word), different subject"
        )
    else:
        freeze_eegnet(encoder)
        print(f"Loaded frozen EEGNet from {args.eegnet_init}")
        if args.eeg_eeg_weight and args.eeg_eeg_weight != 0:
            print("Note: EEG–EEG is skipped while EEGNet is frozen (no encoder gradients).")

    class_weights = inverse_sqrt_class_weights(labeled["train"]["label"], n_classes).to(device)
    majority_cls = int(Counter(labeled["train"]["label"]).most_common(1)[0][0])
    print(
        f"Majority train lemma={lemmas[majority_cls]!r} "
        f"p={Counter(labeled['train']['label'])[majority_cls] / len(labeled['train']['label']):.3f}"
    )

    head, _text_encoder = build_head(args.head, n_classes, lemmas, device, args.embed_dim)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logit_scale = torch.nn.Parameter(
        torch.tensor(np.log(1.0 / 0.07), dtype=torch.float32, device=device)
    )
    train_stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    unfrozen = bool(args.unfreeze_eegnet)

    if unfrozen:
        if args.head != "linear":
            raise SystemExit("Unfrozen EEGNet + EEG–EEG is implemented for --head linear only.")
        occ_train = [
            occurrence_id(s, t)
            for s, t in zip(
                labeled["train"]["sentence_index"], labeled["train"]["word_index"]
            )
        ]
        occ_to_idx: dict[int, list[int]] = defaultdict(list)
        seen_subjects: dict[int, set[str]] = defaultdict(set)
        for i, occ in enumerate(occ_train):
            sid = labeled["train"]["subject_id"][i]
            if sid in seen_subjects[occ]:
                continue
            seen_subjects[occ].add(sid)
            occ_to_idx[occ].append(i)
        n_multi = sum(1 for idxs in occ_to_idx.values() if len(idxs) >= args.n_views)
        print(
            f"EEG–EEG slots: {n_multi}/{len(occ_to_idx)} occurrences have "
            f"≥{args.n_views} subjects | batch {args.n_slots}×{args.n_views}"
        )
        train_eeg = torch.from_numpy(np.stack(labeled["train"]["eeg"], axis=0))
        train_ds = WordEpochDataset(
            train_eeg,
            torch.tensor(labeled["train"]["label"], dtype=torch.long),
            torch.tensor(occ_train, dtype=torch.long),
        )
        sampler = TwoViewOccurrenceSampler(
            occ_to_idx,
            n_slots=args.n_slots,
            n_views=args.n_views,
            seed=args.seed,
        )
        n_eegnet = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
        n_head = sum(p.numel() for p in head.parameters() if p.requires_grad)
        print(
            f"Trainable params: EEGNet {n_eegnet:,} @ lr={args.eegnet_lr:g} | "
            f"head {n_head:,} @ lr={args.lr:g}"
        )
        encoder, head, best_val, best_epoch = train_unfrozen_joint(
            encoder,
            head,
            logit_scale,
            train_ds,
            sampler,
            class_weights,
            val_eegs=labeled["val"]["eeg"],
            val_labels=torch.tensor(labeled["val"]["label"], dtype=torch.long),
            n_classes=n_classes,
            epochs=args.epochs,
            lr=args.lr,
            eegnet_lr=args.eegnet_lr,
            weight_decay=args.weight_decay,
            eeg_eeg_weight=args.eeg_eeg_weight,
            encode_batch_size=args.encode_batch_size,
            device=device,
        )
        encoder.eval()
        head.eval()
        encoded = {}
        with torch.no_grad():
            for name, payload in labeled.items():
                vectors = encode_epochs(
                    encoder, payload["eeg"], device, batch_size=args.encode_batch_size
                )
                encoded[name] = {
                    "z": vectors,
                    "y": torch.tensor(payload["label"], dtype=torch.long),
                    "n_chars": torch.tensor(payload["n_chars"], dtype=torch.float32),
                    "subject_id": payload["subject_id"],
                }
    else:
        encoded = {}
        for name, payload in labeled.items():
            vectors = encode_epochs(
                encoder, payload["eeg"], device, batch_size=args.encode_batch_size
            )
            encoded[name] = {
                "z": vectors,
                "y": torch.tensor(payload["label"], dtype=torch.long),
                "n_chars": torch.tensor(payload["n_chars"], dtype=torch.float32),
                "subject_id": payload["subject_id"],
            }
        train_stats = fit_subject_zscore(encoded["train"]["z"], encoded["train"]["subject_id"])
        for name in encoded:
            encoded[name]["z"] = subject_zscore_with_heldout(
                encoded[name]["z"], encoded[name]["subject_id"], train_stats
            )
        n_head = sum(p.numel() for p in head.parameters() if p.requires_grad)
        print(f"Trainable head params: {n_head:,}")
        head, best_val, best_epoch = train_head(
            head,
            encoded["train"]["z"].to(device),
            encoded["train"]["y"].to(device),
            class_weights,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            val_features=encoded["val"]["z"].to(device),
            val_labels=encoded["val"]["y"].to(device),
            n_classes=n_classes,
        )
        head.eval()

    length_head = train_length_baseline(
        encoded["train"]["n_chars"].to(device),
        encoded["train"]["y"].to(device),
        class_weights,
        n_classes,
        device,
    )
    split_metrics: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for name in ("train", "val", "test"):
            logits = head(encoded[name]["z"].to(device))
            split_metrics[name] = classification_metrics(
                logits, encoded[name]["y"].to(device), n_classes
            )
            split_metrics[name]["majority"] = majority_metrics(
                encoded[name]["y"].cpu().numpy(), majority_cls, n_classes
            )
            length_logits = length_head(encoded[name]["n_chars"].unsqueeze(1).to(device))
            split_metrics[name]["length"] = classification_metrics(
                length_logits, encoded[name]["y"].to(device), n_classes
            )

    verdict = gate_verdict(
        split_metrics["val"],
        split_metrics["val"]["majority"],
        split_metrics["val"]["length"],
        n_classes,
    )
    print("\n=== Decision ===")
    print(verdict)
    for name in ("train", "val", "test"):
        m = split_metrics[name]
        print(
            f"{name}: acc={m['accuracy']:.4f} bal={m['balanced_accuracy']:.4f} "
            f"macro-F1={m['macro_f1']:.4f} top5={m['top5']:.4f} n={m['n']} | "
            f"majority acc={m['majority']['accuracy']:.4f} | "
            f"length bal={m['length']['balanced_accuracy']:.4f}"
        )

    ckpt_path = args.checkpoint_dir / "best.pt"
    ckpt = {
        "head": head.state_dict(),
        "head_type": args.head,
        "epoch": best_epoch,
        "val_metrics": best_val,
        "vocab_json": str(args.vocab_json.resolve()),
        "lemmas": lemmas,
        "split": args.split,
        "unfreeze_eegnet": unfrozen,
        "eeg_eeg_weight": float(args.eeg_eeg_weight) if unfrozen else 0.0,
        "eeg_eeg_positives": "same (sentence_index, word_index), different subject",
        "eegnet_init": str(args.eegnet_init.resolve()),
        "subject_ids": sorted(train_stats),
        "eegnet_subject_mean": {sid: mean.cpu() for sid, (mean, _) in train_stats.items()},
        "eegnet_subject_std": {sid: std.cpu() for sid, (_, std) in train_stats.items()},
    }
    if unfrozen:
        ckpt["encoder"] = encoder.state_dict()
        ckpt["logit_scale"] = logit_scale.detach().cpu()
    torch.save(ckpt, ckpt_path)
    print(f"Saved {ckpt_path}")

    summary = {
        "head": args.head,
        "vocab_json": str(args.vocab_json.resolve()),
        "n_classes": n_classes,
        "chance_top1": 1.0 / n_classes,
        "best_epoch": best_epoch,
        "gate_verdict": verdict,
        "metrics": split_metrics,
        "checkpoint": str(ckpt_path.resolve()),
        "eegnet_init": str(args.eegnet_init.resolve()),
        "split": args.split,
        "unfreeze_eegnet": unfrozen,
        "eeg_eeg_weight": float(args.eeg_eeg_weight) if unfrozen else 0.0,
        "eeg_eeg_positives": "same (sentence_index, word_index), different subject",
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
