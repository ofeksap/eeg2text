#!/usr/bin/env python3
"""Frozen EEGNet occurrence probe (no training, no CLIP, no lemma CE).

AUROC = P(cosine same (sentence, word), different subject
          > cosine different (sentence, word), different subject).

Also reports the harder negative: same sentence, different word position.
That separates sentence-template leakage from word-instance identity.

Chance AUROC = 0.5. Gate (same as sentence probe): z-AUROC ≥ 0.65.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from eegnet import EEGNetWordEncoder, per_trial_zscore
from lemma_vocab import DEFAULT_SPLIT, index_cache, split_records, split_subjects
from probe_sentence_signal import binary_auroc, l2_normalize, subject_zscore
from train_eegnet_probe import extract_eegnet_state_dict
from train_lemma_probe import occurrence_id

MAX_NEG_PAIRS = 200_000
NN_CHUNK = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Frozen EEGNet: occurrence-level EEG–EEG AUROC (no training).",
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument(
        "--eegnet-init",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "checkpoints"
        / "eegnet_probe"
        / "best.pt",
    )
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--encode-batch-size", type=int, default=256)
    parser.add_argument("--max-neg-pairs", type=int, default=MAX_NEG_PAIRS)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


@torch.no_grad()
def encode_word_tokens(
    encoder: EEGNetWordEncoder,
    records: list[tuple[Path, str, int]],
    device: torch.device,
    batch_size: int,
) -> dict[str, np.ndarray]:
    encoder.eval()
    chunks: list[np.ndarray] = []
    subjects: list[str] = []
    sentences: list[int] = []
    words: list[int] = []
    buf: list[np.ndarray] = []

    def flush() -> None:
        if not buf:
            return
        batch = torch.from_numpy(np.stack(buf, axis=0)).to(device)
        batch = per_trial_zscore(batch)
        chunks.append(encoder(batch).cpu().numpy().astype(np.float32))
        buf.clear()

    for path, subject_id, sentence_index in tqdm(records, desc="encode word tokens"):
        with np.load(path, allow_pickle=False) as payload:
            eeg = payload["eeg"].astype(np.float32)
        for word_i in range(int(eeg.shape[0])):
            buf.append(np.ascontiguousarray(eeg[word_i]))
            subjects.append(subject_id)
            sentences.append(int(sentence_index))
            words.append(int(word_i))
            if len(buf) >= batch_size:
                flush()
    flush()
    if not chunks:
        raise SystemExit("No word epochs encoded.")
    return {
        "z": np.concatenate(chunks, axis=0),
        "subject_id": np.asarray(subjects),
        "sentence_index": np.asarray(sentences, dtype=np.int64),
        "word_index": np.asarray(words, dtype=np.int64),
    }


def _group_indices(keys: np.ndarray) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for i, key in enumerate(keys.tolist()):
        groups[int(key)].append(i)
    return groups


def _cosine_pairs(z: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    if pairs.size == 0:
        return np.empty(0, dtype=np.float64)
    left = z[pairs[:, 0]]
    right = z[pairs[:, 1]]
    return np.einsum("nd,nd->n", left, right).astype(np.float64)


def _cross_subject_pairs(groups: dict[int, list[int]], subjects: np.ndarray) -> np.ndarray:
    pairs: list[tuple[int, int]] = []
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                i, j = idxs[a], idxs[b]
                if subjects[i] != subjects[j]:
                    pairs.append((i, j))
    if not pairs:
        return np.empty((0, 2), dtype=np.int64)
    return np.asarray(pairs, dtype=np.int64)


def _sample_neg_pairs(
    occ: np.ndarray,
    subjects: np.ndarray,
    n_pairs: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(occ.size)
    out: list[tuple[int, int]] = []
    attempts = 0
    limit = max(n_pairs * 20, n_pairs)
    while len(out) < n_pairs and attempts < limit:
        attempts += 1
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        if i == j:
            continue
        if i > j:
            i, j = j, i
        if occ[i] == occ[j] or subjects[i] == subjects[j]:
            continue
        out.append((i, j))
    if not out:
        return np.empty((0, 2), dtype=np.int64)
    return np.unique(np.asarray(out, dtype=np.int64), axis=0)[:n_pairs]


def _same_sentence_other_word_pairs(
    sentences: np.ndarray,
    words: np.ndarray,
    subjects: np.ndarray,
    n_pairs: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    groups = [
        idxs
        for idxs in _group_indices(sentences).values()
        if len(idxs) >= 2
    ]
    if not groups:
        return np.empty((0, 2), dtype=np.int64)
    out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    attempts = 0
    limit = max(n_pairs * 40, n_pairs)
    while len(out) < n_pairs and attempts < limit:
        attempts += 1
        idxs = groups[int(rng.integers(0, len(groups)))]
        if len(idxs) < 2:
            continue
        a, b = (int(x) for x in rng.choice(idxs, size=2, replace=False))
        if subjects[a] == subjects[b] or words[a] == words[b]:
            continue
        pair = (a, b) if a < b else (b, a)
        if pair in seen:
            continue
        seen.add(pair)
        out.append(pair)
    if not out:
        return np.empty((0, 2), dtype=np.int64)
    return np.asarray(out, dtype=np.int64)


def cross_subject_nn(
    z: np.ndarray,
    subjects: np.ndarray,
    labels: np.ndarray,
    chunk: int = NN_CHUNK,
    max_queries: int = 4000,
    seed: int = 42,
) -> tuple[float, int]:
    n = int(z.shape[0])
    rng = np.random.default_rng(seed)
    queries = (
        rng.choice(n, size=max_queries, replace=False)
        if n > max_queries
        else np.arange(n)
    )
    correct = 0
    total = 0
    unique_subj = np.unique(subjects)
    subj_to_idx = {sid: np.flatnonzero(subjects == sid) for sid in unique_subj}
    for start in range(0, len(queries), chunk):
        qs = queries[start : start + chunk]
        sims = z[qs] @ z.T
        for row, q in enumerate(qs.tolist()):
            sims[row, subj_to_idx[subjects[q]]] = -np.inf
            nn = int(np.argmax(sims[row]))
            total += 1
            if labels[nn] == labels[q]:
                correct += 1
    return (correct / total if total else float("nan")), total


def occurrence_stats(
    z: np.ndarray,
    subjects: np.ndarray,
    sentences: np.ndarray,
    words: np.ndarray,
    *,
    max_neg_pairs: int,
    seed: int,
) -> dict[str, float | int]:
    z = l2_normalize(z.astype(np.float32), axis=1)
    occ = np.asarray(
        [occurrence_id(int(s), int(t)) for s, t in zip(sentences.tolist(), words.tolist())],
        dtype=np.int64,
    )
    pos_pairs = _cross_subject_pairs(_group_indices(occ), subjects)
    neg_pairs = _sample_neg_pairs(occ, subjects, max_neg_pairs, seed)
    hard_pairs = _same_sentence_other_word_pairs(
        sentences, words, subjects, max_neg_pairs, seed + 1
    )
    pos = _cosine_pairs(z, pos_pairs)
    neg = _cosine_pairs(z, neg_pairs)
    hard = _cosine_pairs(z, hard_pairs)
    nn_top1, nn_n = cross_subject_nn(z, subjects, occ)
    n_occ = int(len(set(occ.tolist())))
    return {
        "n_tokens": int(z.shape[0]),
        "n_unique_occurrences": n_occ,
        "n_pos_pairs": int(pos.size),
        "n_neg_pairs": int(neg.size),
        "n_hard_neg_pairs": int(hard.size),
        "mean_cosine_same_occurrence": float(pos.mean()) if pos.size else float("nan"),
        "mean_cosine_diff_occurrence": float(neg.mean()) if neg.size else float("nan"),
        "mean_cosine_same_sentence_other_word": (
            float(hard.mean()) if hard.size else float("nan")
        ),
        "auroc_vs_diff_occurrence": binary_auroc(pos, neg),
        "auroc_vs_same_sentence_other_word": binary_auroc(pos, hard),
        "cross_subject_nn_top1": nn_top1,
        "cross_subject_nn_chance": (1.0 / n_occ) if n_occ else float("nan"),
        "cross_subject_nn_n": nn_n,
    }


def occurrence_gate(z_auroc: float) -> str:
    if np.isnan(z_auroc):
        return "inconclusive (empty pairs)"
    if z_auroc >= 0.65:
        return (
            f"PASS — occurrence signal detectable (z-AUROC {z_auroc:.3f}); "
            "word tokens align across subjects for the same (sentence, word)"
        )
    if z_auroc >= 0.55:
        return f"WEAK — some occurrence signal (z-AUROC {z_auroc:.3f})"
    return (
        f"FAIL — near chance (z-AUROC {z_auroc:.3f}); "
        "word tokens do not align across subjects"
    )


def mask_records(
    encoded: dict[str, np.ndarray],
    records: list[tuple[Path, str, int]],
) -> dict[str, np.ndarray]:
    keep = {(subject_id, sent) for _, subject_id, sent in records}
    flags = np.array(
        [
            (str(sid), int(sent)) in keep
            for sid, sent in zip(
                encoded["subject_id"].tolist(), encoded["sentence_index"].tolist()
            )
        ]
    )
    return {key: value[flags] for key, value in encoded.items()}


def probe_split(
    name: str,
    encoded: dict[str, np.ndarray],
    max_neg_pairs: int,
    seed: int,
) -> dict:
    print(f"\n===== {name} (n={encoded['z'].shape[0]}) =====")
    raw = occurrence_stats(
        encoded["z"],
        encoded["subject_id"],
        encoded["sentence_index"],
        encoded["word_index"],
        max_neg_pairs=max_neg_pairs,
        seed=seed,
    )
    z_vec = subject_zscore(encoded["z"], encoded["subject_id"])
    zscored = occurrence_stats(
        z_vec,
        encoded["subject_id"],
        encoded["sentence_index"],
        encoded["word_index"],
        max_neg_pairs=max_neg_pairs,
        seed=seed,
    )
    verdict = occurrence_gate(float(zscored["auroc_vs_diff_occurrence"]))
    print(
        f"raw AUROC {raw['auroc_vs_diff_occurrence']:.4f} | "
        f"z-AUROC {zscored['auroc_vs_diff_occurrence']:.4f} | "
        f"z-AUROC vs same-sentence other-word "
        f"{zscored['auroc_vs_same_sentence_other_word']:.4f}"
    )
    print(
        f"NN@1 {zscored['cross_subject_nn_top1']:.4f} vs chance "
        f"{zscored['cross_subject_nn_chance']:.4f} | {verdict}"
    )
    return {
        "raw": raw,
        "subject_zscore": zscored,
        "gate_verdict_subject_zscore": verdict,
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    records = index_cache(args.cache_dir)
    print(f"Cache {args.cache_dir} | recordings={len(records)}")

    encoder = EEGNetWordEncoder(
        embed_dim=args.embed_dim, dropout=args.dropout, normalize=False
    ).to(device)
    payload = torch.load(args.eegnet_init, map_location="cpu", weights_only=False)
    encoder.load_state_dict(extract_eegnet_state_dict(payload), strict=True)
    encoder.eval()
    print(f"Loaded frozen EEGNet from {args.eegnet_init}")

    encoded = encode_word_tokens(
        encoder, records, device, batch_size=args.encode_batch_size
    )
    print(f"Encoded {encoded['z'].shape[0]} word tokens, dim={encoded['z'].shape[1]}")

    held = split_records(
        records,
        split=DEFAULT_SPLIT,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        split_seed=args.split_seed,
    )
    within = split_records(
        records,
        split="within_subject",
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        split_seed=args.split_seed,
    )
    print(
        f"held_out_subjects val+test people={split_subjects(held['val'] + held['test'])}"
    )

    splits = {
        "all": encoded,
        "held_out_subjects_val_test": mask_records(
            encoded, held["val"] + held["test"]
        ),
        "within_subject_val_test": mask_records(
            encoded, within["val"] + within["test"]
        ),
    }
    split_stats = {
        name: probe_split(name, payload, args.max_neg_pairs, args.seed)
        for name, payload in splits.items()
    }
    primary = split_stats["held_out_subjects_val_test"]
    print("\n=== Decision ===")
    print("Primary gate = subject-z-scored AUROC on held-out subjects, same sentences.")
    print("Primary:", primary["gate_verdict_subject_zscore"])

    summary = {
        "eegnet_init": str(args.eegnet_init.resolve()),
        "n_tokens": int(encoded["z"].shape[0]),
        "primary_split": "held_out_subjects_val_test",
        "gate_verdict_subject_zscore": primary["gate_verdict_subject_zscore"],
        "splits": split_stats,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
