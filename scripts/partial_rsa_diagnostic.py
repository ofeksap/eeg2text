#!/usr/bin/env python3
"""Partial RSA on the shared split-half gallery (95 train / 30 held-out).

Tests whether GloVe / BERT-L12 / POS split-half held-out ρ_sem is bag/length:
same 125 all-18 unique texts as rsa_split_half, all-data subject z-score,
unique-text prototypes vs 9/9 split-half, raw and partial Spearman after
|Δ n_words|, |Δ n_chars|, |Δ n_content_words|. Label-shuffle perms on the
held-out 30 for both estimators.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import SampleKey, split_sample_keys
from eegnet import EEGNetWordEncoder
from lemma_vocab import content_lemmas_for_texts, load_spacy
from probe_sentence_signal import subject_zscore
from prototype_mapping import assign_texts, fmt, onesided_p, rsa_rho
from rsa_split_half import (
    cosine_rdm,
    fmt_summary,
    jsonable,
    masked_rdm,
    masked_rdm_list,
    merge_gallery_by_text,
    perm_report_from_nulls,
    permutation_null_means,
    rdm_subset_vec,
    rsa_triple,
    sentence_prototypes,
    spearman_fast,
    summarize,
    upper_tri,
)
from text_space_diagnostic import (
    BERT_LAYERS,
    BERT_MODEL,
    encode_bert_layers,
    encode_glove,
    encode_mpnet,
    fit_tfidf,
    parse_spaces,
    pos_strings,
    transform_tfidf,
)
from train_eegnet_probe import (
    WordLockedEegDataset,
    encode_dataset,
    extract_eegnet_state_dict,
    index_cache,
    unique_sentence_texts,
)

DEFAULT_SPACES = ("mpnet", "bert_l4", "bert_l12", "glove", "pos")
NUISANCES = ("n_words", "n_chars", "n_content_words")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Partial RSA of EEG vs text spaces, controlling bag/length nuisances.",
    )
    parser.add_argument("--cache-dir", type=Path, default=root / "datasets" / "cache_word_locked")
    parser.add_argument(
        "--eegnet-init",
        type=Path,
        default=root / "checkpoints" / "eegnet_semantic_global" / "best.pt",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=root / "reports" / "partial_rsa_diagnostic",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--perm-seed", type=int, default=0)
    parser.add_argument("--n-splits", type=int, default=50)
    parser.add_argument("--split-half-seed", type=int, default=0)
    parser.add_argument("--group-size", type=int, default=9)
    parser.add_argument("--encode-batch-size", type=int, default=8)
    parser.add_argument("--text-batch-size", type=int, default=16)
    parser.add_argument(
        "--spaces",
        type=str,
        default=",".join(DEFAULT_SPACES),
        help="Comma-separated spaces, or 'all' for the full diagnostic set.",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def diff_rdm(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    return np.abs(x[:, None] - x[None, :])


def residualize(y: np.ndarray, nuisance: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64).ravel()
    n = np.asarray(nuisance, dtype=np.float64)
    if n.ndim == 1:
        n = n[:, None]
    design = np.column_stack([np.ones(y.shape[0]), n])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return y - design @ coef


def partial_spearman(v_left: np.ndarray, v_right: np.ndarray, nuisance: np.ndarray) -> float:
    return spearman_fast(residualize(v_left, nuisance), residualize(v_right, nuisance))


def nuisance_design(rdms: dict[str, np.ndarray], mask: np.ndarray | None = None) -> np.ndarray:
    cols = []
    for name in NUISANCES:
        rdm = rdms[name]
        if mask is not None:
            rdm = rdm[np.ix_(mask, mask)]
        cols.append(upper_tri(rdm))
    return np.column_stack(cols)


def load_gallery_properties(
    merged: list[dict],
    path_for_sent: dict[int, Path],
) -> dict[str, np.ndarray]:
    nlp, doc_cls = load_spacy()
    n_words: list[float] = []
    n_chars: list[float] = []
    n_content: list[float] = []
    for item in merged:
        path = path_for_sent[item["sentence_indices"][0]]
        with np.load(path, allow_pickle=False) as payload:
            text = item["text"]
            if "word_texts" in payload.files:
                words = [str(w) for w in payload["word_texts"].tolist()]
            else:
                words = []
            length = float(int(payload["length"])) if "length" in payload.files else float(len(words))
        content = content_lemmas_for_texts(nlp, doc_cls, words) if words else []
        n_words.append(length)
        n_chars.append(float(len(text)))
        n_content.append(float(sum(row is not None for row in content)))
    return {
        "n_words": np.asarray(n_words, dtype=np.float64),
        "n_chars": np.asarray(n_chars, dtype=np.float64),
        "n_content_words": np.asarray(n_content, dtype=np.float64),
    }


def perm_unique(
    eeg: np.ndarray,
    text: np.ndarray,
    n_perm: int,
    seed: int,
    nuisance: np.ndarray | None = None,
) -> dict:
    v_e = upper_tri(cosine_rdm(eeg))
    v_t = upper_tri(cosine_rdm(text))
    if nuisance is None:
        observed = spearman_fast(v_e, v_t)
        v_e_use = v_e
    else:
        v_e_use = residualize(v_e, nuisance)
        observed = spearman_fast(v_e_use, residualize(v_t, nuisance))
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = rng.permutation(text.shape[0])
        v_tp = upper_tri(cosine_rdm(text[perm]))
        if nuisance is None:
            null[i] = spearman_fast(v_e_use, v_tp)
        else:
            null[i] = spearman_fast(v_e_use, residualize(v_tp, nuisance))
    return {
        "observed": float(observed),
        "n_permutations": n_perm,
        "null_mean": float(np.nanmean(null)) if n_perm else float("nan"),
        "null_sd": float(np.nanstd(null, ddof=1)) if n_perm > 1 else 0.0,
        "p_onesided": onesided_p(observed, null),
    }


def split_half_partial_observed(
    r_a_list: list[np.ndarray],
    r_b_list: list[np.ndarray],
    r_t: np.ndarray,
    nuisance: np.ndarray,
) -> dict:
    v_t = residualize(upper_tri(r_t), nuisance)
    a_vals: list[float] = []
    b_vals: list[float] = []
    for r_a, r_b in zip(r_a_list, r_b_list):
        a_vals.append(spearman_fast(residualize(upper_tri(r_a), nuisance), v_t))
        b_vals.append(spearman_fast(residualize(upper_tri(r_b), nuisance), v_t))
    return {
        "sem_A": summarize(a_vals),
        "sem_B": summarize(b_vals),
        "sem_mean": 0.5
        * (float(np.nanmean(a_vals)) + float(np.nanmean(b_vals))),
    }


def split_half_partial_null(
    r_a_list: list[np.ndarray],
    r_b_list: list[np.ndarray],
    r_t: np.ndarray,
    nuisance: np.ndarray,
    n_perm: int,
    seed: int,
    label: str = "",
) -> np.ndarray:
    ve_a = [residualize(upper_tri(r), nuisance) for r in r_a_list]
    ve_b = [residualize(upper_tri(r), nuisance) for r in r_b_list]
    n_items = r_t.shape[0]
    n_splits = len(r_a_list)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    prefix = f"{label} " if label else ""
    for p in range(n_perm):
        perm = rng.permutation(n_items)
        v_tp = residualize(upper_tri(r_t[np.ix_(perm, perm)]), nuisance)
        acc = 0.0
        for va, vb in zip(ve_a, ve_b):
            acc += 0.5 * (spearman_fast(va, v_tp) + spearman_fast(vb, v_tp))
        null[p] = acc / n_splits
        if (p + 1) % 500 == 0 or p == 0:
            print(f"{prefix}partial permutation {p + 1}/{n_perm}")
    return null


def encode_spaces(
    spaces: list[str],
    gallery_texts: list[str],
    train_fit_texts: list[str],
    device: torch.device,
    text_batch_size: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    by_space: dict[str, np.ndarray] = {}
    meta: dict[str, dict] = {}
    needed = list(dict.fromkeys(train_fit_texts + gallery_texts))
    index = {text: i for i, text in enumerate(needed)}

    if "mpnet" in spaces:
        print("Encoding mpnet")
        mat = encode_mpnet(needed, device)
        by_space["mpnet"] = mat
        meta["mpnet"] = {"kind": "frozen", "model": "all-mpnet-base-v2", "dim": int(mat.shape[1])}
        if device.type == "cuda":
            torch.cuda.empty_cache()

    bert_needed = [name for name in spaces if name in BERT_LAYERS]
    if bert_needed:
        layers = tuple(sorted({BERT_LAYERS[name] for name in bert_needed}))
        print(f"Encoding BERT {BERT_MODEL} layers {layers}")
        layer_mat = encode_bert_layers(needed, device, layers, batch_size=text_batch_size)
        for name in bert_needed:
            layer = BERT_LAYERS[name]
            by_space[name] = layer_mat[layer]
            meta[name] = {
                "kind": "frozen",
                "model": BERT_MODEL,
                "layer": layer,
                "dim": int(layer_mat[layer].shape[1]),
            }

    if "glove" in spaces:
        print("Encoding glove")
        mat = encode_glove(needed, device)
        by_space["glove"] = mat
        meta["glove"] = {
            "kind": "frozen",
            "model": "sentence-transformers/average_word_embeddings_glove.6B.300d",
            "dim": int(mat.shape[1]),
        }

    if "pos" in spaces:
        print("Fitting POS n-gram TF-IDF on EEGNet unique train texts")
        pos_needed = pos_strings(needed)
        pos_train = [pos_needed[index[text]] for text in train_fit_texts]
        vectorizer = fit_tfidf(pos_train, (1, 3))
        by_space["pos"] = transform_tfidf(vectorizer, pos_needed)
        meta["pos"] = {
            "kind": "train_tfidf",
            "features": "ud_pos_ngrams",
            "dim": int(by_space["pos"].shape[1]),
            "n_train_docs": len(train_fit_texts),
        }

    stacked = {}
    for name in spaces:
        rows = by_space[name]
        stacked[name] = np.stack([rows[index[text]] for text in gallery_texts], axis=0)
    return stacked, meta


def main() -> None:
    args = parse_args()
    supported = {"mpnet", "bert_l4", "bert_l8", "bert_l12", "glove", "pos"}
    spaces = [name for name in parse_spaces(args.spaces) if name in supported]
    if not spaces:
        raise SystemExit(
            f"No supported spaces in {args.spaces!r}. Choose from {sorted(supported)}"
        )
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    print(f"Spaces: {', '.join(spaces)}")
    if not args.eegnet_init.exists():
        raise SystemExit(f"EEGNet checkpoint not found: {args.eegnet_init}")
    if not args.cache_dir.exists():
        raise SystemExit(f"Cache not found: {args.cache_dir}")

    records = index_cache(args.cache_dir)
    keys = [SampleKey(subject_id, sent) for _, subject_id, sent in records]
    train_keys, val_keys, test_keys = split_sample_keys(
        keys,
        split="within_subject",
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    train_sents = {k.sentence_index for k in train_keys}
    val_sents = {k.sentence_index for k in val_keys}
    test_sents = {k.sentence_index for k in test_keys}
    heldout_sents = val_sents | test_sents
    print(
        f"Cache {args.cache_dir} | recordings={len(records)} | "
        f"split within_subject seed={args.split_seed}"
    )

    encoder = EEGNetWordEncoder(embed_dim=128, dropout=0.25, normalize=True).to(device)
    payload = torch.load(args.eegnet_init, map_location=device, weights_only=False)
    encoder.load_state_dict(extract_eegnet_state_dict(payload))
    encoder.eval()
    print(f"Loaded frozen EEGNet: {args.eegnet_init}")

    all_ds = WordLockedEegDataset(records, preload=False)
    vectors, subjects, sentences = encode_dataset(
        encoder, all_ds, device, batch_size=args.encode_batch_size
    )
    z_all = subject_zscore(np.asarray(vectors, dtype=np.float64), subjects)
    print(f"Encoded {vectors.shape[0]} recordings; all-data subject z-score")

    z_lookup_index: dict[tuple[str, int], np.ndarray] = {}
    subjects_per_sent: dict[int, set[str]] = defaultdict(set)
    path_for_sent: dict[int, Path] = {}
    for rec, z, subject_id, sent in zip(records, z_all, subjects, sentences):
        sid = str(subject_id)
        sent_idx = int(sent)
        z_lookup_index[(sid, sent_idx)] = np.asarray(z, dtype=np.float64)
        subjects_per_sent[sent_idx].add(sid)
        path_for_sent.setdefault(sent_idx, rec[0])
    all_subjects = sorted({str(s) for s in subjects.tolist()})
    n_subjects = len(all_subjects)
    if n_subjects != 2 * args.group_size:
        raise SystemExit(f"Need {2 * args.group_size} subjects, found {n_subjects}")
    full_indices = sorted(
        sent for sent, subs in subjects_per_sent.items() if len(subs) == n_subjects
    )
    gallery_texts, z_lookup, merged, gal_train_mask, gal_held_mask = merge_gallery_by_text(
        full_indices,
        path_for_sent,
        z_lookup_index,
        all_subjects,
        train_sents,
        heldout_sents,
    )
    n_gallery = len(gallery_texts)
    print(
        f"Shared gallery: {n_gallery} unique texts "
        f"(train={int(gal_train_mask.sum())} held-out={int(gal_held_mask.sum())} "
        f"mixed={int((~gal_train_mask & ~gal_held_mask).sum())})"
    )
    if int(gal_held_mask.sum()) < 3:
        raise SystemExit("Held-out gallery too small for RSA.")

    proto_all = sentence_prototypes(n_gallery, all_subjects, z_lookup)
    print(f"Unique-text EEG: mean over all {n_subjects} subjects (same z as split-half)")

    split_rdms: list[tuple[np.ndarray, np.ndarray]] = []
    rel_sp: list[float] = []
    for split_i in range(args.n_splits):
        rng = np.random.default_rng(args.split_half_seed + split_i)
        order = all_subjects[:]
        rng.shuffle(order)
        group_a = sorted(order[: args.group_size])
        group_b = sorted(order[args.group_size :])
        r_a = cosine_rdm(sentence_prototypes(n_gallery, group_a, z_lookup))
        r_b = cosine_rdm(sentence_prototypes(n_gallery, group_b, z_lookup))
        split_rdms.append((r_a, r_b))
        rel_sp.append(spearman_fast(upper_tri(r_a), upper_tri(r_b)))
    reliability = summarize(rel_sp)
    print(f"Split-half reliability (full gallery): {fmt_summary(reliability)}")
    r_a_held = masked_rdm_list([r for r, _ in split_rdms], gal_held_mask)
    r_b_held = masked_rdm_list([r for _, r in split_rdms], gal_held_mask)
    r_a_train = masked_rdm_list([r for r, _ in split_rdms], gal_train_mask)
    r_b_train = masked_rdm_list([r for _, r in split_rdms], gal_train_mask)

    text_by_sent = unique_sentence_texts(records)
    text_to_indices: dict[str, set[int]] = defaultdict(set)
    for sent, text in text_by_sent.items():
        if text:
            text_to_indices[text].add(int(sent))
    split_texts, n_mixed = assign_texts(text_to_indices, train_sents, val_sents, test_sents)
    print(
        f"POS/TF-IDF train-fit texts: {len(split_texts['train'])} EEGNet unique-train "
        f"(mixed-dropped={n_mixed})"
    )

    y_by_space, space_meta = encode_spaces(
        spaces,
        gallery_texts,
        split_texts["train"],
        device,
        args.text_batch_size,
    )

    props = load_gallery_properties(merged, path_for_sent)
    print("Nuisance scalars on gallery texts:")
    for name in NUISANCES:
        arr = props[name]
        print(f"  {name}: mean={arr.mean():.2f} sd={arr.std():.2f} min={arr.min():.0f} max={arr.max():.0f}")
    r_nuisance = {name: diff_rdm(props[name]) for name in NUISANCES}
    n_train = nuisance_design(r_nuisance, gal_train_mask)
    n_held = nuisance_design(r_nuisance, gal_held_mask)
    print("Nuisance RDM collinearity (held-out upper-tri Spearman)")
    for i, left in enumerate(NUISANCES):
        for right in NUISANCES[i + 1 :]:
            rho = spearman_fast(
                upper_tri(masked_rdm(r_nuisance[left], gal_held_mask)),
                upper_tri(masked_rdm(r_nuisance[right], gal_held_mask)),
            )
            print(f"  {left} vs {right}: {fmt(rho)}")

    proto_train = proto_all[gal_train_mask]
    proto_held = proto_all[gal_held_mask]

    print("\n===== Nuisance RSA ρ(R_EEG, R_property) =====")
    nuisance_rows: list[dict] = []
    for name in NUISANCES:
        r_n_full = r_nuisance[name]
        unique_tr = spearman_fast(
            upper_tri(cosine_rdm(proto_train)),
            upper_tri(masked_rdm(r_n_full, gal_train_mask)),
        )
        unique_ho = spearman_fast(
            upper_tri(cosine_rdm(proto_held)),
            upper_tri(masked_rdm(r_n_full, gal_held_mask)),
        )
        r_n_held = masked_rdm(r_n_full, gal_held_mask)
        r_n_tr = masked_rdm(r_n_full, gal_train_mask)
        ho_a, ho_b, tr_a, tr_b = [], [], [], []
        for r_a, r_b in zip(r_a_held, r_b_held):
            ho_a.append(spearman_fast(upper_tri(r_a), upper_tri(r_n_held)))
            ho_b.append(spearman_fast(upper_tri(r_b), upper_tri(r_n_held)))
        for r_a, r_b in zip(r_a_train, r_b_train):
            tr_a.append(spearman_fast(upper_tri(r_a), upper_tri(r_n_tr)))
            tr_b.append(spearman_fast(upper_tri(r_b), upper_tri(r_n_tr)))
        held_mean = 0.5 * (float(np.nanmean(ho_a)) + float(np.nanmean(ho_b)))
        row = {
            "nuisance": name,
            "unique_train": unique_tr,
            "unique_held": unique_ho,
            "split_half_train_mean": 0.5 * (float(np.nanmean(tr_a)) + float(np.nanmean(tr_b))),
            "split_half_held_mean": held_mean,
            "split_half_held_A": summarize(ho_a),
            "split_half_held_B": summarize(ho_b),
        }
        nuisance_rows.append(row)
        print(
            f"{name:16s} unique train {fmt(unique_tr)} held {fmt(unique_ho)} | "
            f"split-half held {fmt(held_mean)}"
        )

    space_rows: list[dict] = []
    print("\n===== Text spaces: raw and partial RSA on shared gallery =====")
    for si, name in enumerate(spaces):
        y = y_by_space[name]
        y_tr, y_ho = y[gal_train_mask], y[gal_held_mask]
        r_t = cosine_rdm(y)
        r_t_held = masked_rdm(r_t, gal_held_mask)
        unique_raw_tr = rsa_rho(proto_train, y_tr)
        unique_raw_ho = rsa_rho(proto_held, y_ho)
        unique_part_tr = partial_spearman(
            upper_tri(cosine_rdm(proto_train)),
            upper_tri(cosine_rdm(y_tr)),
            n_train,
        )
        unique_part_ho = partial_spearman(
            upper_tri(cosine_rdm(proto_held)),
            upper_tri(cosine_rdm(y_ho)),
            n_held,
        )
        unique_raw_perm = perm_unique(
            proto_held, y_ho, args.n_permutations, args.perm_seed + 31 * si
        )
        unique_part_perm = perm_unique(
            proto_held,
            y_ho,
            args.n_permutations,
            args.perm_seed + 1000 + 31 * si,
            nuisance=n_held,
        )

        ho_a, ho_b, tr_a, tr_b = [], [], [], []
        vec_t_tr = rdm_subset_vec(r_t, gal_train_mask)
        vec_t_h = rdm_subset_vec(r_t, gal_held_mask)
        for r_a, r_b in split_rdms:
            if vec_t_tr is not None:
                tr = rsa_triple(
                    rdm_subset_vec(r_a, gal_train_mask),
                    rdm_subset_vec(r_b, gal_train_mask),
                    vec_t_tr,
                )
                tr_a.append(tr["rho_semantic_A"]["spearman"])
                tr_b.append(tr["rho_semantic_B"]["spearman"])
            if vec_t_h is not None:
                ho = rsa_triple(
                    rdm_subset_vec(r_a, gal_held_mask),
                    rdm_subset_vec(r_b, gal_held_mask),
                    vec_t_h,
                )
                ho_a.append(ho["rho_semantic_A"]["spearman"])
                ho_b.append(ho["rho_semantic_B"]["spearman"])
        split_raw = {
            "train_A": summarize(tr_a),
            "train_B": summarize(tr_b),
            "held_A": summarize(ho_a),
            "held_B": summarize(ho_b),
            "held_mean": 0.5 * (float(np.nanmean(ho_a)) + float(np.nanmean(ho_b))),
        }
        split_part = split_half_partial_observed(r_a_held, r_b_held, r_t_held, n_held)
        split_part_train = split_half_partial_observed(r_a_train, r_b_train, masked_rdm(r_t, gal_train_mask), n_train)

        print(f"\n-- {name} --")
        print(
            f"unique-text raw    train {fmt(unique_raw_tr)} held {fmt(unique_raw_ho)} "
            f"p={fmt(unique_raw_perm['p_onesided'])}"
        )
        print(
            f"unique-text partial train {fmt(unique_part_tr)} held {fmt(unique_part_ho)} "
            f"p={fmt(unique_part_perm['p_onesided'])}"
        )
        train_raw_mean = 0.5 * (
            float(split_raw["train_A"]["mean"] if split_raw["train_A"]["mean"] is not None else np.nan)
            + float(split_raw["train_B"]["mean"] if split_raw["train_B"]["mean"] is not None else np.nan)
        )
        print(
            f"split-half raw     train {fmt(train_raw_mean)} "
            f"held {fmt(split_raw['held_mean'])}"
        )
        print(
            f"split-half partial train {fmt(split_part_train['sem_mean'])} "
            f"held {fmt(split_part['sem_mean'])}"
        )

        print(f"split-half raw perms n={args.n_permutations} ({name} held-out)")
        raw_nulls = permutation_null_means(
            r_a_held,
            r_b_held,
            r_t_held,
            args.n_permutations,
            args.perm_seed + 2000 + 31 * si,
            label=f"{name} raw",
        )
        raw_perm_report = perm_report_from_nulls(
            {
                "rho_reliability": summarize(
                    [
                        spearman_fast(upper_tri(a), upper_tri(b))
                        for a, b in zip(r_a_held, r_b_held)
                    ]
                ),
                "rho_semantic_A": split_raw["held_A"],
                "rho_semantic_B": split_raw["held_B"],
            },
            raw_nulls,
            args.n_permutations,
            args.perm_seed + 2000 + 31 * si,
        )
        part_null = split_half_partial_null(
            r_a_held,
            r_b_held,
            r_t_held,
            n_held,
            args.n_permutations,
            args.perm_seed + 3000 + 31 * si,
            label=f"{name} partial",
        )
        part_p = onesided_p(split_part["sem_mean"], part_null)
        print(
            f"  raw held p_A={fmt(raw_perm_report['p_onesided']['rho_semantic_A'])} "
            f"p_B={fmt(raw_perm_report['p_onesided']['rho_semantic_B'])} | "
            f"partial held p={fmt(part_p)} "
            f"null {fmt(float(np.nanmean(part_null)))}±{fmt(float(np.nanstd(part_null, ddof=1)))}"
        )

        space_rows.append(
            {
                "space": name,
                "dim": space_meta[name]["dim"],
                "unique_raw_train": unique_raw_tr,
                "unique_raw_held": unique_raw_ho,
                "unique_partial_train": unique_part_tr,
                "unique_partial_held": unique_part_ho,
                "unique_raw_perm": unique_raw_perm,
                "unique_partial_perm": unique_part_perm,
                "split_half_raw": split_raw,
                "split_half_partial_held": split_part,
                "split_half_partial_train": split_part_train,
                "split_half_raw_perm": {
                    "p_semantic_A": raw_perm_report["p_onesided"]["rho_semantic_A"],
                    "p_semantic_B": raw_perm_report["p_onesided"]["rho_semantic_B"],
                    "null_mean_A": raw_perm_report["null_mean"]["rho_semantic_A"],
                    "null_mean_B": raw_perm_report["null_mean"]["rho_semantic_B"],
                },
                "split_half_partial_perm": {
                    "p_onesided": part_p,
                    "null_mean": float(np.nanmean(part_null)),
                    "null_sd": float(np.nanstd(part_null, ddof=1)),
                    "n_permutations": args.n_permutations,
                },
            }
        )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.report_dir / "table.csv"
    with table_path.open("w", encoding="utf-8") as handle:
        handle.write(
            "space,unique_raw_train,unique_raw_held,unique_raw_p,"
            "unique_partial_held,unique_partial_p,"
            "split_raw_held,split_raw_p_A,split_partial_held,split_partial_p\n"
        )
        for row in space_rows:
            handle.write(
                f"{row['space']},{row['unique_raw_train']},{row['unique_raw_held']},"
                f"{row['unique_raw_perm']['p_onesided']},"
                f"{row['unique_partial_held']},{row['unique_partial_perm']['p_onesided']},"
                f"{row['split_half_raw']['held_mean']},"
                f"{row['split_half_raw_perm']['p_semantic_A']},"
                f"{row['split_half_partial_held']['sem_mean']},"
                f"{row['split_half_partial_perm']['p_onesided']}\n"
            )
    print(f"Wrote {table_path}")

    nuis_path = args.report_dir / "nuisance_table.csv"
    with nuis_path.open("w", encoding="utf-8") as handle:
        handle.write("nuisance,unique_train,unique_held,split_half_train,split_half_held\n")
        for row in nuisance_rows:
            handle.write(
                f"{row['nuisance']},{row['unique_train']},{row['unique_held']},"
                f"{row['split_half_train_mean']},{row['split_half_held_mean']}\n"
            )
    print(f"Wrote {nuis_path}")

    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    labels = [row["space"] for row in space_rows]
    idx = np.arange(len(labels))
    width = 0.2
    ax.bar(idx - 1.5 * width, [row["unique_raw_held"] for row in space_rows], width, label="unique-text raw", color="0.25")
    ax.bar(idx - 0.5 * width, [row["split_half_raw"]["held_mean"] for row in space_rows], width, label="split-half raw", color="0.50")
    ax.bar(idx + 0.5 * width, [row["unique_partial_held"] for row in space_rows], width, label="unique-text partial", color="0.70")
    ax.bar(
        idx + 1.5 * width,
        [row["split_half_partial_held"]["sem_mean"] for row in space_rows],
        width,
        label="split-half partial",
        color="0.88",
        edgecolor="0.4",
    )
    words_held = next(r["split_half_held_mean"] for r in nuisance_rows if r["nuisance"] == "n_words")
    ax.axhline(words_held, color="0.35", linestyle="--", linewidth=1.0, label=f"split-half ρ(R_EEG, R_words)={words_held:.3f}")
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Held-out Spearman RSA (shared 30 texts)")
    ax.set_title("Raw vs partial RSA on the all-18 unique-text gallery")
    ax.axhline(0.0, color="0.7", linewidth=0.8)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    plot_path = args.report_dir / "rsa_partial.png"
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)
    print(f"Wrote {plot_path}")

    print("\n===== Summary =====")
    print(
        f"{'space':<10} {'u_raw':>8} {'u_part':>8} {'sh_raw':>8} {'sh_part':>8} "
        f"{'u_p':>7} {'sh_p':>7}"
    )
    for row in space_rows:
        print(
            f"{row['space']:<10} {fmt(row['unique_raw_held']):>8} "
            f"{fmt(row['unique_partial_held']):>8} "
            f"{fmt(row['split_half_raw']['held_mean']):>8} "
            f"{fmt(row['split_half_partial_held']['sem_mean']):>8} "
            f"{fmt(row['unique_raw_perm']['p_onesided']):>7} "
            f"{fmt(row['split_half_partial_perm']['p_onesided']):>7}"
        )

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "eegnet_init": str(args.eegnet_init.resolve()),
        "cache_dir": str(args.cache_dir.resolve()),
        "gallery": {
            "n_texts": n_gallery,
            "n_train": int(gal_train_mask.sum()),
            "n_held_out": int(gal_held_mask.sum()),
            "n_subjects": n_subjects,
            "zscore": "all_data_subject",
            "unique_text_eeg": "mean_over_all_subjects",
        },
        "nuisances": list(NUISANCES),
        "nuisance_rdm": "|x_i - x_j|",
        "partial": "Spearman of OLS residuals of both RDM vectors on nuisance upper-tris",
        "n_permutations": args.n_permutations,
        "split_half_reliability_full": reliability,
        "space_meta": space_meta,
        "nuisance_rsa": nuisance_rows,
        "spaces": space_rows,
    }
    json_path = args.report_dir / "results.json"
    json_path.write_text(json.dumps(jsonable(report), indent=2), encoding="utf-8")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
