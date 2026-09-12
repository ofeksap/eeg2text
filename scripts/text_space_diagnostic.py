#!/usr/bin/env python3
"""Text-space RSA diagnostic, then Ridge/PLS on promising spaces.

Frozen EEGNet is encoded once. Held-out question: ρ(R_EEG, R_text) for
MPNet, BERT layers, GloVe, TF-IDF, and POS n-grams — unique-text prototypes
and 9/9 split-half galleries. Mapping follows only for spaces that pass the
val unique-text gate (plus MPNet and one lexical/syntax contrast).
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
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from dataset import SampleKey, split_sample_keys
from eegnet import EEGNetWordEncoder
from lemma_vocab import load_spacy
from probe_sentence_signal import subject_zscore
from prototype_mapping import (
    apply_subject_zscore_np,
    assign_texts,
    fit_pls,
    fit_ridge,
    fit_subject_zscore_np,
    fmt,
    onesided_p,
    prototypes_for_texts,
    rsa_rho,
    split_metrics,
)
from rsa_split_half import (
    cosine_rdm,
    fmt_summary,
    jsonable,
    merge_gallery_by_text,
    rdm_subset_vec,
    rsa_triple,
    sentence_prototypes,
    spearman_fast,
    summarize,
    upper_tri,
)
from train_eegnet_probe import (
    WordLockedEegDataset,
    encode_dataset,
    extract_eegnet_state_dict,
    index_cache,
    unique_sentence_texts,
)

ALL_SPACES = (
    "mpnet",
    "bert_l4",
    "bert_l8",
    "bert_l12",
    "glove",
    "tfidf",
    "pos",
)
BERT_LAYERS = {"bert_l4": 4, "bert_l8": 8, "bert_l12": 12}
SPARSE_SPACES = frozenset({"tfidf", "pos"})
BERT_MODEL = "bert-base-uncased"
GLOVE_MODEL = "sentence-transformers/average_word_embeddings_glove.6B.300d"


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Text-space RSA diagnostic + Ridge/PLS on promising spaces.",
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
        default=root / "reports" / "text_space_diagnostic",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pca-dims", type=str, default="16,32,64")
    parser.add_argument("--n-permutations", type=int, default=500)
    parser.add_argument("--perm-seed", type=int, default=0)
    parser.add_argument("--n-splits", type=int, default=50)
    parser.add_argument("--split-half-seed", type=int, default=0)
    parser.add_argument("--group-size", type=int, default=9)
    parser.add_argument("--encode-batch-size", type=int, default=8)
    parser.add_argument("--text-batch-size", type=int, default=16)
    parser.add_argument(
        "--spaces",
        type=str,
        default="all",
        help="Comma-separated space names, or 'all'.",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def parse_spaces(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(ALL_SPACES)
    names = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [name for name in names if name not in ALL_SPACES]
    if unknown:
        raise SystemExit(f"Unknown --spaces: {unknown}. Choose from {ALL_SPACES}")
    return names


def encode_mpnet(texts: list[str], device: torch.device) -> np.ndarray:
    from brain_qformer import FrozenSentenceEncoder

    encoder = FrozenSentenceEncoder(device=device)
    return encoder.encode(texts).cpu().numpy().astype(np.float64)


def encode_glove(texts: list[str], device: torch.device) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(GLOVE_MODEL, device=str(device))
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float64)


def encode_bert_layers(
    texts: list[str],
    device: torch.device,
    layers: tuple[int, ...],
    batch_size: int,
) -> dict[int, np.ndarray]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)
    model = AutoModel.from_pretrained(BERT_MODEL, output_hidden_states=True)
    model.to(device)
    model.eval()
    buckets: dict[int, list[np.ndarray]] = {layer: [] for layer in layers}
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            tok = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            tok = {key: value.to(device) for key, value in tok.items()}
            hidden = model(**tok).hidden_states
            input_ids = tok["input_ids"]
            special = (
                (input_ids == cls_id)
                | (input_ids == sep_id)
                | (input_ids == pad_id)
            )
            keep = (~special).unsqueeze(-1).to(dtype=hidden[1].dtype)
            denom = keep.sum(dim=1).clamp(min=1.0)
            for layer in layers:
                pooled = (hidden[layer] * keep).sum(dim=1) / denom
                buckets[layer].append(pooled.cpu().numpy().astype(np.float64))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {layer: np.concatenate(chunks, axis=0) for layer, chunks in buckets.items()}


def pos_strings(texts: list[str]) -> list[str]:
    nlp, _doc_cls = load_spacy()
    out: list[str] = []
    for text in texts:
        doc = nlp(text)
        tags = [token.pos_ for token in doc if not token.is_space]
        out.append(" ".join(tags) if tags else "X")
    return out


def fit_tfidf(train_texts: list[str], ngram_range: tuple[int, int]) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=1, lowercase=True)
    vectorizer.fit(train_texts)
    return vectorizer


def transform_tfidf(vectorizer: TfidfVectorizer, texts: list[str]) -> np.ndarray:
    return np.asarray(vectorizer.transform(texts).toarray(), dtype=np.float64)


def build_space_matrix(
    name: str,
    texts: list[str],
    packed: dict,
) -> np.ndarray:
    index = packed["index"]
    rows = packed["by_space"][name]
    return np.stack([rows[index[text]] for text in texts], axis=0)


def perm_unique_text_rsa(
    eeg: np.ndarray,
    text: np.ndarray,
    n_perm: int,
    seed: int,
) -> dict:
    observed = rsa_rho(eeg, text)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = rng.permutation(text.shape[0])
        null[i] = rsa_rho(eeg, text[perm])
    return {
        "observed": observed,
        "n_permutations": n_perm,
        "null_mean": float(np.nanmean(null)) if n_perm else float("nan"),
        "null_sd": float(np.nanstd(null, ddof=1)) if n_perm > 1 else 0.0,
        "p_onesided": onesided_p(observed, null),
    }


def select_promising(rsa_rows: list[dict]) -> list[str]:
    by_name = {row["space"]: row for row in rsa_rows}
    if "mpnet" not in by_name:
        ranked = sorted(
            rsa_rows,
            key=lambda row: (
                row["unique_text"]["val"]
                if np.isfinite(row["unique_text"]["val"])
                else -np.inf
            ),
            reverse=True,
        )
        return [ranked[0]["space"]] if ranked else []
    mpnet_val = by_name["mpnet"]["unique_text"]["val"]
    if not np.isfinite(mpnet_val):
        mpnet_val = float("-inf")
    selected = ["mpnet"]
    others = [row for row in rsa_rows if row["space"] != "mpnet"]
    for row in others:
        val_rho = row["unique_text"]["val"]
        if np.isfinite(val_rho) and val_rho >= mpnet_val - 0.01:
            selected.append(row["space"])
    if selected == ["mpnet"] and others:
        best = max(
            others,
            key=lambda row: (
                row["unique_text"]["val"]
                if np.isfinite(row["unique_text"]["val"])
                else -np.inf
            ),
        )
        selected.append(best["space"])
    return selected


def fit_reducer(y_train: np.ndarray, k: int, sparse_space: bool, seed: int):
    n_comp = int(min(k, y_train.shape[0] - 1, y_train.shape[1]))
    n_comp = max(1, n_comp)
    if sparse_space:
        model = TruncatedSVD(n_components=n_comp, random_state=seed)
    else:
        model = PCA(n_components=n_comp, random_state=seed)
    model.fit(y_train)
    explained = float(np.sum(getattr(model, "explained_variance_ratio_", [np.nan])))
    return model, n_comp, explained


def main() -> None:
    args = parse_args()
    spaces = parse_spaces(args.spaces)
    pca_dims = [int(part) for part in args.pca_dims.split(",") if part.strip()]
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
        f"split within_subject seed={args.split_seed} "
        f"val={args.val_fraction} test={args.test_fraction}"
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
    print(f"Encoded {vectors.shape[0]} recordings, EEG dim={vectors.shape[1]}")

    train_key_set = set(train_keys)
    train_mask = np.array(
        [
            SampleKey(str(sub), int(sent)) in train_key_set
            for sub, sent in zip(subjects, sentences)
        ]
    )
    z_stats = fit_subject_zscore_np(vectors[train_mask], subjects[train_mask])
    z_train_only = apply_subject_zscore_np(vectors, subjects, z_stats)
    z_all = subject_zscore(np.asarray(vectors, dtype=np.float64), subjects)
    print(f"Subject z-score: train-only stats for {len(z_stats)} subjects (unique-text RSA)")
    print("Subject z-score: all-data stats (split-half RSA)")

    text_by_sent = unique_sentence_texts(records)
    text_to_indices: dict[str, set[int]] = defaultdict(set)
    for sent, text in text_by_sent.items():
        if text:
            text_to_indices[text].add(int(sent))
    split_texts, n_mixed = assign_texts(text_to_indices, train_sents, val_sents, test_sents)
    print(
        f"Unique texts: train={len(split_texts['train'])} val={len(split_texts['val'])} "
        f"test={len(split_texts['test'])} mixed-dropped={n_mixed} "
        f"(raw unique strings={len(text_to_indices)})"
    )
    if len(split_texts["train"]) < 8:
        raise SystemExit("Too few unique train texts.")

    x: dict[str, np.ndarray] = {}
    n_subj: dict[str, list[int]] = {}
    for name in ("train", "val", "test"):
        proto, n_s = prototypes_for_texts(
            split_texts[name], text_to_indices, z_train_only, sentences, subjects
        )
        x[name] = proto
        n_subj[name] = n_s
        print(
            f"{name}: n_texts={proto.shape[0]} EEG {proto.shape[1]}-d | "
            f"subjects/text mean={float(np.mean(n_s)):.1f}"
        )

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
        raise SystemExit(
            f"Need {2 * args.group_size} subjects for a {args.group_size}/{args.group_size} "
            f"split, found {n_subjects}: {all_subjects}"
        )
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
    print(
        f"Split-half gallery: {len(full_indices)} all-{n_subjects} indices → "
        f"{len(gallery_texts)} unique texts "
        f"(train={int(gal_train_mask.sum())} held-out={int(gal_held_mask.sum())} "
        f"mixed={int((~gal_train_mask & ~gal_held_mask).sum())})"
    )

    split_rdms: list[tuple[np.ndarray, np.ndarray]] = []
    rel_sp: list[float] = []
    for split_i in range(args.n_splits):
        rng = np.random.default_rng(args.split_half_seed + split_i)
        order = all_subjects[:]
        rng.shuffle(order)
        group_a = sorted(order[: args.group_size])
        group_b = sorted(order[args.group_size :])
        proto_a = sentence_prototypes(len(gallery_texts), group_a, z_lookup)
        proto_b = sentence_prototypes(len(gallery_texts), group_b, z_lookup)
        r_a = cosine_rdm(proto_a)
        r_b = cosine_rdm(proto_b)
        split_rdms.append((r_a, r_b))
        rel_sp.append(spearman_fast(upper_tri(r_a), upper_tri(r_b)))
    reliability = summarize(rel_sp)
    print(f"\nSplit-half reliability (text-independent): {fmt_summary(reliability)}")

    needed_texts = list(
        dict.fromkeys(
            split_texts["train"] + split_texts["val"] + split_texts["test"] + gallery_texts
        )
    )
    print(f"Encoding {len(needed_texts)} unique strings across {len(spaces)} text spaces")

    by_space: dict[str, np.ndarray] = {}
    space_meta: dict[str, dict] = {}
    text_index = {text: i for i, text in enumerate(needed_texts)}
    if "mpnet" in spaces:
        print("Encoding mpnet (all-mpnet-base-v2)")
        by_space["mpnet"] = encode_mpnet(needed_texts, device)
        space_meta["mpnet"] = {
            "kind": "frozen",
            "model": "all-mpnet-base-v2",
            "dim": int(by_space["mpnet"].shape[1]),
        }
        if device.type == "cuda":
            torch.cuda.empty_cache()

    bert_needed = [name for name in spaces if name in BERT_LAYERS]
    if bert_needed:
        layers = tuple(sorted({BERT_LAYERS[name] for name in bert_needed}))
        print(f"Encoding BERT {BERT_MODEL} layers {layers}")
        layer_mat = encode_bert_layers(
            needed_texts, device, layers, batch_size=args.text_batch_size
        )
        for name in bert_needed:
            layer = BERT_LAYERS[name]
            by_space[name] = layer_mat[layer]
            space_meta[name] = {
                "kind": "frozen",
                "model": BERT_MODEL,
                "layer": layer,
                "pool": "mean_non_special",
                "dim": int(layer_mat[layer].shape[1]),
            }

    if "glove" in spaces:
        print(f"Encoding glove ({GLOVE_MODEL})")
        by_space["glove"] = encode_glove(needed_texts, device)
        space_meta["glove"] = {
            "kind": "frozen",
            "model": GLOVE_MODEL,
            "dim": int(by_space["glove"].shape[1]),
        }

    if "tfidf" in spaces:
        print("Fitting TF-IDF unigrams+bigrams on train unique texts only")
        vectorizer = fit_tfidf(split_texts["train"], (1, 2))
        by_space["tfidf"] = transform_tfidf(vectorizer, needed_texts)
        space_meta["tfidf"] = {
            "kind": "train_tfidf",
            "ngram_range": [1, 2],
            "dim": int(by_space["tfidf"].shape[1]),
            "n_train_docs": len(split_texts["train"]),
        }

    if "pos" in spaces:
        print("Fitting POS n-gram TF-IDF (1–3) on train unique texts only")
        pos_needed = pos_strings(needed_texts)
        pos_train = [
            pos_needed[text_index[text]] for text in split_texts["train"]
        ]
        pos_vec = fit_tfidf(pos_train, (1, 3))
        by_space["pos"] = transform_tfidf(pos_vec, pos_needed)
        space_meta["pos"] = {
            "kind": "train_tfidf",
            "features": "ud_pos_ngrams",
            "ngram_range": [1, 3],
            "dim": int(by_space["pos"].shape[1]),
            "n_train_docs": len(split_texts["train"]),
        }

    packed = {"index": text_index, "by_space": by_space}
    for name in spaces:
        meta = space_meta[name]
        print(f"  {name:10s} dim={meta['dim']:<5d} kind={meta['kind']}")

    print("\nPairwise Spearman of train unique-text RDMs (text vs text)")
    train_rdm_vecs: dict[str, np.ndarray] = {}
    for name in spaces:
        y_tr = build_space_matrix(name, split_texts["train"], packed)
        train_rdm_vecs[name] = upper_tri(cosine_rdm(y_tr))
    pairwise: dict[str, dict[str, float]] = {}
    header = f"{'':12s}" + "".join(f"{name:>10s}" for name in spaces)
    print(header)
    for left in spaces:
        pairwise[left] = {}
        cells = []
        for right in spaces:
            rho = spearman_fast(train_rdm_vecs[left], train_rdm_vecs[right])
            pairwise[left][right] = rho
            cells.append(f"{fmt(rho):>10s}")
        print(f"{left:12s}" + "".join(cells))

    rsa_rows: list[dict] = []
    print("\n===== Unique-text ρ(R_EEG, R_text) =====")
    for name in spaces:
        y = {
            split: build_space_matrix(name, split_texts[split], packed)
            for split in ("train", "val", "test")
        }
        unique = {
            split: rsa_rho(x[split], y[split]) for split in ("train", "val", "test")
        }
        perm = perm_unique_text_rsa(
            x["test"],
            y["test"],
            args.n_permutations,
            args.perm_seed + 17 * (ALL_SPACES.index(name) if name in ALL_SPACES else 0),
        )
        y_gal = build_space_matrix(name, gallery_texts, packed)
        r_t = cosine_rdm(y_gal)
        vec_t = upper_tri(r_t)
        vec_t_tr = rdm_subset_vec(r_t, gal_train_mask)
        vec_t_h = rdm_subset_vec(r_t, gal_held_mask)
        full_a, full_b, tr_a, tr_b, ho_a, ho_b = [], [], [], [], [], []
        for r_a, r_b in split_rdms:
            rhos = rsa_triple(upper_tri(r_a), upper_tri(r_b), vec_t)
            full_a.append(rhos["rho_semantic_A"]["spearman"])
            full_b.append(rhos["rho_semantic_B"]["spearman"])
            vec_a_tr = rdm_subset_vec(r_a, gal_train_mask)
            vec_b_tr = rdm_subset_vec(r_b, gal_train_mask)
            if vec_t_tr is not None and vec_a_tr is not None and vec_b_tr is not None:
                tr = rsa_triple(vec_a_tr, vec_b_tr, vec_t_tr)
                tr_a.append(tr["rho_semantic_A"]["spearman"])
                tr_b.append(tr["rho_semantic_B"]["spearman"])
            vec_a_h = rdm_subset_vec(r_a, gal_held_mask)
            vec_b_h = rdm_subset_vec(r_b, gal_held_mask)
            if vec_t_h is not None and vec_a_h is not None and vec_b_h is not None:
                ho = rsa_triple(vec_a_h, vec_b_h, vec_t_h)
                ho_a.append(ho["rho_semantic_A"]["spearman"])
                ho_b.append(ho["rho_semantic_B"]["spearman"])
        held_mean = 0.5 * (
            float(np.nanmean(ho_a) if ho_a else np.nan)
            + float(np.nanmean(ho_b) if ho_b else np.nan)
        )
        row = {
            "space": name,
            "dim": space_meta[name]["dim"],
            "kind": space_meta[name]["kind"],
            "unique_text": unique,
            "unique_text_perm_test": perm,
            "split_half": {
                "full_sem_A": summarize(full_a),
                "full_sem_B": summarize(full_b),
                "train_sem_A": summarize(tr_a),
                "train_sem_B": summarize(tr_b),
                "held_sem_A": summarize(ho_a),
                "held_sem_B": summarize(ho_b),
                "held_sem_mean": held_mean,
            },
        }
        rsa_rows.append(row)
        print(
            f"{name:10s} unique train {fmt(unique['train'])} val {fmt(unique['val'])} "
            f"test {fmt(unique['test'])}  perm {fmt(perm['null_mean'])}±{fmt(perm['null_sd'])} "
            f"p={fmt(perm['p_onesided'])} | split-half held ρ_sem {fmt(held_mean)}"
        )

    promising = select_promising(rsa_rows)
    print(f"\nPromising spaces for mapping: {', '.join(promising)}")

    mapping_rows: list[dict] = []
    print("\n===== Ridge / PLS on promising spaces =====")
    for name in promising:
        y_full = {
            split: build_space_matrix(name, split_texts[split], packed)
            for split in ("train", "val", "test")
        }
        sparse = name in SPARSE_SPACES
        for k in pca_dims:
            reducer, n_comp, explained = fit_reducer(
                y_full["train"], k, sparse, args.seed
            )
            y_red = {split: reducer.transform(y_full[split]) for split in y_full}
            print(
                f"\n{name} → {('TruncatedSVD' if sparse else 'PCA')}-{k} "
                f"(n_components={n_comp} explained={explained:.3f})"
            )
            for fitter in (fit_ridge, fit_pls):
                fitted = fitter(
                    x["train"], y_red["train"], x["val"], y_red["val"]
                )
                metrics = {
                    "space": name,
                    "method": fitted.name,
                    "target_dim": k,
                    "n_components": n_comp,
                    "explained_variance": explained,
                    "params": fitted.params,
                }
                for split in ("train", "val", "test"):
                    yhat = fitted.predict(x[split])
                    metrics[split] = split_metrics(yhat, y_red[split], x[split])
                metrics["train_test_rsa_gap"] = float(
                    metrics["train"]["rsa_mapped"] - metrics["test"]["rsa_mapped"]
                )
                mapping_rows.append(metrics)
                print(
                    f"{fitted.name:8s} params={fitted.params} | "
                    f"train RSA {fmt(metrics['train']['rsa_mapped'])} "
                    f"val {fmt(metrics['val']['rsa_mapped'])} "
                    f"test {fmt(metrics['test']['rsa_mapped'])} "
                    f"gap {fmt(metrics['train_test_rsa_gap'])} | "
                    f"test R@1 {fmt(metrics['test']['r1'])} "
                    f"MRR {fmt(metrics['test']['mrr'])} "
                    f"(chance {fmt(metrics['test']['chance_r1'])})"
                )

    args.report_dir.mkdir(parents=True, exist_ok=True)

    rsa_csv = args.report_dir / "rsa_table.csv"
    with rsa_csv.open("w", encoding="utf-8") as handle:
        handle.write(
            "space,dim,kind,unique_train,unique_val,unique_test,"
            "unique_test_perm_mean,unique_test_perm_sd,unique_test_p,"
            "split_half_held_sem,split_half_full_sem_A,split_half_full_sem_B,"
            "split_half_train_sem_A,split_half_held_sem_A\n"
        )
        for row in rsa_rows:
            sh = row["split_half"]
            perm = row["unique_text_perm_test"]
            ut = row["unique_text"]
            handle.write(
                f"{row['space']},{row['dim']},{row['kind']},"
                f"{ut['train']},{ut['val']},{ut['test']},"
                f"{perm['null_mean']},{perm['null_sd']},{perm['p_onesided']},"
                f"{sh['held_sem_mean']},"
                f"{sh['full_sem_A']['mean']},{sh['full_sem_B']['mean']},"
                f"{sh['train_sem_A']['mean']},{sh['held_sem_A']['mean']}\n"
            )
    print(f"Wrote {rsa_csv}")

    map_csv = args.report_dir / "mapping_table.csv"
    with map_csv.open("w", encoding="utf-8") as handle:
        handle.write(
            "space,method,target_dim,train_rsa,val_rsa,test_rsa,"
            "train_test_rsa_gap,test_r1,test_mrr,test_chance_r1,test_rsa_raw\n"
        )
        for row in mapping_rows:
            handle.write(
                f"{row['space']},{row['method']},{row['target_dim']},"
                f"{row['train']['rsa_mapped']},{row['val']['rsa_mapped']},"
                f"{row['test']['rsa_mapped']},{row['train_test_rsa_gap']},"
                f"{row['test']['r1']},{row['test']['mrr']},"
                f"{row['test']['chance_r1']},{row['test']['rsa_raw']}\n"
            )
    print(f"Wrote {map_csv}")

    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    labels = [row["space"] for row in rsa_rows]
    unique_test = [row["unique_text"]["test"] for row in rsa_rows]
    held_sem = [row["split_half"]["held_sem_mean"] for row in rsa_rows]
    perm_null = [row["unique_text_perm_test"]["null_mean"] for row in rsa_rows]
    idx = np.arange(len(labels))
    width = 0.25
    ax.bar(idx - width, unique_test, width, label="unique-text test ρ", color="0.25")
    ax.bar(idx, held_sem, width, label="split-half held-out ρ_sem", color="0.55")
    ax.bar(
        idx + width,
        perm_null,
        width,
        label="unique-text perm null",
        color="0.85",
        edgecolor="0.4",
    )
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Spearman RSA")
    ax.set_title("Held-out EEG vs text geometry by text space")
    ax.axhline(0.0, color="0.7", linewidth=0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    plot_path = args.report_dir / "rsa_by_space.png"
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)
    print(f"Wrote {plot_path}")

    print("\n===== RSA summary table =====")
    print(
        f"{'space':<10} {'dim':>5} {'train':>8} {'val':>8} {'test':>8} "
        f"{'p':>8} {'held_sem':>9}"
    )
    for row in rsa_rows:
        ut = row["unique_text"]
        print(
            f"{row['space']:<10} {row['dim']:>5} {fmt(ut['train']):>8} "
            f"{fmt(ut['val']):>8} {fmt(ut['test']):>8} "
            f"{fmt(row['unique_text_perm_test']['p_onesided']):>8} "
            f"{fmt(row['split_half']['held_sem_mean']):>9}"
        )

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "eegnet_init": str(args.eegnet_init.resolve()),
        "cache_dir": str(args.cache_dir.resolve()),
        "spaces": spaces,
        "space_meta": space_meta,
        "split": {
            "mode": "within_subject",
            "val_fraction": args.val_fraction,
            "test_fraction": args.test_fraction,
            "seed": args.split_seed,
            "n_recordings": len(records),
        },
        "counts": {
            "unique_train_texts": len(split_texts["train"]),
            "unique_val_texts": len(split_texts["val"]),
            "unique_test_texts": len(split_texts["test"]),
            "mixed_texts_dropped": n_mixed,
            "gallery_texts": len(gallery_texts),
            "gallery_train": int(gal_train_mask.sum()),
            "gallery_held_out": int(gal_held_mask.sum()),
            "n_subjects": n_subjects,
            "eeg_dim": int(x["train"].shape[1]),
        },
        "split_half_reliability": reliability,
        "text_rdm_pairwise_train": pairwise,
        "rsa": rsa_rows,
        "promising_spaces": promising,
        "mapping": mapping_rows,
        "promising_rule": (
            "Always mpnet; any other space with unique-text val ρ >= mpnet val ρ - 0.01; "
            "if none, also the best non-mpnet val ρ."
        ),
    }
    json_path = args.report_dir / "results.json"
    json_path.write_text(json.dumps(jsonable(report), indent=2), encoding="utf-8")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
