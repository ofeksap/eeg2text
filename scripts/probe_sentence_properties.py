#!/usr/bin/env python3
"""Linear probes of frozen EEGNet mean-pool 128-d onto cheap sentence properties.

Uses the same word-locked EEGNet object as the 0.69 EEG–EEG sentence tag
(encode_word_locked_batch, no per-trial z-score, within_subject held-out
sentences). Does not train CLIP.

Properties:
  n_words, n_chars, n_content_words, mean_log_freq, total_trt, mean_ffd,
  sbert_pc1

Also: scalar property AUROC for sentence identity, and residual EEG–EEG
AUROC after regressing the 128-d onto those properties.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from dataset import SampleKey, discover_mat_files, parse_subject_id, split_sample_keys
from eegnet import EEGNetWordEncoder
from lemma_vocab import KEEP_POS, content_lemmas_for_texts, load_spacy, normalize_surface
from probe_sentence_signal import binary_auroc, gate_verdict, pair_scores, subject_zscore
from train_eegnet_probe import WordLockedEegDataset, encode_dataset, extract_eegnet_state_dict, index_cache

try:
    from wordfreq import zipf_frequency as _zipf_frequency
except ImportError:
    _zipf_frequency = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe frozen EEGNet 128-d onto cheap sentence properties.",
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--mat-dir", type=Path, required=True)
    parser.add_argument(
        "--eegnet-init",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "checkpoints" / "eegnet_probe" / "best.pt",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--split", type=str, default="within_subject")
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encode-batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-neg-pairs", type=int, default=200_000)
    return parser.parse_args()


def _npz_str(value) -> str:
    if isinstance(value, np.ndarray):
        return str(value.item())
    return str(value)


def load_word_float(file, word_objects, field: str, word_index: int) -> float:
    ref = word_objects[field][word_index][0]
    arr = np.array(file[ref], dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    val = float(arr[0])
    return val if np.isfinite(val) else 0.0


def load_reading_stats(mat_dir: Path) -> dict[tuple[str, int], dict[str, np.ndarray]]:
    """Per (subject, sentence) word-index arrays: FFD, GD, TRT, nFixations.

    ZuCo pads unused sentence slots with empty MATLAB arrays. Those show up as
    HDF5 datasets, not word-struct groups — skip them.
    """
    out: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    mat_paths = discover_mat_files(mat_dir=mat_dir)
    import h5py

    n_empty = 0
    for path in tqdm(mat_paths, desc="load reading stats"):
        subject_id = parse_subject_id(path)
        with h5py.File(path, "r") as handle:
            sentence_data = handle["sentenceData"]
            n_sent = int(sentence_data["word"].shape[0])
            for sent_idx in range(n_sent):
                word_ref = sentence_data["word"][sent_idx][0]
                word_objects = handle[word_ref]
                if not isinstance(word_objects, h5py.Group):
                    n_empty += 1
                    continue
                if "content" not in word_objects or "TRT" not in word_objects:
                    n_empty += 1
                    continue
                n_words = int(word_objects["content"].shape[0])
                ffd = np.zeros(n_words, dtype=np.float64)
                gd = np.zeros(n_words, dtype=np.float64)
                trt = np.zeros(n_words, dtype=np.float64)
                nfix = np.zeros(n_words, dtype=np.float64)
                for word_idx in range(n_words):
                    ffd[word_idx] = load_word_float(handle, word_objects, "FFD", word_idx)
                    gd[word_idx] = load_word_float(handle, word_objects, "GD", word_idx)
                    trt[word_idx] = load_word_float(handle, word_objects, "TRT", word_idx)
                    nfix[word_idx] = load_word_float(handle, word_objects, "nFixations", word_idx)
                out[(subject_id, sent_idx)] = {
                    "ffd": ffd,
                    "gd": gd,
                    "trt": trt,
                    "nfix": nfix,
                }
    print(f"Reading stats: {len(out)} (subject, sentence) structs, skipped {n_empty} empty slots")
    return out


def select_word_values(arr: np.ndarray, word_indices: np.ndarray) -> np.ndarray:
    n = arr.shape[0]
    vals = []
    for raw in word_indices.tolist():
        idx = int(raw)
        if 0 <= idx < n:
            vals.append(float(arr[idx]))
        else:
            vals.append(0.0)
    return np.asarray(vals, dtype=np.float64)


def mean_positive(values: np.ndarray) -> float:
    pos = values[values > 0]
    if pos.size == 0:
        return 0.0
    return float(pos.mean())


def log_freq_fn(word: str, corpus_log: dict[str, float], default: float) -> float:
    key = normalize_surface(word).lower()
    if _zipf_frequency is not None and key:
        try:
            return float(_zipf_frequency(key, "en"))
        except Exception:
            pass
    return float(corpus_log.get(key, default))


def scalar_identity_auroc(
    values: np.ndarray,
    subjects: np.ndarray,
    sentence_indices: np.ndarray,
    max_neg_pairs: int,
    seed: int,
) -> dict[str, float | int]:
    """Sentence-identity AUROC using sim = -|v_i - v_j| (not cosine of 1-d)."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    n = values.shape[0]
    iu = np.triu_indices(n, k=1)
    i0, i1 = iu
    same_subject = subjects[i0] == subjects[i1]
    same_sentence = sentence_indices[i0] == sentence_indices[i1]
    mask_pos = same_sentence & ~same_subject
    mask_neg = ~same_sentence
    sims = -np.abs(values[i0] - values[i1])
    pos = sims[mask_pos]
    neg_all = sims[mask_neg]
    rng = np.random.default_rng(seed)
    if neg_all.size > max_neg_pairs:
        neg = neg_all[rng.choice(neg_all.size, size=max_neg_pairs, replace=False)]
    else:
        neg = neg_all
    return {
        "n_pos_pairs": int(mask_pos.sum()),
        "n_neg_pairs": int(neg.size),
        "auroc_same_vs_diff_sentence": binary_auroc(pos, neg),
    }


def fit_probe(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray) -> dict:
    dummy = np.full_like(y_eval, float(np.mean(y_train)), dtype=np.float64)
    dummy_mae = float(mean_absolute_error(y_eval, dummy))
    if np.std(y_train) < 1e-12:
        return {
            "skipped": True,
            "reason": "zero_variance_train",
            "r2": float("nan"),
            "pearson": float("nan"),
            "spearman": float("nan"),
            "mae": dummy_mae,
            "dummy_mae": dummy_mae,
            "dummy_r2": float(r2_score(y_eval, dummy)) if np.std(y_eval) > 1e-12 else float("nan"),
            "alpha": None,
        }
    scaler = StandardScaler()
    xtr = scaler.fit_transform(x_train)
    xev = scaler.transform(x_eval)
    model = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(xtr, y_train)
    pred = model.predict(xev)
    pearson = pearsonr(y_eval, pred)
    spearman = spearmanr(y_eval, pred)
    return {
        "skipped": False,
        "r2": float(r2_score(y_eval, pred)),
        "pearson": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "spearman": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "mae": float(mean_absolute_error(y_eval, pred)),
        "dummy_mae": dummy_mae,
        "dummy_r2": float(r2_score(y_eval, dummy)),
        "alpha": float(model.alpha_),
    }


def residualize(x_train: np.ndarray, x: np.ndarray, y_train: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Regress embedding onto properties (train-fit); return residual embeddings."""
    y_train = np.asarray(y_train, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y_train.ndim == 1:
        y_train = y_train[:, None]
        y = y[:, None]
    y_mean = y_train.mean(axis=0, keepdims=True)
    y_std = y_train.std(axis=0, keepdims=True).clip(min=1e-8)
    ytr = (y_train - y_mean) / y_std
    ye = (y - y_mean) / y_std
    model = Ridge(alpha=1.0).fit(ytr, x_train)
    return x - model.predict(ye)


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        val = float(value)
        if not np.isfinite(val):
            return None
        return val
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None:
        return None
    return value


def load_sample_meta(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as payload:
        if "word_texts" not in payload.files:
            raise SystemExit(f"{path.name} has no word_texts. Run attach_word_texts.py first.")
        return {
            "sentence_text": _npz_str(payload["sentence_text"]),
            "length": int(payload["length"]),
            "word_texts": [str(item) for item in payload["word_texts"].tolist()],
            "word_indices": np.asarray(payload["word_indices"], dtype=np.int64),
        }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    if not args.eegnet_init.exists():
        raise SystemExit(f"EEGNet checkpoint not found: {args.eegnet_init}")

    records = index_cache(args.cache_dir)
    keys = [SampleKey(subject_id, sent) for _, subject_id, sent in records]
    train_keys, val_keys, test_keys = split_sample_keys(
        keys,
        split=args.split,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    train_set, val_set, test_set = set(train_keys), set(val_keys), set(test_keys)

    def split_name(rec: tuple[Path, str, int]) -> str:
        key = SampleKey(rec[1], rec[2])
        if key in train_set:
            return "train"
        if key in val_set:
            return "val"
        if key in test_set:
            return "test"
        raise SystemExit(f"Unsplit record: {rec[0].name}")

    print(
        f"Cache {args.cache_dir} | all={len(records)} "
        f"train={len(train_set)} val={len(val_set)} test={len(test_set)} "
        f"split={args.split} seed={args.split_seed}"
    )

    encoder = EEGNetWordEncoder(embed_dim=128, dropout=0.25, normalize=True).to(device)
    payload = torch.load(args.eegnet_init, map_location=device, weights_only=False)
    encoder.load_state_dict(extract_eegnet_state_dict(payload))
    encoder.eval()
    print(f"Loaded EEGNet: {args.eegnet_init}")

    all_ds = WordLockedEegDataset(records, preload=False)
    vectors, subjects, sentences = encode_dataset(
        encoder, all_ds, device, batch_size=args.encode_batch_size
    )
    z_vectors = subject_zscore(vectors, subjects)
    print(f"Encoded {vectors.shape[0]} recordings, dim={vectors.shape[1]}")

    nlp, Doc = load_spacy()
    reading = load_reading_stats(args.mat_dir)

    metas = [load_sample_meta(path) for path, _, _ in tqdm(records, desc="load meta")]

    train_word_counter: Counter[str] = Counter()
    seen_train_sents: set[int] = set()
    unique_train_texts: dict[int, str] = {}
    for rec, meta in zip(records, metas):
        if SampleKey(rec[1], rec[2]) not in train_set:
            continue
        sent_idx = rec[2]
        if sent_idx in seen_train_sents:
            continue
        seen_train_sents.add(sent_idx)
        unique_train_texts[sent_idx] = meta["sentence_text"]
        for word in meta["word_texts"]:
            key = normalize_surface(word).lower()
            if key:
                train_word_counter[key] += 1
    total_tok = sum(train_word_counter.values())
    vocab_n = max(len(train_word_counter), 1)
    corpus_log = {
        word: float(np.log((count + 1.0) / (total_tok + vocab_n)))
        for word, count in train_word_counter.items()
    }
    default_log = float(np.log(1.0 / (total_tok + vocab_n)))
    freq_source = "wordfreq_zipf" if _zipf_frequency is not None else "train_corpus_log_unigram"

    from brain_qformer import FrozenSentenceEncoder

    text_encoder = FrozenSentenceEncoder(device=device)
    train_sent_order = sorted(unique_train_texts)
    train_sbert = text_encoder.encode([unique_train_texts[i] for i in train_sent_order]).cpu().numpy()
    pca = PCA(n_components=1, random_state=args.seed)
    pca.fit(train_sbert)
    print(
        f"SBERT PCA-1 explained variance (train unique texts): "
        f"{float(pca.explained_variance_ratio_[0]):.4f} | n={len(train_sent_order)}"
    )

    all_unique_texts: dict[int, str] = {}
    for rec, meta in zip(records, metas):
        all_unique_texts.setdefault(rec[2], meta["sentence_text"])
    unique_order = sorted(all_unique_texts)
    unique_sbert = text_encoder.encode([all_unique_texts[i] for i in unique_order]).cpu().numpy()
    unique_pc1 = pca.transform(unique_sbert)[:, 0]
    sent_to_pc1 = {sent: float(pc) for sent, pc in zip(unique_order, unique_pc1)}

    properties: dict[str, np.ndarray] = {
        name: np.zeros(len(records), dtype=np.float64)
        for name in (
            "n_words",
            "n_chars",
            "n_content_words",
            "mean_log_freq",
            "total_trt",
            "mean_ffd",
            "sbert_pc1",
        )
    }
    split_labels = []
    n_missing_reading = 0
    for i, (rec, meta) in enumerate(zip(records, metas)):
        path, subject_id, sent_idx = rec
        split_labels.append(split_name(rec))
        words = meta["word_texts"]
        properties["n_words"][i] = float(meta["length"])
        properties["n_chars"][i] = float(len(meta["sentence_text"]))
        content = content_lemmas_for_texts(nlp, Doc, words)
        properties["n_content_words"][i] = float(sum(item is not None for item in content))
        if words:
            freqs = [log_freq_fn(w, corpus_log, default_log) for w in words]
            properties["mean_log_freq"][i] = float(np.mean(freqs))
        stats = reading.get((subject_id, sent_idx))
        if stats is not None:
            trt = select_word_values(stats["trt"], meta["word_indices"])
            ffd = select_word_values(stats["ffd"], meta["word_indices"])
            properties["total_trt"][i] = float(trt.sum())
            properties["mean_ffd"][i] = mean_positive(ffd)
        else:
            n_missing_reading += 1
        properties["sbert_pc1"][i] = sent_to_pc1[sent_idx]
    if n_missing_reading:
        print(f"Warning: {n_missing_reading}/{len(records)} recordings have no TRT/FFD (empty ZuCo word struct)")

    split_labels = np.asarray(split_labels)
    train_m = split_labels == "train"
    val_m = split_labels == "val"
    test_m = split_labels == "test"
    held_m = val_m | test_m

    eeg_held = pair_scores(
        z_vectors[held_m], subjects[held_m], sentences[held_m], args.max_neg_pairs, args.seed
    )
    print(
        f"\nHeld-out EEG–EEG z-AUROC {eeg_held['auroc_same_vs_diff_sentence']:.4f} "
        f"NN@1 {eeg_held['cross_subject_nn_retrieval_top1']:.4f} "
        f"(chance {eeg_held['cross_subject_nn_chance']:.4f})"
    )

    probe_results: dict[str, dict] = {}
    scalar_auroc: dict[str, dict] = {}
    print("\n=== Linear probes (subject-zscored 128-d → property) ===")
    print(f"{'property':<18} {'split':<5} {'R^2':>8} {'pearson':>8} {'spearman':>8} {'mae':>10} {'dummy_mae':>10}")
    for name, y in properties.items():
        scalar_auroc[name] = {
            "held_out": scalar_identity_auroc(
                y[held_m], subjects[held_m], sentences[held_m], args.max_neg_pairs, args.seed
            )
        }
        entry = {}
        for split, mask in (("val", val_m), ("test", test_m), ("held_out", held_m)):
            stats = fit_probe(z_vectors[train_m], y[train_m], z_vectors[mask], y[mask])
            entry[split] = stats
            if not stats.get("skipped"):
                print(
                    f"{name:<18} {split:<5} {stats['r2']:8.3f} {stats['pearson']:8.3f} "
                    f"{stats['spearman']:8.3f} {stats['mae']:10.3f} {stats['dummy_mae']:10.3f}"
                )
            else:
                print(f"{name:<18} {split:<5} skipped ({stats.get('reason')})")
        probe_results[name] = entry
        held_auroc = float(scalar_auroc[name]["held_out"]["auroc_same_vs_diff_sentence"])
        print(f"{name:<18} ident  scalar AUROC {held_auroc:.4f}")

    cheap_names = ["n_words", "n_chars", "n_content_words", "mean_log_freq", "total_trt", "mean_ffd"]
    residual_specs = {
        "n_words": ["n_words"],
        "cheap_no_sbert": cheap_names,
        "all_including_sbert_pc1": cheap_names + ["sbert_pc1"],
    }
    residual_results: dict[str, dict] = {}
    print("\n=== Residual EEG–EEG z-AUROC after removing properties ===")
    for spec_name, names in residual_specs.items():
        y_train = np.stack([properties[n][train_m] for n in names], axis=1)
        y_held = np.stack([properties[n][held_m] for n in names], axis=1)
        resid = residualize(z_vectors[train_m], z_vectors[held_m], y_train, y_held)
        stats = pair_scores(resid, subjects[held_m], sentences[held_m], args.max_neg_pairs, args.seed)
        delta = float(stats["auroc_same_vs_diff_sentence"]) - float(eeg_held["auroc_same_vs_diff_sentence"])
        residual_results[spec_name] = {
            "properties": names,
            "pair_scores": stats,
            "delta_auroc_vs_eeg": delta,
        }
        print(
            f"{spec_name:<28} z-AUROC {stats['auroc_same_vs_diff_sentence']:.4f} "
            f"Δ {delta:+.4f} | NN@1 {stats['cross_subject_nn_retrieval_top1']:.4f}"
        )

    held_r2 = {name: probe_results[name]["held_out"].get("r2") for name in properties}
    n_words_r2 = held_r2.get("n_words")
    pc1_r2 = held_r2.get("sbert_pc1")
    n_words_id = float(scalar_auroc["n_words"]["held_out"]["auroc_same_vs_diff_sentence"])
    resid_len = float(residual_results["n_words"]["pair_scores"]["auroc_same_vs_diff_sentence"])
    resid_all = float(residual_results["all_including_sbert_pc1"]["pair_scores"]["auroc_same_vs_diff_sentence"])
    eeg_auroc = float(eeg_held["auroc_same_vs_diff_sentence"])

    interpretation = []
    if n_words_id >= eeg_auroc - 0.03:
        interpretation.append(
            "n_words scalar AUROC is within 0.03 of EEG–EEG: sentence identity is already in length."
        )
    if n_words_r2 is not None and n_words_r2 >= 0.2 and resid_len <= eeg_auroc - 0.05:
        interpretation.append(
            "128-d predicts n_words and residualizing length drops AUROC: c_s is largely a bag/length statistic."
        )
    if (n_words_r2 is None or n_words_r2 < 0.05) and resid_all >= eeg_auroc - 0.02:
        interpretation.append(
            "Cheap probes fail and residual AUROC stays: c_s is instance ID, not these bag stats."
        )
    if pc1_r2 is not None and pc1_r2 >= 0.1:
        interpretation.append(
            "SBERT PC1 is linearly readable from 128-d: a coarse semantic axis exists."
        )
    elif pc1_r2 is not None and pc1_r2 < 0.05:
        interpretation.append(
            "SBERT PC1 is not linearly readable: the 0.69 tag is not this semantic axis."
        )
    if not interpretation:
        interpretation.append("See table: mixed or weak effects; do not claim semantics from EEG–EEG alone.")

    print("\n=== Interpretation ===")
    for line in interpretation:
        print(f"- {line}")

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "eegnet_init": str(args.eegnet_init),
        "cache_dir": str(args.cache_dir),
        "split": args.split,
        "split_seed": args.split_seed,
        "n_train": int(train_m.sum()),
        "n_val": int(val_m.sum()),
        "n_test": int(test_m.sum()),
        "freq_source": freq_source,
        "sbert_pca1_explained_variance_train": float(pca.explained_variance_ratio_[0]),
        "held_out_eeg_eeg": eeg_held,
        "held_out_eeg_eeg_verdict": gate_verdict(
            float(eeg_held["auroc_same_vs_diff_sentence"]),
            float(eeg_held["cross_subject_nn_retrieval_top1"]),
            float(eeg_held["cross_subject_nn_chance"]),
        ),
        "linear_probes_subject_zscore": probe_results,
        "scalar_identity_auroc": scalar_auroc,
        "residual_eeg_eeg": residual_results,
        "interpretation": interpretation,
        "content_pos": sorted(KEEP_POS),
    }
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(jsonable(report), indent=2), encoding="utf-8")
        print(f"\nWrote {args.output_json}")


if __name__ == "__main__":
    main()
