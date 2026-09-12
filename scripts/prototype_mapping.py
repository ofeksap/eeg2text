#!/usr/bin/env python3
"""Prototype-level EEG → SBERT-PCA mapping (no CLIP, no minibatch negatives).

Frozen EEGNet sentence prototypes (unique text, mean over subjects in-split)
are mapped to train-fit SBERT PCA targets. Ladder: ridge, PLS, PCA+CCA,
RBF kernel ridge, then a tiny MLP. Primary question: held-out sentence identity.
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
import torch.nn.functional as F
from sklearn.cross_decomposition import CCA, PLSRegression
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, Ridge

from dataset import SampleKey, split_sample_keys
from eegnet import EEGNetWordEncoder
from probe_sentence_signal import l2_normalize
from rsa_split_half import cosine_rdm, jsonable, spearman_fast, upper_tri
from train_eegnet_probe import (
    WordLockedEegDataset,
    encode_dataset,
    extract_eegnet_state_dict,
    index_cache,
    unique_sentence_texts,
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Prototype-level EEG to SBERT-PCA mapping ladder.",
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
        default=root / "reports" / "prototype_mapping",
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pca-dims", type=str, default="16,32,64")
    parser.add_argument("--n-permutations", type=int, default=50)
    parser.add_argument("--perm-seed", type=int, default=0)
    parser.add_argument("--encode-batch-size", type=int, default=8)
    parser.add_argument("--mlp-max-epochs", type=int, default=200)
    parser.add_argument("--mlp-patience", type=int, default=20)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def fit_subject_zscore_np(
    vectors: np.ndarray, subjects: np.ndarray, eps: float = 1e-8
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sid in np.unique(subjects):
        block = vectors[subjects == sid]
        mean = block.mean(axis=0)
        std = np.maximum(block.std(axis=0), eps)
        stats[str(sid)] = (mean, std)
    return stats


def apply_subject_zscore_np(
    vectors: np.ndarray,
    subjects: np.ndarray,
    stats: dict[str, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    out = np.asarray(vectors, dtype=np.float64).copy()
    for sid, (mean, std) in stats.items():
        mask = subjects == sid
        if not np.any(mask):
            continue
        out[mask] = (out[mask] - mean) / std
    return out


def rsa_rho(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape[0] < 3 or right.shape[0] < 3:
        return float("nan")
    return spearman_fast(upper_tri(cosine_rdm(left)), upper_tri(cosine_rdm(right)))


def pairwise_cos(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    a = l2_normalize(np.asarray(pred, dtype=np.float64), axis=1)
    b = l2_normalize(np.asarray(target, dtype=np.float64), axis=1)
    return np.sum(a * b, axis=1)


def retrieval_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    a = l2_normalize(np.asarray(pred, dtype=np.float64), axis=1)
    b = l2_normalize(np.asarray(target, dtype=np.float64), axis=1)
    sim = a @ b.T
    n = int(sim.shape[0])
    if n == 0:
        return {
            "r1": float("nan"),
            "r5": float("nan"),
            "mrr": float("nan"),
            "median_rank": float("nan"),
            "chance_r1": float("nan"),
            "n": 0,
        }
    ranks = np.empty(n, dtype=np.int64)
    for i in range(n):
        order = np.argsort(-sim[i], kind="mergesort")
        ranks[i] = int(np.flatnonzero(order == i)[0]) + 1
    return {
        "r1": float(np.mean(ranks == 1)),
        "r5": float(np.mean(ranks <= min(5, n))),
        "mrr": float(np.mean(1.0 / ranks)),
        "median_rank": float(np.median(ranks)),
        "chance_r1": 1.0 / n,
        "n": n,
    }


def split_metrics(pred: np.ndarray, target: np.ndarray, eeg: np.ndarray) -> dict:
    cos = pairwise_cos(pred, target)
    ret = retrieval_metrics(pred, target)
    return {
        "mean_cos": float(np.mean(cos)) if cos.size else float("nan"),
        "median_cos": float(np.median(cos)) if cos.size else float("nan"),
        "rsa_mapped": rsa_rho(pred, target),
        "rsa_raw": rsa_rho(eeg, target),
        **ret,
    }


def assign_texts(
    text_to_indices: dict[str, set[int]],
    train_sents: set[int],
    val_sents: set[int],
    test_sents: set[int],
) -> tuple[dict[str, list[str]], int]:
    buckets: dict[str, list[str]] = {"train": [], "val": [], "test": [], "mixed": []}
    for text, indices in sorted(text_to_indices.items()):
        if not text:
            continue
        idxs = set(indices)
        if idxs <= train_sents:
            buckets["train"].append(text)
        elif idxs <= val_sents:
            buckets["val"].append(text)
        elif idxs <= test_sents:
            buckets["test"].append(text)
        else:
            buckets["mixed"].append(text)
    n_mixed = len(buckets["mixed"])
    del buckets["mixed"]
    return buckets, n_mixed


def prototypes_for_texts(
    texts: list[str],
    text_to_indices: dict[str, set[int]],
    z_vectors: np.ndarray,
    sentences: np.ndarray,
    subjects: np.ndarray,
) -> tuple[np.ndarray, list[int]]:
    rows: list[np.ndarray] = []
    n_subj: list[int] = []
    for text in texts:
        idxs = text_to_indices[text]
        mask = np.isin(sentences, list(idxs))
        block = z_vectors[mask]
        if block.shape[0] == 0:
            raise RuntimeError(f"No EEG rows for text: {text[:80]!r}")
        rows.append(block.mean(axis=0))
        n_subj.append(int(len(set(subjects[mask].tolist()))))
    return np.stack(rows, axis=0).astype(np.float64), n_subj


class TinyMLP(torch.nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_tiny_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    weight_decay: float = 1e-3,
    lr: float = 1e-3,
) -> TinyMLP:
    torch.manual_seed(seed)
    model = TinyMLP(x_train.shape[1], 64, y_train.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    xt = torch.from_numpy(x_train.astype(np.float32)).to(device)
    yt = torch.from_numpy(y_train.astype(np.float32)).to(device)
    xv = torch.from_numpy(x_val.astype(np.float32)).to(device)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_rsa = float("-inf")
    wait = 0
    for _epoch in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(xt)
        loss = F.mse_loss(pred, yt)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            yhat = model(xv).cpu().numpy()
        val_rsa = rsa_rho(yhat, y_val)
        score = val_rsa if np.isfinite(val_rsa) else float("-inf")
        if score > best_rsa + 1e-6:
            best_rsa = score
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def mlp_predict(model: TinyMLP, x: np.ndarray, device: torch.device) -> np.ndarray:
    xt = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
    with torch.no_grad():
        return model(xt).cpu().numpy().astype(np.float64)


def onesided_p(observed: float, null: np.ndarray) -> float:
    arr = np.asarray(null, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if not np.isfinite(observed) or arr.size == 0:
        return float("nan")
    return float((1.0 + np.sum(arr >= observed)) / (1.0 + arr.size))


def fmt(value: float | None, digits: int = 4) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


class FittedMap:
    def __init__(self, name: str, params: dict, predict_fn):
        self.name = name
        self.params = params
        self.predict = predict_fn


def fit_ridge(x_tr, y_tr, x_va, y_va) -> FittedMap:
    alphas = np.logspace(-3, 3, 13)
    best_alpha, best_rsa = alphas[0], float("-inf")
    for alpha in alphas:
        model = Ridge(alpha=float(alpha)).fit(x_tr, y_tr)
        rho = rsa_rho(model.predict(x_va), y_va)
        if np.isfinite(rho) and rho > best_rsa:
            best_rsa, best_alpha = rho, float(alpha)
    model = Ridge(alpha=best_alpha).fit(x_tr, y_tr)
    return FittedMap("Ridge", {"alpha": best_alpha}, model.predict)


def fit_pls(x_tr, y_tr, x_va, y_va) -> FittedMap:
    k = int(y_tr.shape[1])
    cap = int(min(k, x_tr.shape[0] - 1, x_tr.shape[1]))
    candidates = sorted({c for c in (4, 8, 12, 16, 24, 32, k) if 1 <= c <= cap})
    if not candidates:
        candidates = [max(1, cap)]
    best_n, best_rsa = candidates[0], float("-inf")
    for n_comp in candidates:
        model = PLSRegression(n_components=n_comp, scale=True).fit(x_tr, y_tr)
        rho = rsa_rho(np.asarray(model.predict(x_va)), y_va)
        if np.isfinite(rho) and rho > best_rsa:
            best_rsa, best_n = rho, n_comp
    model = PLSRegression(n_components=best_n, scale=True).fit(x_tr, y_tr)
    return FittedMap(
        "PLS",
        {"n_components": best_n},
        lambda x, m=model: np.asarray(m.predict(x), dtype=np.float64),
    )


def fit_cca(x_tr, y_tr, x_va, y_va) -> FittedMap:
    n_eeg = int(min(32, x_tr.shape[0] - 1, x_tr.shape[1]))
    eeg_pca = PCA(n_components=n_eeg, random_state=0).fit(x_tr)
    xtr_p = eeg_pca.transform(x_tr)
    xva_p = eeg_pca.transform(x_va)
    k = int(y_tr.shape[1])
    cap = int(min(k, xtr_p.shape[1], x_tr.shape[0] - 1, y_tr.shape[0] - 1))
    candidates = sorted({c for c in (4, 8, 16) if 1 <= c <= cap})
    if not candidates:
        candidates = [max(1, cap)]
    best = None
    best_rsa = float("-inf")
    best_n = candidates[0]
    for n_comp in candidates:
        cca = CCA(n_components=n_comp, scale=True, max_iter=500).fit(xtr_p, y_tr)
        x_c = cca.transform(xtr_p)
        readout = LinearRegression().fit(x_c, y_tr)
        yhat = readout.predict(cca.transform(xva_p))
        rho = rsa_rho(yhat, y_va)
        if np.isfinite(rho) and rho > best_rsa:
            best_rsa = rho
            best_n = n_comp
            best = (cca, readout)
    assert best is not None
    cca, readout = best

    def predict(x, pca=eeg_pca, cca=cca, readout=readout):
        return np.asarray(readout.predict(cca.transform(pca.transform(x))), dtype=np.float64)

    return FittedMap("Reg. CCA", {"eeg_pca": n_eeg, "n_components": best_n}, predict)


def fit_krr(x_tr, y_tr, x_va, y_va) -> FittedMap:
    best = None
    best_rsa = float("-inf")
    best_params = {"alpha": 1.0, "gamma": 0.1}
    for alpha in np.logspace(-2, 2, 5):
        for gamma in np.logspace(-3, 0, 5):
            model = KernelRidge(alpha=float(alpha), kernel="rbf", gamma=float(gamma))
            model.fit(x_tr, y_tr)
            rho = rsa_rho(model.predict(x_va), y_va)
            if np.isfinite(rho) and rho > best_rsa:
                best_rsa = rho
                best = model
                best_params = {"alpha": float(alpha), "gamma": float(gamma)}
    assert best is not None
    return FittedMap("Kernel Ridge", best_params, lambda x, m=best: np.asarray(m.predict(x)))


def fit_mlp(
    x_tr, y_tr, x_va, y_va, *, device, max_epochs, patience, seed
) -> FittedMap:
    model = train_tiny_mlp(
        x_tr,
        y_tr,
        x_va,
        y_va,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
        device=device,
    )
    return FittedMap(
        "Tiny MLP",
        {"hidden": 64, "max_epochs": max_epochs, "patience": patience},
        lambda x, m=model, d=device: mlp_predict(m, x, d),
    )


def refit_with_params(name: str, params: dict, x_tr: np.ndarray, y_tr: np.ndarray) -> FittedMap:
    """Refit with hyperparameters frozen from the real-data fit."""
    if name == "Ridge":
        model = Ridge(alpha=params["alpha"]).fit(x_tr, y_tr)
        return FittedMap(name, params, model.predict)
    if name == "PLS":
        model = PLSRegression(n_components=params["n_components"], scale=True).fit(x_tr, y_tr)
        return FittedMap(
            name,
            params,
            lambda x, m=model: np.asarray(m.predict(x), dtype=np.float64),
        )
    if name == "Reg. CCA":
        n_eeg = int(min(params["eeg_pca"], x_tr.shape[0] - 1, x_tr.shape[1]))
        eeg_pca = PCA(n_components=n_eeg, random_state=0).fit(x_tr)
        xp = eeg_pca.transform(x_tr)
        n_c = int(
            min(
                params["n_components"],
                xp.shape[1],
                y_tr.shape[1],
                x_tr.shape[0] - 1,
            )
        )
        cca = CCA(n_components=max(1, n_c), scale=True, max_iter=500).fit(xp, y_tr)
        readout = LinearRegression().fit(cca.transform(xp), y_tr)

        def predict(x, pca=eeg_pca, cca=cca, readout=readout):
            return np.asarray(
                readout.predict(cca.transform(pca.transform(x))),
                dtype=np.float64,
            )

        return FittedMap(name, params, predict)
    if name == "Kernel Ridge":
        model = KernelRidge(
            alpha=params["alpha"],
            kernel="rbf",
            gamma=params["gamma"],
        ).fit(x_tr, y_tr)
        return FittedMap(name, params, lambda x, m=model: np.asarray(m.predict(x)))
    if name == "Tiny MLP":
        raise RuntimeError("Use refit_mlp_perm for Tiny MLP permutations.")
    raise RuntimeError(f"Unknown method {name!r}")


def refit_mlp_perm(
    params: dict,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    device: torch.device,
    seed: int,
) -> FittedMap:
    """Permutation null: same architecture, early-stop on shuffled train only."""
    model = train_tiny_mlp(
        x_tr,
        y_tr,
        x_tr,
        y_tr,
        max_epochs=int(params["max_epochs"]),
        patience=int(params["patience"]),
        seed=seed,
        device=device,
    )
    return FittedMap(
        "Tiny MLP",
        params,
        lambda x, m=model, d=device: mlp_predict(m, x, d),
    )


def permute_and_refit(
    fitted: FittedMap,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    n_perm: int,
    seed: int,
    refit,
) -> dict:
    rng = np.random.default_rng(seed)
    rsa_null: list[float] = []
    r1_null: list[float] = []
    for pi in range(n_perm):
        perm = rng.permutation(y_tr.shape[0])
        y_p = y_tr[perm]
        mapped = refit(x_tr, y_p, perm_idx=pi)
        yhat = mapped.predict(x_te)
        rsa_null.append(rsa_rho(yhat, y_te))
        r1_null.append(retrieval_metrics(yhat, y_te)["r1"])
    return {
        "n_permutations": n_perm,
        "test_rsa_null_mean": float(np.nanmean(rsa_null)) if rsa_null else float("nan"),
        "test_rsa_null_sd": float(np.nanstd(rsa_null, ddof=1)) if len(rsa_null) > 1 else 0.0,
        "test_r1_null_mean": float(np.nanmean(r1_null)) if r1_null else float("nan"),
        "test_r1_null_sd": float(np.nanstd(r1_null, ddof=1)) if len(r1_null) > 1 else 0.0,
        "test_rsa_null": rsa_null,
        "test_r1_null": r1_null,
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    pca_dims = [int(x) for x in args.pca_dims.split(",") if x.strip()]
    print(f"Device: {device}")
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
    print(
        f"Cache {args.cache_dir} | recordings={len(records)} | "
        f"split within_subject seed={args.split_seed} "
        f"val={args.val_fraction} test={args.test_fraction}"
    )
    print(
        f"Keys train={len(train_keys)} val={len(val_keys)} test={len(test_keys)} | "
        f"sentence_index train={len(train_sents)} val={len(val_sents)} test={len(test_sents)}"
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
    print(
        f"Train recordings for z-score stats: {int(train_mask.sum())} / {len(vectors)}"
    )
    z_stats = fit_subject_zscore_np(vectors[train_mask], subjects[train_mask])
    z_vectors = apply_subject_zscore_np(vectors, subjects, z_stats)
    print(f"Subject z-score: train-only stats for {len(z_stats)} subjects")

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
        raise SystemExit("Too few unique train texts for mapping.")

    from brain_qformer import FrozenSentenceEncoder

    text_encoder = FrozenSentenceEncoder(device=device)
    all_eval_texts = split_texts["train"] + split_texts["val"] + split_texts["test"]
    sbert_all = text_encoder.encode(all_eval_texts).cpu().numpy().astype(np.float64)
    sbert_by_text = {text: row for text, row in zip(all_eval_texts, sbert_all)}
    print(f"SBERT {FrozenSentenceEncoder.MODEL_NAME} dim={sbert_all.shape[1]} (L2-normalized)")

    x: dict[str, np.ndarray] = {}
    y_full: dict[str, np.ndarray] = {}
    n_subj: dict[str, list[int]] = {}
    for name in ("train", "val", "test"):
        proto, n_s = prototypes_for_texts(
            split_texts[name], text_to_indices, z_vectors, sentences, subjects
        )
        x[name] = proto
        y_full[name] = np.stack([sbert_by_text[t] for t in split_texts[name]])
        n_subj[name] = n_s
        print(
            f"{name}: n_texts={proto.shape[0]} EEG {proto.shape[1]}-d | "
            f"subjects/text mean={float(np.mean(n_s)):.1f} "
            f"min={min(n_s)} max={max(n_s)}"
        )

    y_pca: dict[int, dict[str, np.ndarray]] = {}
    pca_models: dict[int, PCA] = {}
    for k in pca_dims:
        n_comp = min(k, x["train"].shape[0] - 1, y_full["train"].shape[1])
        pca = PCA(n_components=n_comp, random_state=args.seed).fit(y_full["train"])
        pca_models[k] = pca
        y_pca[k] = {
            name: pca.transform(y_full[name]) for name in ("train", "val", "test")
        }
        ev = float(np.sum(pca.explained_variance_ratio_))
        print(f"PCA {k} (fit train only): n_components={n_comp} explained={ev:.3f}")

    rows_out: list[dict] = []
    raw_by_k: dict[int, dict] = {}
    for k in pca_dims:
        raw = {
            "method": "Raw EEG",
            "target_dim": k,
            "params": {},
            "train": {
                "rsa_mapped": float("nan"),
                "rsa_raw": rsa_rho(x["train"], y_pca[k]["train"]),
                "r1": float("nan"),
                "mrr": float("nan"),
            },
            "val": {
                "rsa_mapped": float("nan"),
                "rsa_raw": rsa_rho(x["val"], y_pca[k]["val"]),
                "r1": float("nan"),
                "mrr": float("nan"),
            },
            "test": {
                "rsa_mapped": float("nan"),
                "rsa_raw": rsa_rho(x["test"], y_pca[k]["test"]),
                "r1": float("nan"),
                "mrr": float("nan"),
            },
        }
        raw_by_k[k] = raw
        rows_out.append(raw)

    def evaluate_map(fitted: FittedMap, k: int) -> dict:
        metrics = {"method": fitted.name, "target_dim": k, "params": fitted.params}
        for name in ("train", "val", "test"):
            yhat = fitted.predict(x[name])
            metrics[name] = split_metrics(yhat, y_pca[k][name], x[name])
        metrics["train_test_rsa_gap"] = float(
            metrics["train"]["rsa_mapped"] - metrics["test"]["rsa_mapped"]
        )
        return metrics

    fitters = [
        ("Ridge", fit_ridge),
        ("PLS", fit_pls),
        ("Reg. CCA", fit_cca),
        ("Kernel Ridge", fit_krr),
    ]

    for k in pca_dims:
        x_tr, y_tr = x["train"], y_pca[k]["train"]
        x_va, y_va = x["val"], y_pca[k]["val"]
        print(f"\n===== Target PCA-{k} =====")
        for method_name, fitter in fitters:
            fitted = fitter(x_tr, y_tr, x_va, y_va)
            metrics = evaluate_map(fitted, k)
            print(
                f"{fitted.name:14s} params={fitted.params} | "
                f"train RSA {fmt(metrics['train']['rsa_mapped'])} "
                f"val {fmt(metrics['val']['rsa_mapped'])} "
                f"test {fmt(metrics['test']['rsa_mapped'])} "
                f"gap {fmt(metrics['train_test_rsa_gap'])} | "
                f"test R@1 {fmt(metrics['test']['r1'])} "
                f"MRR {fmt(metrics['test']['mrr'])} "
                f"(chance {fmt(metrics['test']['chance_r1'])})"
            )
            rows_out.append(metrics)

        mlp_fitted = fit_mlp(
            x_tr,
            y_tr,
            x_va,
            y_va,
            device=device,
            max_epochs=args.mlp_max_epochs,
            patience=args.mlp_patience,
            seed=args.seed,
        )
        mlp_metrics = evaluate_map(mlp_fitted, k)
        print(
            f"{'Tiny MLP':14s} params={mlp_fitted.params} | "
            f"train RSA {fmt(mlp_metrics['train']['rsa_mapped'])} "
            f"val {fmt(mlp_metrics['val']['rsa_mapped'])} "
            f"test {fmt(mlp_metrics['test']['rsa_mapped'])} "
            f"gap {fmt(mlp_metrics['train_test_rsa_gap'])} | "
            f"test R@1 {fmt(mlp_metrics['test']['r1'])} "
            f"MRR {fmt(mlp_metrics['test']['mrr'])}"
        )
        rows_out.append(mlp_metrics)

    print(f"\n===== Permutations n={args.n_permutations} =====")
    method_names = [name for name, _ in fitters] + ["Tiny MLP"]
    for k in pca_dims:
        x_tr, y_tr = x["train"], y_pca[k]["train"]
        x_te, y_te = x["test"], y_pca[k]["test"]
        for mi, method_name in enumerate(method_names):
            observed = next(
                r for r in rows_out if r["method"] == method_name and r["target_dim"] == k
            )
            perm_seed = args.perm_seed + k * 1000 + mi * 17
            if method_name == "Tiny MLP":
                mlp_params = {
                    **observed["params"],
                    "max_epochs": args.mlp_max_epochs,
                    "patience": args.mlp_patience,
                }

                def refit(xt, yt, perm_idx=0, p=mlp_params, sd=perm_seed):
                    return refit_mlp_perm(p, xt, yt, device, sd + int(perm_idx))

            else:

                def refit(xt, yt, perm_idx=0, n=method_name, p=observed["params"]):
                    del perm_idx
                    return refit_with_params(n, p, xt, yt)

            perm = permute_and_refit(
                FittedMap(method_name, observed["params"], lambda _x: None),
                x_tr,
                y_tr,
                x_te,
                y_te,
                args.n_permutations,
                perm_seed,
                refit,
            )
            perm["test_rsa_p"] = onesided_p(observed["test"]["rsa_mapped"], perm["test_rsa_null"])
            perm["test_r1_p"] = onesided_p(observed["test"]["r1"], perm["test_r1_null"])
            observed["permutation"] = {
                key: perm[key]
                for key in (
                    "n_permutations",
                    "test_rsa_null_mean",
                    "test_rsa_null_sd",
                    "test_r1_null_mean",
                    "test_r1_null_sd",
                    "test_rsa_p",
                    "test_r1_p",
                )
            }
            print(
                f"perm {method_name:14s} k={k} | "
                f"null RSA {fmt(perm['test_rsa_null_mean'])}±{fmt(perm['test_rsa_null_sd'])} "
                f"p={fmt(perm['test_rsa_p'])} | "
                f"null R@1 {fmt(perm['test_r1_null_mean'])} p={fmt(perm['test_r1_p'])}"
            )

    # Table: pick permutation-null row from the method with best mean val RSA
    mapped_rows = [r for r in rows_out if r["method"] != "Raw EEG"]
    best_val = max(
        mapped_rows,
        key=lambda r: r["val"]["rsa_mapped"] if np.isfinite(r["val"]["rsa_mapped"]) else -np.inf,
    )
    perm_row = {
        "method": "Permutation null",
        "target_dim": best_val["target_dim"],
        "params": {"source_method": best_val["method"]},
        "train": {"rsa_mapped": float("nan"), "r1": float("nan"), "mrr": float("nan")},
        "val": {"rsa_mapped": float("nan"), "r1": float("nan"), "mrr": float("nan")},
        "test": {
            "rsa_mapped": best_val.get("permutation", {}).get("test_rsa_null_mean", float("nan")),
            "r1": best_val.get("permutation", {}).get("test_r1_null_mean", float("nan")),
            "mrr": float("nan"),
            "rsa_raw": float("nan"),
        },
        "train_test_rsa_gap": float("nan"),
    }

    print("\n===== Summary table =====")
    header = (
        f"{'Method':<18} {'k':>4} {'Train RSA':>10} {'Val RSA':>10} {'Test RSA':>10} "
        f"{'gap':>8} {'Test R@1':>10} {'Test MRR':>10}"
    )
    print(header)
    table_rows = []
    for r in rows_out + [perm_row]:
        tr = r.get("train", {})
        va = r.get("val", {})
        te = r.get("test", {})
        rsa_tr = tr.get("rsa_mapped", tr.get("rsa_raw"))
        rsa_va = va.get("rsa_mapped", va.get("rsa_raw"))
        rsa_te = te.get("rsa_mapped") if r["method"] != "Raw EEG" else te.get("rsa_raw")
        gap = r.get("train_test_rsa_gap")
        if r["method"] == "Raw EEG":
            gap = float("nan")
            rsa_tr = float("nan")
            rsa_va = float("nan")
        line = (
            f"{r['method']:<18} {str(r['target_dim']):>4} {fmt(rsa_tr):>10} "
            f"{fmt(rsa_va):>10} {fmt(rsa_te):>10} {fmt(gap):>8} "
            f"{fmt(te.get('r1')):>10} {fmt(te.get('mrr')):>10}"
        )
        print(line)
        table_rows.append(
            {
                "method": r["method"],
                "target_dim": r["target_dim"],
                "train_rsa": rsa_tr,
                "val_rsa": rsa_va,
                "test_rsa": rsa_te,
                "train_test_rsa_gap": gap,
                "test_r1": te.get("r1"),
                "test_mrr": te.get("mrr"),
            }
        )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.report_dir / "table.csv"
    with csv_path.open("w", encoding="utf-8") as handle:
        handle.write(
            "method,target_dim,train_rsa,val_rsa,test_rsa,train_test_rsa_gap,test_r1,test_mrr\n"
        )
        for row in table_rows:
            handle.write(
                f"{row['method']},{row['target_dim']},"
                f"{row['train_rsa']},{row['val_rsa']},{row['test_rsa']},"
                f"{row['train_test_rsa_gap']},{row['test_r1']},{row['test_mrr']}\n"
            )
    print(f"Wrote {csv_path}")

    # Plot test RSA by method (use k with best val mapped RSA overall)
    plot_k = int(best_val["target_dim"])
    plot_rows = [r for r in rows_out if r["target_dim"] == plot_k]
    labels = []
    mapped = []
    raw_vals = []
    null_vals = []
    raw_rho = raw_by_k[plot_k]["test"]["rsa_raw"]
    for r in plot_rows:
        if r["method"] == "Raw EEG":
            continue
        labels.append(r["method"])
        mapped.append(r["test"]["rsa_mapped"])
        raw_vals.append(raw_rho)
        null_vals.append(r.get("permutation", {}).get("test_rsa_null_mean", float("nan")))
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    idx = np.arange(len(labels))
    width = 0.25
    ax.bar(idx - width, mapped, width, label="mapped test RSA", color="0.25")
    ax.bar(idx, raw_vals, width, label="raw EEG→text RSA", color="0.6")
    ax.bar(idx + width, null_vals, width, label="perm null", color="0.85", edgecolor="0.4")
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Spearman RSA")
    ax.set_title(f"Test RSA at PCA-{plot_k} (best val method {best_val['method']})")
    ax.axhline(0.0, color="0.7", linewidth=0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    plot_path = args.report_dir / "rsa_by_method.png"
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)
    print(f"Wrote {plot_path}")

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "eegnet_init": str(args.eegnet_init.resolve()),
        "cache_dir": str(args.cache_dir.resolve()),
        "split": {
            "mode": "within_subject",
            "val_fraction": args.val_fraction,
            "test_fraction": args.test_fraction,
            "seed": args.split_seed,
            "n_recordings": len(records),
            "n_keys_train": len(train_keys),
            "n_keys_val": len(val_keys),
            "n_keys_test": len(test_keys),
        },
        "counts": {
            "unique_train_texts": len(split_texts["train"]),
            "unique_val_texts": len(split_texts["val"]),
            "unique_test_texts": len(split_texts["test"]),
            "mixed_texts_dropped": n_mixed,
            "raw_unique_strings": len(text_to_indices),
            "subjects_with_train_zstats": sorted(z_stats),
            "n_subjects": len(z_stats),
            "eeg_dim": int(x["train"].shape[1]),
            "sbert_dim": int(y_full["train"].shape[1]),
            "pca_dims": pca_dims,
            "subjects_per_train_text_mean": float(np.mean(n_subj["train"])),
            "subjects_per_val_text_mean": float(np.mean(n_subj["val"])),
            "subjects_per_test_text_mean": float(np.mean(n_subj["test"])),
        },
        "pca_explained_variance": {
            str(k): float(np.sum(pca_models[k].explained_variance_ratio_)) for k in pca_dims
        },
        "best_val": {
            "method": best_val["method"],
            "target_dim": best_val["target_dim"],
            "val_rsa": best_val["val"]["rsa_mapped"],
            "test_rsa": best_val["test"]["rsa_mapped"],
        },
        "rows": rows_out,
        "permutation_null_row": perm_row,
        "table": table_rows,
    }
    json_path = args.report_dir / "results.json"
    json_path.write_text(json.dumps(jsonable(report), indent=2), encoding="utf-8")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
