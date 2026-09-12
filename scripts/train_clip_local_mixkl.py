#!/usr/bin/env python3
"""Length-matched local mix-KL + global mix-KL on frozen-EEGNet CLIP BERT.

Isolation: writes
  checkpoints/clip_bert_local_mixkl/
  reports/clip_bert_local_mixkl/
  reports/clip_bert_local_mixkl.json
Does not touch clip_bert_glove_combined, probe dirs, or either word-locked cache.

Warm-start BERT head from clip_bert_glove_combined/best.pt. Reset τ_E to 0.07.
EEGNet and GloVe head stay frozen.

Checkpoint on val exact-length unique-text R@1 among epochs with a positive
clean-vs-swap gap and non-collapsed full-gallery retrieval. Epoch 0 is the
warm-start eval before any new training.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from clip_local_mixkl import (
    ExactLengthBankSampler,
    LengthCandidateSampler,
    build_global_teacher,
    chance_normalized_score,
    drop_singleton_length_records,
    exact_length_unique_text_metrics,
    inspect_local_teacher_entropy,
    local_and_global_kl,
    select_mixkl_checkpoint,
    sentence_bootstrap_vs_epoch0,
    tau_from_logit_scale,
)
from dual_head_clip import (
    BERT_DIM,
    DualHeadClipModel,
    TaggedEegDataset,
    collate_tagged_batch,
    encode_input_text,
    fused_retrieval_metrics,
    l2_normalize_np,
)
from eeg_input_controls import apply_eeg_swap, build_swap_donors, text_n_words
from evaluate_clip_eeg_controls import load_test_meta
from global_text_split import DATASET_ZUCO1, DATASET_ZUCO2, Recording, build_global_split, filter_records
from torch.utils.data import DataLoader
from train_clip_bert_glove import encode_heads, make_train_loader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local + global mix-KL on the frozen-EEGNet CLIP BERT head.",
    )
    parser.add_argument("--cache-zuco1", type=Path, default=Path("../datasets/cache_word_locked_zuco1"))
    parser.add_argument("--cache-zuco2", type=Path, default=Path("../datasets/cache_word_locked"))
    parser.add_argument(
        "--clip-init",
        type=Path,
        default=Path("../checkpoints/clip_bert_glove_combined/best.pt"),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("../checkpoints/clip_bert_local_mixkl"),
    )
    parser.add_argument(
        "--plot-dir",
        type=Path,
        default=Path("../reports/clip_bert_local_mixkl"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("../reports/clip_bert_local_mixkl.json"),
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.2, help="Local identity mix.")
    parser.add_argument("--alpha-global", type=float, default=0.25, help="Global identity mix.")
    parser.add_argument("--beta", type=float, default=0.25, help="Weight on L_global. 0 = L_local only.")
    parser.add_argument("--tau-t", type=float, default=None, help="Local BERT teacher temperature. Default 0.05 unless --scan-local-tau.")
    parser.add_argument("--tau-t-global", type=float, default=0.05, help="Global BERT teacher temperature.")
    parser.add_argument(
        "--tau-t-candidates",
        type=str,
        default="0.01,0.02,0.03,0.05,0.07,0.1,0.15,0.2,0.3,0.5,1.0",
        help="Comma-separated τ_T grid for --scan-local-tau.",
    )
    parser.add_argument(
        "--scan-local-tau",
        action="store_true",
        help="Pick τ_T from a local-teacher entropy scan (not the global N-way scan).",
    )
    parser.add_argument("--tau-e-init", type=float, default=0.07)
    parser.add_argument("--n-h", type=int, default=12, help="Capped |H| including the anchor. Ignored for exact_all.")
    parser.add_argument("--n-r", type=int, default=4, help="Random negatives per anchor. Unused for exact_all / L_local-only.")
    parser.add_argument(
        "--local-bank",
        choices=("capped", "exact_all"),
        default="capped",
        help="capped: |H|=n-h with ±1 fill. exact_all: every same-length train text, skip singletons.",
    )
    parser.add_argument(
        "--skip-singleton-lengths",
        action="store_true",
        help="Drop train texts whose n_words is unique. Implied by --local-bank exact_all.",
    )
    parser.add_argument("--n-texts", type=int, default=16)
    parser.add_argument("--n-views", type=int, default=2)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--n-swap", type=int, default=5, help="Fixed EEG-swap maps averaged each val epoch.")
    parser.add_argument(
        "--full-r1-floor",
        type=float,
        default=0.5,
        help="Reject epochs with full R@1 < max(chance, this fraction of epoch-0 full R@1).",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--preload", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--unfreeze-eegnet",
        action="store_true",
        help="Train EEGNet conv/proj (BN stays frozen eval). GloVe stays frozen.",
    )
    parser.add_argument(
        "--unfreeze-eegnet-last-block",
        action="store_true",
        help="Train only EEGNet conv_sep_depth+conv_sep_point (implies --unfreeze-eegnet).",
    )
    parser.add_argument(
        "--eegnet-lr-mult",
        type=float,
        default=0.05,
        help="EEGNet LR = --lr times this (default 1/20).",
    )
    parser.add_argument(
        "--drift-n",
        type=int,
        default=400,
        help="Fixed val recordings for D_drift cosine vs epoch-0 z.",
    )
    parser.add_argument(
        "--select-bootstrap",
        action="store_true",
        help="Require sentence-identity bootstrap vs epoch 0 on ΔR@1_exact and Δ(clean-swap).",
    )
    parser.add_argument("--bootstrap-n", type=int, default=2000)
    parser.add_argument(
        "--bootstrap-pmin",
        type=float,
        default=0.95,
        help="Min bootstrap fraction with Δ>0 for both metrics.",
    )
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


@torch.no_grad()
def build_bert_bank(
    texts: list[str],
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, torch.Tensor]:
    from text_space_diagnostic import encode_bert_layers

    unique = sorted(set(texts))
    encode_inputs = [encode_input_text(t) for t in unique]
    print(f"Encoding BERT-L12 for {len(unique)} unique texts...")
    bert_mat = encode_bert_layers(encode_inputs, device, (12,), batch_size)[12]
    bert_mat = l2_normalize_np(np.asarray(bert_mat, dtype=np.float32))
    if bert_mat.shape[1] != BERT_DIM:
        raise RuntimeError(f"BERT-L12 dim {bert_mat.shape[1]} != {BERT_DIM}")
    bank = {text: torch.from_numpy(bert_mat[i]) for i, text in enumerate(unique)}
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return bank


def freeze_glove(model: DualHeadClipModel) -> None:
    for parameter in model.head_glove.parameters():
        parameter.requires_grad = False
    model.logit_scale_glove.requires_grad = False


def reset_tau_e(model: DualHeadClipModel, tau_e: float) -> None:
    model.logit_scale_bert.data.fill_(float(math.log(1.0 / float(tau_e))))


def swap_seed_list(base_seed: int, n_swap: int) -> list[int]:
    return [int(base_seed) + i * 10007 for i in range(int(n_swap))]


def first_recording_per_text(recs: list[Recording]) -> list[Recording]:
    seen: set[str] = set()
    out: list[Recording] = []
    for rec in recs:
        if rec.text in seen:
            continue
        seen.add(rec.text)
        out.append(rec)
    return out


def length_r2(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray) -> dict[str, float]:
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.preprocessing import StandardScaler

    if x_train.shape[0] < 2 or np.std(y_train) < 1e-12:
        return {"r2": float("nan"), "alpha": float("nan")}
    scaler = StandardScaler()
    ridge = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(scaler.fit_transform(x_train), y_train)
    pred = ridge.predict(scaler.transform(x_eval))
    return {"r2": float(r2_score(y_eval, pred)), "alpha": float(ridge.alpha_)}


def mean_pool_by_text(h_bert: torch.Tensor, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    groups: dict[str, list[int]] = {}
    for i, text in enumerate(texts):
        groups.setdefault(text, []).append(i)
    order = sorted(groups)
    rows = [h_bert[groups[t]].mean(dim=0).numpy() for t in order]
    y = np.asarray([float(text_n_words(t)) for t in order], dtype=np.float64)
    return np.stack(rows, axis=0).astype(np.float64), y


@torch.no_grad()
def encode_bert_queries(
    model: DualHeadClipModel,
    dataset: TaggedEegDataset,
    device: torch.device,
    batch_size: int,
    donors: list[int] | None = None,
    donor_eeg: list[np.ndarray] | None = None,
) -> tuple[torch.Tensor, list[str]]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_tagged_batch,
        num_workers=0,
    )
    parts: list[torch.Tensor] = []
    texts: list[str] = []
    offset = 0
    desc = "encode val" if donors is None else "encode val swap"
    for batch in tqdm(loader, desc=desc, leave=False):
        bsz = int(batch["eeg"].size(0))
        batch_idx = list(range(offset, offset + bsz))
        offset += bsz
        eeg = batch["eeg"].to(device)
        lengths = batch["lengths"].to(device)
        if donors is not None:
            if donor_eeg is None:
                raise ValueError("donor_eeg required for swap encoding.")
            eeg = apply_eeg_swap(eeg, lengths, batch_idx, donors, donor_eeg)
        h_bert, _h_glove = model(eeg, lengths, batch["subject_ids"])
        parts.append(h_bert.cpu())
        texts.extend(batch["sentence_texts"])
    return torch.cat(parts, dim=0), texts


@torch.no_grad()
def encode_z_queries(
    model: DualHeadClipModel,
    dataset: TaggedEegDataset,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, list[str], list[str]]:
    """128-D mean-pool EEGNet z (unnormalized), plus texts and subject ids."""
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_tagged_batch,
        num_workers=0,
    )
    parts: list[torch.Tensor] = []
    texts: list[str] = []
    subjects: list[str] = []
    for batch in tqdm(loader, desc="encode val z", leave=False):
        z = model.encode_z(
            batch["eeg"].to(device),
            batch["lengths"].to(device),
            batch["subject_ids"],
        )
        parts.append(z.cpu())
        texts.extend(batch["sentence_texts"])
        subjects.extend(str(s).upper() for s in batch["subject_ids"])
    return torch.cat(parts, dim=0), texts, subjects


def text_ids_from_strings(texts: list[str]) -> np.ndarray:
    seen: dict[str, int] = {}
    ids: list[int] = []
    for text in texts:
        if text not in seen:
            seen[text] = len(seen)
        ids.append(seen[text])
    return np.asarray(ids, dtype=np.int64)


def sentence_identity_z_auroc(
    z: torch.Tensor,
    subjects: list[str],
    texts: list[str],
    seed: int,
) -> dict[str, float]:
    """Held-out same/different-text z-AUROC on subject-z-scored 128-D z."""
    from probe_sentence_signal import pair_scores, subject_zscore

    vec = np.asarray(z.numpy(), dtype=np.float64)
    subj = np.asarray(subjects)
    z_vec = subject_zscore(vec, subj)
    stats = pair_scores(
        z_vec,
        subj,
        text_ids_from_strings(texts),
        max_neg_pairs=200_000,
        seed=int(seed),
    )
    return {
        "a_eeg": float(stats["auroc_same_vs_diff_sentence"]),
        "a_eeg_nn_top1": float(stats["cross_subject_nn_retrieval_top1"]),
        "a_eeg_nn_chance": float(stats["cross_subject_nn_chance"]),
        "a_eeg_n": float(stats["n_samples"]),
    }


def representation_drift(z0: torch.Tensor, z_e: torch.Tensor) -> float:
    """D_drift = 1 - mean_i cos(z_i^0, z_i^e)."""
    a = torch.nn.functional.normalize(z0.float(), dim=-1)
    b = torch.nn.functional.normalize(z_e.float(), dim=-1)
    return float(1.0 - (a * b).sum(dim=-1).mean().item())


def full_unique_text_metrics(
    h_bert: torch.Tensor,
    texts: list[str],
    bert_bank: dict[str, torch.Tensor],
) -> dict[str, float]:
    order: list[str] = []
    seen: dict[str, int] = {}
    for text in texts:
        if text not in seen:
            seen[text] = len(order)
            order.append(text)
    labels = torch.tensor([seen[t] for t in texts], dtype=torch.long)
    t_bert = torch.stack([bert_bank[t] for t in order], dim=0)
    sim = h_bert @ t_bert.T
    return fused_retrieval_metrics(sim, torch.zeros_like(sim), labels, w=1.0)


@torch.no_grad()
def val_kl_epoch(
    model: DualHeadClipModel,
    dataset: TaggedEegDataset,
    device: torch.device,
    batch_size: int,
    bert_bank: dict[str, torch.Tensor],
    val_order: list[str],
    val_bert: torch.Tensor | None,
    q_val: torch.Tensor | None,
    sampler: LengthCandidateSampler | ExactLengthBankSampler,
    seed: int,
    logit_scale: torch.Tensor,
    alpha: float,
    tau_t: float,
    beta: float,
) -> dict[str, float]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_tagged_batch,
        num_workers=0,
    )
    rng = np.random.default_rng(int(seed))
    totals: list[float] = []
    locals_: list[float] = []
    globals_: list[float] = []
    for batch in loader:
        h_bert, _h_glove = model(
            batch["eeg"].to(device),
            batch["lengths"].to(device),
            batch["subject_ids"],
        )
        loss, loss_local, loss_global, stats = local_and_global_kl(
            h_bert,
            batch["sentence_texts"],
            bert_bank,
            val_order,
            val_bert,
            q_val,
            sampler,
            rng,
            logit_scale,
            alpha,
            tau_t,
            beta,
        )
        if float(stats.get("n_used", 1.0)) <= 0:
            continue
        totals.append(float(loss.detach().item()))
        locals_.append(float(loss_local.detach().item()))
        globals_.append(float(loss_global.detach().item()))
    return {
        "val_kl": float(np.mean(totals)) if totals else float("nan"),
        "val_kl_local": float(np.mean(locals_)) if locals_ else float("nan"),
        "val_kl_global": float(np.mean(globals_)) if globals_ else float("nan"),
    }


def evaluate_val_epoch(
    model: DualHeadClipModel,
    val_ds: TaggedEegDataset,
    train_proto_ds: TaggedEegDataset,
    device: torch.device,
    batch_size: int,
    bert_bank: dict[str, torch.Tensor],
    swap_maps: list[list[int]],
    donor_eeg: list[np.ndarray],
    val_order: list[str],
    val_bert: torch.Tensor | None,
    q_val: torch.Tensor | None,
    val_sampler: LengthCandidateSampler | ExactLengthBankSampler,
    val_kl_seed: int,
    alpha: float,
    tau_t: float,
    beta: float,
) -> dict:
    h_clean, texts = encode_bert_queries(model, val_ds, device, batch_size)
    full = full_unique_text_metrics(h_clean, texts, bert_bank)
    exact = exact_length_unique_text_metrics(h_clean, texts, bert_bank)
    swap_r1: list[float] = []
    swap_hit_stack: list[np.ndarray] = []
    for donors in swap_maps:
        h_swap, texts_swap = encode_bert_queries(
            model, val_ds, device, batch_size, donors=donors, donor_eeg=donor_eeg
        )
        swap_metrics = exact_length_unique_text_metrics(h_swap, texts_swap, bert_bank)
        swap_r1.append(float(swap_metrics["top1"]))
        swap_hit_stack.append(np.asarray(swap_metrics["hits"], dtype=np.float64))
    r_swap = float(np.mean(swap_r1)) if swap_r1 else float("nan")
    if swap_hit_stack:
        swap_hits_mean = np.mean(np.stack(swap_hit_stack, axis=0), axis=0)
    else:
        swap_hits_mean = np.zeros(len(texts), dtype=np.float64)
    r_clean = float(exact["top1"])
    chance = float(exact["chance_top1"])
    s_clean = chance_normalized_score(r_clean, chance)
    s_swap = chance_normalized_score(r_swap, chance)
    delta = (r_clean - r_swap) / (1.0 - chance) if (1.0 - chance) > 1e-12 else float("nan")
    h_train, train_texts = encode_bert_queries(model, train_proto_ds, device, batch_size)
    x_tr, y_tr = mean_pool_by_text(h_train, train_texts)
    x_va, y_va = mean_pool_by_text(h_clean, texts)
    ridge = length_r2(x_tr, y_tr, x_va, y_va)
    kl = val_kl_epoch(
        model,
        val_ds,
        device,
        batch_size,
        bert_bank,
        val_order,
        val_bert,
        q_val,
        val_sampler,
        val_kl_seed,
        model.logit_scale_bert,
        alpha,
        tau_t,
        beta,
    )
    return {
        "exact_r1": r_clean,
        "exact_chance": chance,
        "exact_s": s_clean,
        "exact_mrr": float(exact["mrr"]),
        "exact_mean_k": float(exact["mean_k"]),
        "swap_r1_mean": r_swap,
        "swap_r1_each": swap_r1,
        "swap_s": s_swap,
        "delta_swap": float(r_clean - r_swap),
        "delta_swap_norm": float(delta),
        "full_r1": float(full["top1"]),
        "full_mrr": float(full["mrr"]),
        "full_chance": float(full["chance_top1"]),
        "length_r2": ridge["r2"],
        "length_r2_alpha": ridge["alpha"],
        "query_texts": list(texts),
        "exact_hits": list(exact["hits"]),
        "exact_ks": list(exact["ks"]),
        "swap_hits_mean": swap_hits_mean.astype(float).tolist(),
        **kl,
    }


def print_val_row(epoch: int, row: dict, train_bits: dict | None = None) -> None:
    prefix = f"Epoch {epoch:03d}"
    extra = ""
    if train_bits:
        extra = (
            f" | train L={train_bits['train_loss']:.4f} "
            f"L_local={train_bits['train_local']:.4f} L_global={train_bits['train_global']:.4f}"
        )
    print(
        f"{prefix}{extra} | exact R@1={row['exact_r1']:.4f} chance={row['exact_chance']:.4f} "
        f"S={row['exact_s']:.4f} | clean-swap={row['delta_swap']:.4f} "
        f"Δ_norm={row['delta_swap_norm']:.4f} | full R@1={row['full_r1']:.4f} "
        f"full MRR={row['full_mrr']:.4f} | length R2={row['length_r2']:.3f} "
        f"| val KL={row['val_kl']:.4f} | τ_E={row['tau_e']:.4f}"
        + (
            f" (init {float(row['tau_e_init']):g}, "
            f"Δ={float(row['tau_e']) - float(row['tau_e_init']):+.4f})"
            if row.get("tau_e_init") is not None
            else ""
        )
        + (
            f" | A_EEG={row['a_eeg']:.4f} | D_drift={row['d_drift']:.4f}"
            if row.get("a_eeg") is not None
            else ""
        )
        + (
            f" | boot P(ΔR@1>0)={boot['p_delta_exact_gt0']:.3f} "
            f"P(Δswap>0)={boot['p_delta_swap_gt0']:.3f} "
            f"ΔR@1={boot['delta_exact_r1']:+.4f} Δswap={boot['delta_swap']:+.4f}"
            if (boot := row.get("bootstrap_vs_epoch0"))
            else ""
        )
    )


@torch.no_grad()
def val_bert_unique_r1(
    model: DualHeadClipModel,
    dataset: TaggedEegDataset,
    bert_bank: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    h_bert, _h_glove, texts, _datasets = encode_heads(model, dataset, device, batch_size)
    order: list[str] = []
    seen: dict[str, int] = {}
    for text in texts:
        if text not in seen:
            seen[text] = len(order)
            order.append(text)
    labels = torch.tensor([seen[t] for t in texts], dtype=torch.long)
    t_bert = torch.stack([bert_bank[t] for t in order], dim=0)
    sim = h_bert @ t_bert.T
    return fused_retrieval_metrics(sim, torch.zeros_like(sim), labels, w=1.0)


@torch.no_grad()
def split_bert_r1(
    model: DualHeadClipModel,
    dataset: TaggedEegDataset,
    bert_bank: dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> dict[str, dict]:
    h_bert, _h_glove, texts, datasets = encode_heads(model, dataset, device, batch_size)
    scopes = {"pooled": None, DATASET_ZUCO1: DATASET_ZUCO1, DATASET_ZUCO2: DATASET_ZUCO2}
    out: dict[str, dict] = {}
    for scope_name, keep in scopes.items():
        if keep is None:
            idx = list(range(len(texts)))
        else:
            idx = [i for i, name in enumerate(datasets) if name == keep]
        if not idx:
            continue
        sub_texts = [texts[i] for i in idx]
        order: list[str] = []
        seen: dict[str, int] = {}
        for text in sub_texts:
            if text not in seen:
                seen[text] = len(order)
                order.append(text)
        labels = torch.tensor([seen[t] for t in sub_texts], dtype=torch.long)
        t_bert = torch.stack([bert_bank[t] for t in order], dim=0)
        sim = h_bert[idx] @ t_bert.T
        metrics = fused_retrieval_metrics(sim, torch.zeros_like(sim), labels, w=1.0)
        out[scope_name] = {
            "n": len(sub_texts),
            "n_unique_texts": len(order),
            "unique_text": metrics,
        }
    return out


def main() -> None:
    args = parse_args()
    if args.checkpoint is not None:
        args.skip_train = True
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not args.clip_init.exists():
        raise SystemExit(f"CLIP init checkpoint not found: {args.clip_init}")

    print("Building global unique-text split (union of 1.0 and 2.0)...")
    assigned, split_meta = build_global_split(
        args.cache_zuco1,
        args.cache_zuco2,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    print(json.dumps({k: v for k, v in split_meta.items() if k != "text_to_split"}, indent=2))

    train_recs_all = filter_records(assigned, splits={"train"})
    val_recs = filter_records(assigned, splits={"val"})
    test_recs = filter_records(assigned, splits={"test"})
    skip_single = bool(args.skip_singleton_lengths or args.local_bank == "exact_all")
    singleton_stats: dict | None = None
    if skip_single:
        train_recs, singleton_stats = drop_singleton_length_records(train_recs_all)
        print(
            "Dropped singleton-length train texts: "
            f"{singleton_stats['n_singleton_texts']} texts / "
            f"{singleton_stats['n_recs_before'] - singleton_stats['n_recs_after']} recs "
            f"(lengths {singleton_stats['singleton_lengths']})"
        )
    else:
        train_recs = train_recs_all
    print(
        f"Recordings train={len(train_recs)} (all={len(train_recs_all)}) "
        f"val={len(val_recs)} test={len(test_recs)}"
    )

    train_ds = TaggedEegDataset(train_recs, preload=args.preload)
    val_ds = TaggedEegDataset(val_recs, preload=args.preload)
    test_ds = TaggedEegDataset(test_recs, preload=False)
    train_loader = make_train_loader(
        train_ds, train_recs, args.n_texts, args.n_views, args.seed
    )
    print(f"Batches/epoch: {len(train_loader)} ({args.n_texts} texts × {args.n_views} views)")

    unique_texts = sorted({r.text for r in assigned})
    bert_bank = build_bert_bank(unique_texts, device)
    train_order = sorted({r.text for r in train_recs})
    print(f"BERT bank n={len(bert_bank)} | train unique={len(train_order)}")

    if args.local_bank == "exact_all":
        sampler = ExactLengthBankSampler(train_order)
        val_sampler: LengthCandidateSampler | ExactLengthBankSampler = ExactLengthBankSampler(
            sorted({r.text for r in val_recs})
        )
        print(
            f"Local bank=exact_all  eligible_train={len(sampler.eligible)} "
            f"max|H|={sampler.n_h}  |R|=0"
        )
    else:
        sampler = LengthCandidateSampler(train_order, n_h=args.n_h, n_r=args.n_r)
        val_sampler = LengthCandidateSampler(
            sorted({r.text for r in val_recs}), n_h=args.n_h, n_r=args.n_r
        )
        print(f"Local bank=capped |H|={args.n_h} |R|={args.n_r}")

    tau_scan: dict | None = None
    if args.scan_local_tau:
        taus = [float(x) for x in args.tau_t_candidates.split(",") if x.strip()]
        mode = "exact_all" if args.local_bank == "exact_all" else "capped"
        picked, rows, scan_summary = inspect_local_teacher_entropy(
            train_order,
            bert_bank,
            taus,
            mode=mode,
            n_h=args.n_h,
            seed=args.seed,
        )
        print(f"\nLocal teacher entropy scan (mode={mode}, not global N-way):")
        print(
            f"{'τ_T':>6}  {'H':>7}  {'H/log|H|':>9}  {'top1':>6}  {'top2':>6}"
        )
        for row in rows:
            mark = " <--" if abs(row["tau_t"] - picked) < 1e-12 else ""
            print(
                f"{row['tau_t']:6.3f}  {row['mean_entropy']:7.3f}  "
                f"{row['mean_h_over_log_h']:9.3f}  {row['mean_top1']:6.3f}  "
                f"{row['mean_top2']:6.3f}{mark}"
            )
        args.tau_t = float(picked)
        tau_scan = {"picked_tau": args.tau_t, "summary": scan_summary, "rows": rows}
        print(
            f"Picked τ_T={args.tau_t:g} (closest mean H to 0.5 log|H_i|="
            f"{scan_summary['target_half_log_h']:.3f})"
        )
    elif args.tau_t is None:
        args.tau_t = 0.05

    train_bert = None
    q_global = None
    val_order = sorted({r.text for r in val_recs})
    val_bert = None
    q_val = None
    if float(args.beta) != 0.0:
        train_bert = torch.stack([bert_bank[t] for t in train_order], dim=0).to(device)
        q_global = build_global_teacher(train_bert, args.alpha_global, args.tau_t_global).detach()
        val_bert = torch.stack([bert_bank[t] for t in val_order], dim=0).to(device)
        q_val = build_global_teacher(val_bert, args.alpha_global, args.tau_t_global).detach()
    print(
        f"Local α={args.alpha:g} τ_T={args.tau_t:g} | "
        f"global α_G={args.alpha_global:g} τ_T^G={args.tau_t_global:g} β={args.beta:g}"
    )
    if float(args.alpha) <= 0.0:
        print(
            "Teacher: one-hot identity q_ij=1[j=i] "
            "(InfoNCE / CE among exact-length texts; no semantic attraction)."
        )
    else:
        print(
            f"Teacher: mix-KL q* = (1-α)I + α q_sem  (α={args.alpha:g}, τ_T={args.tau_t:g})."
        )
    train_proto_ds = TaggedEegDataset(first_recording_per_text(train_recs_all), preload=False)

    print("Indexing val EEG for fixed swap donors...")
    val_meta, donor_eeg = load_test_meta(val_ds)
    swap_seeds = swap_seed_list(args.seed, args.n_swap)
    swap_maps: list[list[int]] = []
    swap_map_stats: list[dict] = []
    for seed in swap_seeds:
        donors, stats = build_swap_donors(
            [m["subject"] for m in val_meta],
            [m["dataset"] for m in val_meta],
            [m["text"] for m in val_meta],
            [m["length"] for m in val_meta],
            seed,
        )
        swap_maps.append(donors)
        swap_map_stats.append({"seed": int(seed), **stats})
        print(
            f"  swap seed={seed} exact_length={stats['exact_length_rate']:.3f} "
            f"mean|Δn|={stats['mean_abs_dn']:.2f} same_subject={stats['same_subject_rate']:.3f} "
            f"diff_text={stats['different_text_rate']:.3f}"
        )
    print(f"Reusing these {len(swap_maps)} swap maps every val epoch.")
    args.plot_dir.mkdir(parents=True, exist_ok=True)
    (args.plot_dir / "val_swap_maps.json").write_text(
        json.dumps(
            {"swap_seeds": swap_seeds, "swap_maps": swap_maps, "stats": swap_map_stats},
            indent=2,
        ),
        encoding="utf-8",
    )
    if tau_scan is not None:
        (args.plot_dir / "local_tau_scan.json").write_text(
            json.dumps(tau_scan, indent=2, default=str),
            encoding="utf-8",
        )
    val_kl_seed = int(args.seed) + 12345

    payload = torch.load(args.clip_init, map_location=device, weights_only=False)
    model = DualHeadClipModel(
        embed_dim=int(payload.get("embed_dim", 128)),
        hidden_dim=int(payload.get("mlp_hidden_dim", 256)),
        dropout=float(payload.get("mlp_dropout", 0.1)),
        logit_scale_init=args.tau_e_init,
    ).to(device)
    model.load_trained_state(payload["model"], payload.get("subject_ids"))
    freeze_glove(model)
    reset_tau_e(model, args.tau_e_init)
    if args.unfreeze_eegnet_last_block:
        args.unfreeze_eegnet = True
        model.unfreeze_eegnet(freeze_batchnorm=True, last_block_only=True)
    elif args.unfreeze_eegnet:
        model.unfreeze_eegnet(freeze_batchnorm=True, last_block_only=False)
    else:
        model.freeze_eegnet()
    print(
        f"Loaded CLIP init {args.clip_init} (epoch {payload.get('epoch')}, "
        f"val_r1_mean={payload.get('val_r1_mean')}, "
        f"val_exact_r1={payload.get('val_exact_r1')})"
    )
    print(
        f"Reset τ_E to {args.tau_e_init:g} "
        f"(logit_scale_bert={float(model.logit_scale_bert.detach()):.4f})"
    )

    head_params = list(model.head_bert.parameters()) + [model.logit_scale_bert]
    eegnet_params = model.eegnet_trainable_parameters() if args.unfreeze_eegnet else []
    n_head = sum(p.numel() for p in head_params if p.requires_grad)
    n_eeg_train = sum(p.numel() for p in eegnet_params)
    n_all = sum(p.numel() for p in model.parameters())
    n_eegnet = sum(p.numel() for p in model.eegnet.parameters())
    n_glove = sum(p.numel() for p in model.head_glove.parameters())
    eegnet_lr = float(args.lr) * float(args.eegnet_lr_mult)
    if args.unfreeze_eegnet:
        block = "last separable block" if args.unfreeze_eegnet_last_block else "full EEGNet"
        print(
            f"Unfrozen {block} (BN frozen) lr={eegnet_lr:g} "
            f"({args.eegnet_lr_mult:g} × BERT lr {args.lr:g}) | "
            f"trainable EEGNet={n_eeg_train:,} BERT+τ_E={n_head:,} / {n_all:,} | "
            f"GloVe frozen={n_glove:,}"
        )
        if n_eeg_train == 0:
            raise SystemExit("unfreeze-eegnet but no EEGNet parameters require grad.")
    else:
        print(
            f"Trainable BERT head+τ_E={n_head:,} / {n_all:,} | "
            f"frozen EEGNet={n_eegnet:,} GloVe={n_glove:,}"
        )
    if n_head == 0:
        raise SystemExit("No trainable BERT-head parameters.")

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.plot_dir.mkdir(parents=True, exist_ok=True)
    split_path = args.plot_dir / "global_text_split.json"
    split_path.write_text(
        json.dumps({k: v for k, v in split_meta.items() if k != "text_to_split"}, indent=2),
        encoding="utf-8",
    )
    best_path = args.checkpoint or (args.checkpoint_dir / "best.pt")
    history: list[dict] = []
    n_drift = min(int(args.drift_n), len(val_ds))
    drift_idx = np.sort(
        np.random.default_rng(int(args.seed)).choice(len(val_ds), size=n_drift, replace=False)
    )
    z0_drift: torch.Tensor | None = None
    print(f"Drift snapshot: {n_drift} val recordings (seed={args.seed}).")
    (args.plot_dir / "val_drift_idx.json").write_text(
        json.dumps({"n": n_drift, "seed": args.seed, "indices": drift_idx.tolist()}, indent=2),
        encoding="utf-8",
    )

    def pack_ckpt(epoch: int, val_row: dict, extra: dict | None = None) -> dict:
        out = {
            "model": model.state_dict(),
            "epoch": epoch,
            "val_exact_r1": val_row.get("exact_r1"),
            "val_delta_swap_norm": val_row.get("delta_swap_norm"),
            "val_full_r1": val_row.get("full_r1"),
            "val_a_eeg": val_row.get("a_eeg"),
            "val_d_drift": val_row.get("d_drift"),
            "val_r1_bert": val_row.get("full_r1"),
            "alpha": args.alpha,
            "teacher": (
                "onehot_identity"
                if float(args.alpha) <= 0.0
                else "mixkl_semantic"
            ),
            "alpha_global": args.alpha_global,
            "beta": args.beta,
            "tau_t": args.tau_t,
            "tau_t_global": args.tau_t_global,
            "tau_e": val_row.get("tau_e"),
            "tau_e_init": args.tau_e_init,
            "n_h": args.n_h,
            "n_r": args.n_r,
            "local_bank": args.local_bank,
            "skip_singleton_lengths": skip_single,
            "n_swap": args.n_swap,
            "swap_seeds": swap_seeds,
            "swap_maps": swap_maps,
            "swap_map_stats": swap_map_stats,
            "embed_dim": int(payload.get("embed_dim", 128)),
            "mlp_hidden_dim": int(payload.get("mlp_hidden_dim", 256)),
            "mlp_dropout": float(payload.get("mlp_dropout", 0.1)),
            "clip_init": str(args.clip_init.resolve()),
            "subject_ids": model._subject_ids,
            "frozen_eegnet": not bool(args.unfreeze_eegnet),
            "unfreeze_eegnet_last_block": bool(args.unfreeze_eegnet_last_block),
            "eegnet_lr": eegnet_lr if args.unfreeze_eegnet else 0.0,
            "eegnet_lr_mult": args.eegnet_lr_mult if args.unfreeze_eegnet else 0.0,
            "frozen_glove": True,
            "select_bootstrap": bool(args.select_bootstrap),
            "bootstrap_n": int(args.bootstrap_n),
            "bootstrap_pmin": float(args.bootstrap_pmin),
            "checkpoint_rule": (
                (
                    "max exact-length val unique-text R@1 among epochs with "
                    "delta_swap_norm>0, full R@1 intact, and sentence-bootstrap "
                    f"vs epoch 0 with P(ΔR@1_exact>0)>={args.bootstrap_pmin:g} "
                    f"and P(Δ(clean-swap)>0)>={args.bootstrap_pmin:g} "
                    f"(n_boot={args.bootstrap_n})"
                )
                if args.select_bootstrap
                else (
                    "max exact-length val unique-text R@1 among epochs with "
                    "delta_swap_norm>0 and full R@1 >= max(chance, "
                    f"{args.full_r1_floor:g} * epoch0 full R@1)"
                )
            ),
        }
        if extra:
            out.update(extra)
        return out

    def run_val(epoch: int, train_bits: dict | None = None) -> dict:
        tau_e = float(tau_from_logit_scale(model.logit_scale_bert).detach())
        val_row = evaluate_val_epoch(
            model,
            val_ds,
            train_proto_ds,
            device,
            args.eval_batch_size,
            bert_bank,
            swap_maps,
            donor_eeg,
            val_order,
            val_bert,
            q_val,
            val_sampler,
            val_kl_seed,
            args.alpha,
            args.tau_t,
            args.beta,
        )
        val_row["epoch"] = epoch
        val_row["tau_e"] = tau_e
        val_row["tau_e_init"] = float(args.tau_e_init)
        z_val, z_texts, z_subjects = encode_z_queries(
            model, val_ds, device, args.eval_batch_size
        )
        a_stats = sentence_identity_z_auroc(z_val, z_subjects, z_texts, args.seed)
        val_row.update(a_stats)
        z_drift = z_val[torch.as_tensor(drift_idx, dtype=torch.long)]
        nonlocal z0_drift
        if epoch == 0 or z0_drift is None:
            z0_drift = z_drift.detach().clone()
            val_row["d_drift"] = 0.0
        else:
            val_row["d_drift"] = representation_drift(z0_drift, z_drift)
        val_row["drift_n"] = float(n_drift)
        if train_bits:
            val_row.update(train_bits)
        if int(epoch) > 0:
            epoch0 = next(r for r in history if int(r["epoch"]) == 0)
            val_row["bootstrap_vs_epoch0"] = sentence_bootstrap_vs_epoch0(
                val_row,
                epoch0,
                n_boot=args.bootstrap_n,
                seed=args.bootstrap_seed,
            )
        history.append(val_row)
        print_val_row(epoch, val_row, train_bits)
        chosen, eligible = select_mixkl_checkpoint(
            history,
            full_r1_floor_frac=args.full_r1_floor,
            bootstrap=bool(args.select_bootstrap),
            bootstrap_pmin=args.bootstrap_pmin,
        )
        if int(chosen["epoch"]) == int(epoch):
            torch.save(
                pack_ckpt(
                    epoch,
                    val_row,
                    {"history": history, "eligible_found": eligible},
                ),
                best_path,
            )
            tag = "eligible" if eligible else "fallback epoch 0"
            print(f"Saved best checkpoint ({tag}): {best_path}")
        return val_row

    if not args.skip_train:
        if args.unfreeze_eegnet:
            optimizer = torch.optim.AdamW(
                [
                    {"params": head_params, "lr": args.lr},
                    {"params": eegnet_params, "lr": eegnet_lr},
                ],
                weight_decay=args.weight_decay,
            )
        else:
            optimizer = torch.optim.AdamW(
                head_params, lr=args.lr, weight_decay=args.weight_decay
            )
        rng = np.random.default_rng(args.seed)
        print("\n===== Epoch 000 warm-start (before any mix-KL step) =====")
        run_val(0)
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses: list[float] = []
            locals_: list[float] = []
            globals_: list[float] = []
            n_h_epoch: list[float] = []
            pm1_epoch: list[float] = []
            for batch in tqdm(train_loader, desc=f"epoch {epoch:03d}", leave=False):
                optimizer.zero_grad(set_to_none=True)
                h_bert, _h_glove = model(
                    batch["eeg"].to(device),
                    batch["lengths"].to(device),
                    batch["subject_ids"],
                )
                loss, loss_local, loss_global, stats = local_and_global_kl(
                    h_bert,
                    batch["sentence_texts"],
                    bert_bank,
                    train_order,
                    train_bert,
                    q_global,
                    sampler,
                    rng,
                    model.logit_scale_bert,
                    args.alpha,
                    args.tau_t,
                    args.beta,
                )
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
                locals_.append(float(loss_local.item()))
                globals_.append(float(loss_global.item()))
                n_h_epoch.append(float(stats["mean_n_h"]))
                pm1_epoch.append(float(stats["pm1_rate"]))
            train_bits = {
                "train_loss": float(np.mean(losses)),
                "train_local": float(np.mean(locals_)),
                "train_global": float(np.mean(globals_)),
                "mean_n_h": float(np.mean(n_h_epoch)),
                "pm1_rate": float(np.mean(pm1_epoch)),
            }
            run_val(epoch, train_bits)
        chosen, eligible = select_mixkl_checkpoint(
            history,
            full_r1_floor_frac=args.full_r1_floor,
            bootstrap=bool(args.select_bootstrap),
            bootstrap_pmin=args.bootstrap_pmin,
        )
        if args.select_bootstrap:
            tag = (
                "(eligible: bootstrap vs epoch 0)"
                if eligible
                else "(fallback: no epoch with bootstrap-supported ΔR@1 and Δswap vs epoch 0)"
            )
        else:
            tag = (
                "(eligible)"
                if eligible
                else "(fallback: no epoch with Δ_swap>0 and intact full R@1)"
            )
        print(
            f"Selected epoch {int(chosen['epoch'])} {tag} | "
            f"exact R@1={chosen['exact_r1']:.4f} Δ_norm={chosen['delta_swap_norm']:.4f} "
            f"full R@1={chosen['full_r1']:.4f}"
        )
    elif not best_path.is_file():
        raise SystemExit(f"--skip-train but missing {best_path}")

    payload_best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_trained_state(payload_best["model"], payload_best.get("subject_ids"))
    model.freeze_eegnet()
    freeze_glove(model)
    print(
        f"Loaded {best_path} (epoch {payload_best.get('epoch')}, "
        f"exact R@1={payload_best.get('val_exact_r1')}, "
        f"Δ_norm={payload_best.get('val_delta_swap_norm')}, "
        f"full R@1={payload_best.get('val_full_r1')})"
    )

    print("\n=== Unique-text BERT R@1 (every EEG is a query) ===")
    eval_out: dict[str, dict] = {}
    for split_name, ds in (("val", val_ds), ("test", test_ds)):
        eval_out[split_name] = split_bert_r1(
            model, ds, bert_bank, device, args.eval_batch_size
        )
        for scope, block in eval_out[split_name].items():
            sc = block["unique_text"]
            print(
                f"{split_name} {scope}: n={block['n']} unique={block['n_unique_texts']} | "
                f"R@1 {sc['top1']:.4f} (chance {sc['chance_top1']:.4f}) "
                f"R@5 {sc['top5']:.4f} MRR {sc['mrr']:.4f}"
            )

    summary = {
        "clip_init": str(args.clip_init.resolve()),
        "checkpoint": str(best_path.resolve()),
        "frozen_eegnet": not bool(args.unfreeze_eegnet),
        "unfreeze_eegnet_last_block": bool(args.unfreeze_eegnet_last_block),
        "eegnet_lr": eegnet_lr if args.unfreeze_eegnet else 0.0,
        "eegnet_lr_mult": args.eegnet_lr_mult if args.unfreeze_eegnet else 0.0,
        "frozen_glove": True,
        "alpha": args.alpha,
        "teacher": (
            "onehot_identity" if float(args.alpha) <= 0.0 else "mixkl_semantic"
        ),
        "alpha_global": args.alpha_global,
        "beta": args.beta,
        "tau_t": args.tau_t,
        "tau_t_global": args.tau_t_global,
        "tau_e_init": args.tau_e_init,
        "tau_e_best": payload_best.get("tau_e"),
        "lr": args.lr,
        "n_h": args.n_h,
        "n_r": args.n_r,
        "local_bank": args.local_bank,
        "skip_singleton_lengths": skip_single,
        "singleton_filter": singleton_stats,
        "tau_t_scanned": bool(args.scan_local_tau),
        "tau_scan": tau_scan,
        "n_swap": args.n_swap,
        "swap_seeds": swap_seeds,
        "swap_map_stats": swap_map_stats,
        "n_texts": args.n_texts,
        "n_views": args.n_views,
        "full_r1_floor": args.full_r1_floor,
        "select_bootstrap": bool(args.select_bootstrap),
        "bootstrap_n": int(args.bootstrap_n),
        "bootstrap_pmin": float(args.bootstrap_pmin),
        "best_epoch": payload_best.get("epoch"),
        "val_exact_r1": payload_best.get("val_exact_r1"),
        "val_delta_swap_norm": payload_best.get("val_delta_swap_norm"),
        "val_full_r1": payload_best.get("val_full_r1"),
        "val_a_eeg": payload_best.get("val_a_eeg"),
        "val_d_drift": payload_best.get("val_d_drift"),
        "val_r1_bert": payload_best.get("val_full_r1"),
        "checkpoint_rule": payload_best.get("checkpoint_rule"),
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "scorecard": eval_out,
        "history": history or payload_best.get("history"),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {args.output_json}")
    report_copy = args.plot_dir / args.output_json.name
    report_copy.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {report_copy}")


if __name__ == "__main__":
    main()
