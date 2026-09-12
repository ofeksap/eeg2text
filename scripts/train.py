"""Train EEG-text retrieval with symmetric CLIP loss."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from brain_encoder import BrainRetrievalConfig, BrainRetrievalModel
from brain_qformer import FrozenSentenceEncoder
from clip_loss import (
    batch_top1_accuracy,
    clip_contrastive_loss,
    retrieval_top1_accuracy,
    unique_text_batch_accuracy,
    unique_text_clip_loss,
)
from dataset import (
    GroupedSentenceBatchSampler,
    RetrievalBatch,
    build_train_val_datasets,
    build_train_val_raw_datasets,
    collate_fixation_batch,
    collate_raw_fixation_batch,
    sentence_to_row_indices,
)
from graph_encoder import GATEncoderConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EEG-text CLIP retrieval model.")
    parser.add_argument(
        "--mat-dir",
        type=Path,
        default=None,
        help="Directory of resultsY*_NR.mat files (multi-subject training).",
    )
    parser.add_argument(
        "--mat-path",
        type=Path,
        default=None,
        help="Single subject .mat file. Combine with --mat-dir or use alone.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Accumulate this many microbatches, then run CLIP on the concatenated "
        "embeddings (effective contrastive batch = batch-size × this). Encoder "
        "backward is one microbatch at a time so peak GPU memory stays at --batch-size.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--split",
        type=str,
        default="within_subject",
        choices=["within_subject", "mixed_subject", "loso"],
        help="How to split (subject, sentence) pairs into train/val.",
    )
    parser.add_argument(
        "--held-out-subject",
        type=str,
        default=None,
        help="Subject held out as test set when --split loso.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.0)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--min-fixations", type=int, default=2)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--max-sentences", type=int, default=None)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional dir of precomputed .npz feature caches.",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Stage-3: load raw EEG cache and train CNNNodeEncoder front-end.",
    )
    parser.add_argument(
        "--eegnet",
        action="store_true",
        help="Word-locked EEGNet front-end + Temporal Transformer + Q-Former CLIP. "
        "Loads the raw/word-locked cache; does not construct GAT. "
        "Pass --mean-pool-mlp to skip TT+Q-Former.",
    )
    parser.add_argument(
        "--eegnet-init",
        type=Path,
        default=None,
        help="EEGNet probe checkpoint (state dict key 'encoder'). "
        "Default: ../checkpoints/eegnet_probe/best.pt",
    )
    parser.add_argument(
        "--freeze-eegnet",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze EEGNet weights after loading the probe (default on). "
        "Pass --no-freeze-eegnet to finetune conv/proj with the CLIP head.",
    )
    parser.add_argument(
        "--eegnet-lr",
        type=float,
        default=None,
        help="Learning rate for EEGNet when unfrozen. Default: 0.1 × --lr.",
    )
    parser.add_argument(
        "--eegnet-freeze-bn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When EEGNet is unfrozen, keep BatchNorm eval and freeze BN affine "
        "(default on). Probe running stats stay fixed.",
    )
    parser.add_argument(
        "--per-trial-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Z-score each electrode over time on every word epoch (default on).",
    )
    parser.add_argument(
        "--eegnet-subject-zscore",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train-only per-subject z-score on 128-d EEGNet word tokens (default on).",
    )
    parser.add_argument(
        "--mean-pool-mlp",
        action="store_true",
        help="Skip Temporal Transformer + Q-Former. Mean-pool EEGNet word tokens "
        "and project 128→768 with a small MLP, then unique-text CLIP vs SBERT.",
    )
    parser.add_argument(
        "--mlp-hidden-dim",
        type=int,
        default=256,
        help="Hidden size of the mean-pool MLP projector (default 256).",
    )
    parser.add_argument(
        "--mlp-dropout",
        type=float,
        default=0.1,
        help="Dropout in the mean-pool MLP projector (default 0.1).",
    )
    parser.add_argument(
        "--unique-text-clip",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="EEG→text many-to-one CE over unique SBERT vectors + text→EEG "
        "multi-positive InfoNCE. Uses grouped N-texts × K-views sampling.",
    )
    parser.add_argument(
        "--clip-n-texts",
        type=int,
        default=16,
        help="Unique sentences per CLIP batch when --unique-text-clip is on.",
    )
    parser.add_argument(
        "--clip-n-views",
        type=int,
        default=2,
        help="Recordings per sentence in a grouped CLIP batch (need >= 2 for multi-positive).",
    )
    parser.add_argument(
        "--subject-zscore",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stage-3: per-subject bandpower z-score from train split only (default on with --raw).",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path(__file__).parent / "checkpoints")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--electrode-mask",
        action="store_true",
        default=False,
        help="Enable random electrode (lead) masking during training (off by default).",
    )
    parser.add_argument(
        "--electrode-mask-ratio",
        type=float,
        default=0.15,
        help="Fraction of electrodes to drop when masking is applied.",
    )
    parser.add_argument(
        "--electrode-mask-prob",
        type=float,
        default=1.0,
        help="Per-sample probability of applying electrode masking (when enabled).",
    )
    args = parser.parse_args()

    if args.mat_dir is None and args.mat_path is None:
        parser.error("Provide --mat-dir and/or --mat-path.")
    if args.split == "loso" and not args.held_out_subject:
        parser.error("--split loso requires --held-out-subject.")
    if args.raw and args.cache_dir is None:
        parser.error("--raw requires --cache-dir pointing at a raw EEG cache.")
    if args.eegnet and args.cache_dir is None:
        parser.error("--eegnet requires --cache-dir pointing at datasets/cache_word_locked.")
    if args.eegnet and args.raw:
        parser.error("Pass --eegnet or --raw, not both (EEGNet replaces the CNN+GAT front-end).")
    if args.mean_pool_mlp and not args.eegnet:
        parser.error("--mean-pool-mlp requires --eegnet.")
    if args.grad_accum_steps < 1:
        parser.error("--grad-accum-steps must be >= 1.")
    if args.unique_text_clip:
        if args.clip_n_texts < 2:
            parser.error("--clip-n-texts must be >= 2 with --unique-text-clip.")
        if args.clip_n_views < 2:
            parser.error("--clip-n-views must be >= 2 with --unique-text-clip.")
    if args.eegnet and args.eegnet_init is None:
        args.eegnet_init = Path(__file__).resolve().parent.parent / "checkpoints" / "eegnet_probe" / "best.pt"
    return args


def move_batch_to_device(batch: RetrievalBatch, device: torch.device) -> RetrievalBatch:
    return RetrievalBatch(
        node_features=batch.node_features.to(device),
        adjacency=batch.adjacency.to(device),
        lengths=batch.lengths.to(device),
        texts=batch.texts,
        sentence_indices=batch.sentence_indices,
        subject_ids=batch.subject_ids,
        key_padding_mask=batch.key_padding_mask.to(device),
        eeg=None if batch.eeg is None else batch.eeg.to(device),
        bandpowers=None if batch.bandpowers is None else batch.bandpowers.to(device),
    )


def split_retrieval_batch(batch: RetrievalBatch, chunk_size: int) -> list[RetrievalBatch]:
    """Split a collated batch into encoder-sized chunks (GradCache)."""
    n = len(batch.texts)
    if chunk_size <= 0 or chunk_size >= n:
        return [batch]
    chunks: list[RetrievalBatch] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sl = slice(start, end)
        chunks.append(
            RetrievalBatch(
                node_features=batch.node_features[sl],
                adjacency=batch.adjacency[sl],
                lengths=batch.lengths[sl],
                texts=batch.texts[start:end],
                sentence_indices=batch.sentence_indices[start:end],
                subject_ids=batch.subject_ids[start:end],
                key_padding_mask=batch.key_padding_mask[sl],
                eeg=None if batch.eeg is None else batch.eeg[sl],
                bandpowers=None if batch.bandpowers is None else batch.bandpowers[sl],
            )
        )
    return chunks


def unique_text_targets(
    texts: list[str],
    sentence_indices: list[int],
    text_encoder: FrozenSentenceEncoder,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode first-occurrence unique sentences; map each brain row to that gallery id."""
    first_text: dict[int, str] = {}
    order: list[int] = []
    for text, sent_idx in zip(texts, sentence_indices):
        if sent_idx not in first_text:
            first_text[sent_idx] = text
            order.append(sent_idx)
    unique_texts = [first_text[sent_idx] for sent_idx in order]
    sent_to_col = {sent_idx: col for col, sent_idx in enumerate(order)}
    brain_to_text = torch.tensor(
        [sent_to_col[sent_idx] for sent_idx in sentence_indices],
        device=device,
        dtype=torch.long,
    )
    with torch.no_grad():
        unique_text_emb = text_encoder.encode(unique_texts).clone().to(device)
    return unique_text_emb, brain_to_text


def encode_brain_batch(
    model: BrainRetrievalModel,
    batch: RetrievalBatch,
) -> torch.Tensor:
    if model.config.use_eegnet:
        return model(
            None,
            batch.adjacency,
            batch.lengths,
            key_padding_mask=batch.key_padding_mask,
            eeg=batch.eeg,
            subject_ids=batch.subject_ids,
        )
    if model.config.use_cnn_frontend:
        return model(
            None,
            batch.adjacency,
            batch.lengths,
            eeg=batch.eeg,
            bandpowers=batch.bandpowers,
        )
    return model(batch.node_features, batch.adjacency, batch.lengths)


def _clip_on_microbatches(
    model: BrainRetrievalModel,
    text_encoder: FrozenSentenceEncoder,
    host_batches: list[RetrievalBatch],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    unique_text_clip: bool = False,
) -> tuple[float, float]:
    """
    Symmetric CLIP on concatenated microbatches.

    When ``optimizer`` is set and there is more than one microbatch, this uses a
    GradCache-style two-pass: CLIP logits see the full concatenated batch, but
    the encoder backward runs one microbatch at a time (peak memory ≈ --batch-size).
    """
    texts = [text for batch in host_batches for text in batch.texts]
    sentence_indices = [idx for batch in host_batches for idx in batch.sentence_indices]
    sizes = [len(batch.texts) for batch in host_batches]

    if unique_text_clip:
        text_emb, brain_to_text = unique_text_targets(
            texts, sentence_indices, text_encoder, device
        )

        def _loss_and_top1(brain_emb: torch.Tensor) -> tuple[torch.Tensor, float]:
            loss = unique_text_clip_loss(
                brain_emb, text_emb, brain_to_text, model.logit_scale
            )
            top1 = unique_text_batch_accuracy(
                brain_emb, text_emb, brain_to_text, model.logit_scale
            )
            return loss, top1
    else:
        with torch.no_grad():
            text_emb = text_encoder.encode(texts).clone()

        def _loss_and_top1(brain_emb: torch.Tensor) -> tuple[torch.Tensor, float]:
            loss = clip_contrastive_loss(brain_emb, text_emb, model.logit_scale)
            top1 = batch_top1_accuracy(brain_emb, text_emb, model.logit_scale)
            return loss, top1

    if optimizer is None:
        parts: list[torch.Tensor] = []
        with torch.no_grad():
            for host_batch in host_batches:
                batch = move_batch_to_device(host_batch, device)
                parts.append(encode_brain_batch(model, batch))
        brain_emb = torch.cat(parts, dim=0)
        loss, top1 = _loss_and_top1(brain_emb)
        return loss.item(), top1

    if len(host_batches) == 1:
        batch = move_batch_to_device(host_batches[0], device)
        brain_emb = encode_brain_batch(model, batch)
        loss, top1 = _loss_and_top1(brain_emb)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return loss.item(), top1

    cached: list[torch.Tensor] = []
    with torch.no_grad():
        for host_batch in host_batches:
            batch = move_batch_to_device(host_batch, device)
            cached.append(encode_brain_batch(model, batch).detach())
    brain_all = torch.cat(cached, dim=0).requires_grad_(True)
    loss, top1 = _loss_and_top1(brain_all)
    loss.backward()
    grads = [grad.contiguous() for grad in torch.split(brain_all.grad, sizes, dim=0)]
    del brain_all, cached

    for host_batch, grad in zip(host_batches, grads):
        batch = move_batch_to_device(host_batch, device)
        emb = encode_brain_batch(model, batch)
        emb.backward(grad)

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.item(), top1


@torch.no_grad()
def encode_dataset_brain_embeddings(
    model: BrainRetrievalModel,
    dataloader: DataLoader,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    embeddings: list[torch.Tensor] = []
    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        brain_emb = encode_brain_batch(model, batch)
        embeddings.append(brain_emb.cpu())
    return torch.cat(embeddings, dim=0)


@torch.no_grad()
def encode_dataset_text_embeddings(
    text_encoder: FrozenSentenceEncoder,
    dataloader: DataLoader,
) -> torch.Tensor:
    embeddings: list[torch.Tensor] = []
    for batch in dataloader:
        text_emb = text_encoder.encode(batch.texts).cpu()
        embeddings.append(text_emb)
    return torch.cat(embeddings, dim=0)


def run_epoch(
    model: BrainRetrievalModel,
    text_encoder: FrozenSentenceEncoder,
    dataloader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_accum_steps: int = 1,
    unique_text_clip: bool = False,
    encoder_chunk_size: int | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_top1 = 0.0
    num_steps = 0
    buffer: list[RetrievalBatch] = []
    n_microbatches = len(dataloader)

    if is_train:
        optimizer.zero_grad(set_to_none=True)

    for micro_idx, host_batch in enumerate(dataloader, start=1):
        if unique_text_clip:
            chunks = split_retrieval_batch(
                host_batch, encoder_chunk_size or host_batch.lengths.size(0)
            )
            loss, top1 = _clip_on_microbatches(
                model,
                text_encoder,
                chunks,
                device,
                optimizer=optimizer,
                unique_text_clip=True,
            )
            total_loss += loss
            total_top1 += top1
            num_steps += 1
            continue

        buffer.append(host_batch)
        is_last = micro_idx == n_microbatches
        if len(buffer) < grad_accum_steps and not is_last:
            continue

        loss, top1 = _clip_on_microbatches(
            model, text_encoder, buffer, device, optimizer=optimizer
        )
        total_loss += loss
        total_top1 += top1
        num_steps += 1
        buffer = []

    return {
        "loss": total_loss / max(num_steps, 1),
        "batch_top1": total_top1 / max(num_steps, 1),
    }


def evaluate_full_retrieval(
    model: BrainRetrievalModel,
    text_encoder: FrozenSentenceEncoder,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    brain_emb = encode_dataset_brain_embeddings(model, dataloader, device)
    text_emb = encode_dataset_text_embeddings(text_encoder, dataloader)
    return retrieval_top1_accuracy(brain_emb, text_emb)


def save_checkpoint(
    path: Path,
    model: BrainRetrievalModel,
    epoch: int,
    val_metrics: dict[str, float],
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "epoch": epoch,
        "val_metrics": val_metrics,
        "args": vars(args),
        "config": {
            "gat": asdict(model.config.gat),
            "temporal": asdict(model.config.temporal),
            "qformer": asdict(model.config.qformer),
            "logit_scale_init": model.config.logit_scale_init,
            "use_cnn_frontend": model.config.use_cnn_frontend,
            "cnn_embed_dim": model.config.cnn_embed_dim,
            "use_eegnet": model.config.use_eegnet,
            "eegnet_embed_dim": model.config.eegnet_embed_dim,
            "eegnet_dropout": model.config.eegnet_dropout,
            "per_trial_norm": model.config.per_trial_norm,
            "eegnet_subject_zscore": model.config.eegnet_subject_zscore,
            "mean_pool_mlp": model.config.mean_pool_mlp,
            "mlp_hidden_dim": model.config.mlp_hidden_dim,
            "mlp_dropout": model.config.mlp_dropout,
        },
        "eegnet_subject_ids": list(model._eegnet_subject_ids),
    }
    torch.save(payload, path)


def write_run_summary(
    path: Path,
    *,
    status: str,
    epoch: int,
    args: argparse.Namespace,
    best_val_top1: float,
    best_epoch: int,
    checkpoint_path: Path,
    train_size: int,
    val_size: int,
    last_epoch_metrics: dict[str, float],
) -> None:
    """Write last_run.json; called every epoch so it survives preemption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": status,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "epoch": epoch,
        "total_epochs": args.epochs,
        "best_val_retrieval_top1": best_val_top1,
        "best_epoch": best_epoch,
        "checkpoint": str(checkpoint_path),
        "train_size": train_size,
        "val_size": val_size,
        "split": args.split,
        "split_seed": args.split_seed,
        "raw": bool(getattr(args, "raw", False)),
        "eegnet": bool(getattr(args, "eegnet", False)),
        "freeze_eegnet": bool(getattr(args, "freeze_eegnet", False)),
        "eegnet_lr": getattr(args, "eegnet_lr", None),
        "eegnet_freeze_bn": bool(getattr(args, "eegnet_freeze_bn", False)),
        "per_trial_norm": bool(getattr(args, "per_trial_norm", False)),
        "mean_pool_mlp": bool(getattr(args, "mean_pool_mlp", False)),
        "mlp_hidden_dim": int(getattr(args, "mlp_hidden_dim", 256)),
        "unique_text_clip": bool(getattr(args, "unique_text_clip", False)),
        "clip_n_texts": int(getattr(args, "clip_n_texts", 0)),
        "clip_n_views": int(getattr(args, "clip_n_views", 0)),
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_clip_batch": args.batch_size * args.grad_accum_steps,
        "last_epoch_metrics": last_epoch_metrics,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    held_out = (args.held_out_subject or "").upper() or None
    use_eegnet = bool(args.eegnet)
    if use_eegnet:
        train_dataset, val_dataset, _ = build_train_val_raw_datasets(
            cache_dir=args.cache_dir,
            mat_path=args.mat_path,
            mat_dir=args.mat_dir,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            split=args.split,
            split_seed=args.split_seed,
            held_out_subject=held_out,
            min_fixations=args.min_fixations,
            max_subjects=args.max_subjects,
            max_sentences=args.max_sentences,
            subject_zscore=False,
        )
        collate_fn = collate_raw_fixation_batch
        use_cnn_frontend = False
        print(
            f"EEGNet CLIP | per_trial_norm={args.per_trial_norm} | "
            f"subject_zscore_128d={args.eegnet_subject_zscore} | "
            f"eeg_len={train_dataset.eeg_len}"
        )
        if args.mean_pool_mlp:
            print(
                f"CLIP head: mean-pool + MLP "
                f"{128}→{args.mlp_hidden_dim}→768 (no TT/Q-Former)"
            )
    elif args.raw:
        train_dataset, val_dataset, _ = build_train_val_raw_datasets(
            cache_dir=args.cache_dir,
            mat_path=args.mat_path,
            mat_dir=args.mat_dir,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            split=args.split,
            split_seed=args.split_seed,
            held_out_subject=held_out,
            min_fixations=args.min_fixations,
            max_subjects=args.max_subjects,
            max_sentences=args.max_sentences,
            subject_zscore=args.subject_zscore,
        )
        collate_fn = collate_raw_fixation_batch
        use_cnn_frontend = True
        print(
            f"Stage-3 raw mode | subject_zscore={args.subject_zscore} | "
            f"eeg_len={train_dataset.eeg_len} | feature_dim={train_dataset.feature_dim}"
        )
    else:
        train_dataset, val_dataset, _ = build_train_val_datasets(
            mat_path=args.mat_path,
            mat_dir=args.mat_dir,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            split=args.split,
            split_seed=args.split_seed,
            held_out_subject=held_out,
            min_fixations=args.min_fixations,
            max_subjects=args.max_subjects,
            max_sentences=args.max_sentences,
            cache_dir=args.cache_dir,
            device=device,
        )
        collate_fn = collate_fixation_batch
        use_cnn_frontend = False

    print(
        f"Split: {args.split} | subjects: {train_dataset.subject_ids} | "
        f"Train sentences: {len(train_dataset)} | Val sentences: {len(val_dataset)}"
    )
    if args.unique_text_clip:
        print(
            f"Unique-text CLIP | {args.clip_n_texts} texts × {args.clip_n_views} views "
            f"= {args.clip_n_texts * args.clip_n_views} brains | "
            f"encoder chunk {args.batch_size}"
        )
    else:
        print(
            f"Microbatch {args.batch_size} × accum {args.grad_accum_steps} "
            f"= CLIP batch {args.batch_size * args.grad_accum_steps}"
        )

    if args.unique_text_clip:
        train_sent_map = sentence_to_row_indices(train_dataset)
        val_sent_map = sentence_to_row_indices(val_dataset)
        n_val_usable = sum(1 for idxs in val_sent_map.values() if len(idxs) >= args.clip_n_views)
        val_n_texts = min(args.clip_n_texts, n_val_usable)
        if val_n_texts < 2:
            raise RuntimeError(
                f"Val split has {n_val_usable} sentences with {args.clip_n_views} "
                "recordings; need at least 2 for unique-text CLIP."
            )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=GroupedSentenceBatchSampler(
                train_sent_map,
                n_texts=args.clip_n_texts,
                n_views=args.clip_n_views,
                seed=args.split_seed,
            ),
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )
        val_loss_loader = DataLoader(
            val_dataset,
            batch_sampler=GroupedSentenceBatchSampler(
                val_sent_map,
                n_texts=val_n_texts,
                n_views=args.clip_n_views,
                seed=args.split_seed + 1,
            ),
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
        )
        val_loss_loader = val_loader

    model_config = BrainRetrievalConfig(
        gat=GATEncoderConfig(
            in_features=train_dataset.feature_dim,
            electrode_mask=args.electrode_mask,
            electrode_mask_ratio=args.electrode_mask_ratio,
            electrode_mask_prob=args.electrode_mask_prob,
        ),
        use_cnn_frontend=use_cnn_frontend,
        use_eegnet=use_eegnet,
        per_trial_norm=bool(args.per_trial_norm) if use_eegnet else False,
        eegnet_subject_zscore=bool(args.eegnet_subject_zscore) if use_eegnet else False,
        mean_pool_mlp=bool(getattr(args, "mean_pool_mlp", False)),
        mlp_hidden_dim=int(getattr(args, "mlp_hidden_dim", 256)),
        mlp_dropout=float(getattr(args, "mlp_dropout", 0.1)),
    )
    model = BrainRetrievalModel(model_config).to(device)
    if use_eegnet:
        assert args.eegnet_init is not None
        if not args.eegnet_init.exists():
            raise FileNotFoundError(f"EEGNet probe checkpoint not found: {args.eegnet_init}")
        model.load_eegnet_probe(args.eegnet_init)
        print(f"Loaded EEGNet probe weights: {args.eegnet_init}")
        if args.freeze_eegnet:
            model.freeze_eegnet()
            head = "mean-pool MLP + logit_scale" if args.mean_pool_mlp else "Temporal Transformer + Q-Former + logit_scale"
            print(f"EEGNet frozen (train {head}).")
        else:
            if args.eegnet_freeze_bn:
                model.freeze_eegnet_batchnorm()
                print("EEGNet unfrozen (BatchNorm frozen at probe stats).")
            else:
                print("EEGNet unfrozen (including BatchNorm).")
        if args.eegnet_subject_zscore:
            print("Fitting train-only 128-d subject mean/std...")
            model.fit_eegnet_subject_stats(train_dataset, batch_size=args.batch_size, device=device)
            print(f"EEGNet subject z-score: {len(model._eegnet_subject_ids)} subjects")
        n_eegnet = sum(p.numel() for p in model.eegnet_encoder.parameters())  # type: ignore[union-attr]
        if args.mean_pool_mlp:
            n_mlp = sum(p.numel() for p in model.mean_pool_mlp_proj.parameters())  # type: ignore[union-attr]
            print(
                f"EEGNet frontend ON | params={n_eegnet:,} | "
                f"MLP projector params={n_mlp:,} | GAT/TT/Q-Former not constructed"
            )
        else:
            print(
                f"EEGNet frontend ON | params={n_eegnet:,} | "
                f"d_model={model.config.temporal.d_model} | GAT not constructed"
            )
    if use_cnn_frontend:
        n_cnn = sum(p.numel() for p in model.cnn_encoder.parameters())  # type: ignore[union-attr]
        print(f"CNN frontend ON | params={n_cnn:,} | gat.in_features={model.config.gat.in_features}")
    if args.electrode_mask and not use_eegnet:
        print(
            f"Electrode masking ON | ratio={args.electrode_mask_ratio} "
            f"prob={args.electrode_mask_prob}"
        )
    else:
        print("Electrode masking OFF")
    text_encoder = FrozenSentenceEncoder(device=device)
    if use_eegnet and not args.freeze_eegnet:
        eegnet_lr = args.eegnet_lr if args.eegnet_lr is not None else args.lr * 0.1
        eegnet_params = [p for p in model.eegnet_encoder.parameters() if p.requires_grad]  # type: ignore[union-attr]
        eegnet_ids = {id(p) for p in eegnet_params}
        head_params = [
            p for p in model.parameters() if p.requires_grad and id(p) not in eegnet_ids
        ]
        n_eegnet_train = sum(p.numel() for p in eegnet_params)
        n_head_train = sum(p.numel() for p in head_params)
        head_name = "MLP projector" if args.mean_pool_mlp else "TT/Q-Former"
        print(
            f"Trainable params: EEGNet {n_eegnet_train:,} @ lr={eegnet_lr:g} | "
            f"{head_name} {n_head_train:,} @ lr={args.lr:g}"
        )
        optimizer = torch.optim.AdamW(
            [
                {"params": head_params, "lr": args.lr},
                {"params": eegnet_params, "lr": eegnet_lr},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in trainable)
        n_all = sum(p.numel() for p in model.parameters())
        print(f"Trainable params: {n_train:,} / {n_all:,}")
        optimizer = torch.optim.AdamW(
            trainable,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    best_val_top1 = -1.0
    best_epoch = 0
    best_checkpoint_path = args.checkpoint_dir / "best.pt"
    summary_path = args.checkpoint_dir / "last_run.json"

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            text_encoder,
            train_loader,
            device,
            optimizer,
            grad_accum_steps=args.grad_accum_steps,
            unique_text_clip=args.unique_text_clip,
            encoder_chunk_size=args.batch_size,
        )
        val_metrics = run_epoch(
            model,
            text_encoder,
            val_loss_loader,
            device,
            optimizer=None,
            grad_accum_steps=args.grad_accum_steps,
            unique_text_clip=args.unique_text_clip,
            encoder_chunk_size=args.batch_size,
        )
        val_retrieval_top1 = evaluate_full_retrieval(model, text_encoder, val_loader, device)
        temperature = model.temperature.item()

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_metrics['loss']:.4f} top1 {train_metrics['batch_top1']:.3f} | "
            f"val loss {val_metrics['loss']:.4f} top1 {val_metrics['batch_top1']:.3f} | "
            f"val retrieval@1 {val_retrieval_top1:.3f} | "
            f"tau {temperature:.4f}"
        )

        val_summary = {
            **val_metrics,
            "retrieval_top1": val_retrieval_top1,
            "temperature": temperature,
        }
        if val_retrieval_top1 > best_val_top1:
            best_val_top1 = val_retrieval_top1
            best_epoch = epoch
            save_checkpoint(best_checkpoint_path, model, epoch, val_summary, args)
            print(f"Saved best checkpoint: {best_checkpoint_path}")

        write_run_summary(
            summary_path,
            status="running",
            epoch=epoch,
            args=args,
            best_val_top1=best_val_top1,
            best_epoch=best_epoch,
            checkpoint_path=best_checkpoint_path,
            train_size=len(train_dataset),
            val_size=len(val_dataset),
            last_epoch_metrics=val_summary,
        )

    write_run_summary(
        summary_path,
        status="finished",
        epoch=args.epochs,
        args=args,
        best_val_top1=best_val_top1,
        best_epoch=best_epoch,
        checkpoint_path=best_checkpoint_path,
        train_size=len(train_dataset),
        val_size=len(val_dataset),
        last_epoch_metrics=val_summary,
    )
    print(f"Best val retrieval@1: {best_val_top1:.4f}")


if __name__ == "__main__":
    main()
