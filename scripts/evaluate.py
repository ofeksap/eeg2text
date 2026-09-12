"""Retrieve sentences from EEG graph sequences using a trained checkpoint (V2)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Union

import h5py
import numpy as np
import torch

from brain_encoder import BrainRetrievalConfig, BrainRetrievalModel
from brain_qformer import BrainQFormerConfig, FrozenSentenceEncoder
from clip_loss import pool_retrieval_metrics
from dataset import (
    MultiSubjectRawZuCoDataset,
    MultiSubjectZuCoDataset,
    RawRetrievalSample,
    RetrievalSample,
    apply_bandpower_zscore,
    build_train_val_datasets,
    build_train_val_raw_datasets,
    collate_fixation_batch,
    collate_raw_fixation_batch,
    discover_mat_files,
    parse_subject_id,
)
from graph_encoder import GATEncoderConfig
from import_dataset import build_fixation_graph_sequence
from node_features import NodeFeatureExtractor
from temporal_transformer import TemporalTransformerConfig
from clip_loss import pool_retrieval_metrics
from dataset import (
    MultiSubjectRawZuCoDataset,
    MultiSubjectZuCoDataset,
    RawRetrievalSample,
    RetrievalSample,
    apply_bandpower_zscore,
    build_train_val_datasets,
    build_train_val_raw_datasets,
    collate_fixation_batch,
    collate_raw_fixation_batch,
    discover_mat_files,
    parse_subject_id,
)
from graph_encoder import GATEncoderConfig
from import_dataset import build_fixation_graph_sequence
from node_features import NodeFeatureExtractor

AnySample = Union[RetrievalSample, RawRetrievalSample]
AnyDataset = Union[MultiSubjectZuCoDataset, MultiSubjectRawZuCoDataset]


@dataclass(frozen=True)
class RetrievalResult:
    rank: int
    subject_id: str
    sentence_index: int
    score: float
    text: str
    is_correct: bool


def load_brain_model(
    checkpoint_path: Path,
    feature_dim: int,
    device: torch.device,
) -> BrainRetrievalModel:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ckpt_args = checkpoint.get("args") or {}
    ckpt_config = checkpoint.get("config") or {}
    use_eegnet = bool(
        ckpt_config.get("use_eegnet") or ckpt_args.get("eegnet")
    )
    use_cnn = bool(
        ckpt_config.get("use_cnn_frontend")
        or ckpt_args.get("raw")
        or ckpt_args.get("use_cnn_frontend")
    )
    if use_eegnet:
        use_cnn = False
    cnn_embed_dim = int(ckpt_config.get("cnn_embed_dim", 32))
    temporal_kwargs = dict(ckpt_config.get("temporal") or {})
    qformer_kwargs = dict(ckpt_config.get("qformer") or {})
    model = BrainRetrievalModel(
        BrainRetrievalConfig(
            gat=GATEncoderConfig(in_features=feature_dim),
            temporal=TemporalTransformerConfig(**temporal_kwargs) if temporal_kwargs else TemporalTransformerConfig(),
            qformer=BrainQFormerConfig(**qformer_kwargs) if qformer_kwargs else BrainQFormerConfig(),
            logit_scale_init=float(ckpt_config.get("logit_scale_init", 0.07)),
            use_cnn_frontend=use_cnn,
            cnn_embed_dim=cnn_embed_dim,
            use_eegnet=use_eegnet,
            eegnet_embed_dim=int(ckpt_config.get("eegnet_embed_dim", 128)),
            eegnet_dropout=float(ckpt_config.get("eegnet_dropout", 0.25)),
            per_trial_norm=bool(ckpt_config.get("per_trial_norm", ckpt_args.get("per_trial_norm", True))),
            eegnet_subject_zscore=bool(
                ckpt_config.get("eegnet_subject_zscore", ckpt_args.get("eegnet_subject_zscore", True))
            ),
            mean_pool_mlp=bool(ckpt_config.get("mean_pool_mlp", ckpt_args.get("mean_pool_mlp", False))),
            mlp_hidden_dim=int(ckpt_config.get("mlp_hidden_dim", ckpt_args.get("mlp_hidden_dim", 256))),
            mlp_dropout=float(ckpt_config.get("mlp_dropout", ckpt_args.get("mlp_dropout", 0.1))),
        )
    ).to(device)
    subject_ids = checkpoint.get("eegnet_subject_ids") or ckpt_config.get("eegnet_subject_ids") or []
    if use_eegnet and subject_ids:
        dim = int(ckpt_config.get("eegnet_embed_dim", 128))
        dummy = {
            sid: (torch.zeros(dim), torch.ones(dim)) for sid in subject_ids
        }
        model.set_eegnet_subject_stats(dummy)
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    if missing:
        print(f"Warning: missing keys in checkpoint: {sorted(missing)}")
    if unexpected:
        print(f"Warning: unexpected keys in checkpoint: {sorted(unexpected)}")
    if use_eegnet and subject_ids:
        model._eegnet_subject_ids = [sid.upper() for sid in subject_ids]
    model.eval()
    return model


def apply_temporal_shuffle_legacy(sample: RetrievalSample, seed: int = 0) -> RetrievalSample:
    """Control: randomly permute fixation order (breaks temporal structure)."""
    rng = np.random.default_rng(seed + sample.sentence_index)
    order = rng.permutation(sample.length)
    return replace(
        sample,
        node_features=sample.node_features[order],
        adjacency=sample.adjacency[order],
    )


def apply_temporal_shuffle_raw(sample: RawRetrievalSample, seed: int = 0) -> RawRetrievalSample:
    rng = np.random.default_rng(seed + sample.sentence_index)
    order = rng.permutation(sample.length)
    eeg_lengths = None if sample.eeg_lengths is None else sample.eeg_lengths[order]
    return replace(
        sample,
        eeg=sample.eeg[order],
        bandpowers=sample.bandpowers[order],
        adjacency=sample.adjacency[order],
        eeg_lengths=eeg_lengths,
    )


def apply_control(
    sample: AnySample,
    *,
    temporal_shuffle: bool = False,
    gaussian_noise: float = 0.0,
    seed: int = 0,
) -> AnySample:
    """
    Optional evaluation controls.

    ``temporal_shuffle`` is implemented. ``gaussian_noise`` is stubbed
    (flag accepted; noise not applied yet).
    """
    if gaussian_noise > 0.0:
        # Stub: reserved for a future additive noise control.
        pass
    if temporal_shuffle:
        if isinstance(sample, RawRetrievalSample):
            sample = apply_temporal_shuffle_raw(sample, seed=seed)
        else:
            sample = apply_temporal_shuffle_legacy(sample, seed=seed)
    return sample


def load_query_sample(
    mat_path: Path,
    sentence_index: int,
    min_fixations: int,
    device: torch.device,
    subject_id: str | None = None,
) -> RetrievalSample:
    """Load one sentence directly, even if it is outside the candidate pool."""
    subject_id = subject_id or parse_subject_id(mat_path)
    feature_extractor = NodeFeatureExtractor(device=device)
    with h5py.File(mat_path, "r") as mat_file:
        sequence = build_fixation_graph_sequence(
            mat_file["sentenceData"],
            sentence_index,
            node_feature_extractor=feature_extractor,
        )

    if len(sequence.graphs) < min_fixations:
        raise ValueError(
            f"Sentence {sentence_index} has {len(sequence.graphs)} fixations; "
            f"need at least {min_fixations}."
        )

    node_features = np.stack(
        [graph.node_features for graph in sequence.graphs],
        axis=0,
    ).astype(np.float32)
    adjacency = np.stack(
        [graph.adjacency for graph in sequence.graphs],
        axis=0,
    ).astype(np.float32)
    return RetrievalSample(
        subject_id=subject_id,
        sentence_index=sentence_index,
        sentence_text=sequence.sentence_text,
        node_features=node_features,
        adjacency=adjacency,
        length=len(sequence.graphs),
    )


def resolve_mat_path_for_subject(
    mat_paths: list[Path],
    subject_id: str,
) -> Path:
    subject_id = subject_id.upper()
    for path in mat_paths:
        if parse_subject_id(path) == subject_id:
            return path
    raise FileNotFoundError(f"No .mat file found for subject {subject_id}.")


def materialize_sample(dataset: AnyDataset, sample: AnySample) -> AnySample:
    """Apply dataset transforms (e.g. train-only subject z-score) if configured."""
    if isinstance(dataset, MultiSubjectRawZuCoDataset) and dataset.apply_zscore:
        if dataset.bandpower_stats is None:
            return sample
        assert isinstance(sample, RawRetrievalSample)
        return apply_bandpower_zscore(sample, dataset.bandpower_stats)
    return sample


def iter_eval_samples(dataset: AnyDataset):
    """Yield samples with the same transforms as ``dataset[i]``."""
    for sample in dataset.samples:
        yield materialize_sample(dataset, sample)


def get_query_sample(
    dataset: AnyDataset,
    mat_paths: list[Path],
    subject_id: str,
    sentence_index: int,
    min_fixations: int,
    device: torch.device,
) -> AnySample:
    subject_id = subject_id.upper()
    for sample in dataset.samples:
        if sample.subject_id == subject_id and sample.sentence_index == sentence_index:
            return materialize_sample(dataset, sample)
    if isinstance(dataset, MultiSubjectRawZuCoDataset):
        raise FileNotFoundError(
            f"Query ({subject_id}, sentence {sentence_index}) not in raw candidate pool. "
            "Stage-3 eval expects the sample to exist in --cache-dir."
        )
    print(
        f"Query ({subject_id}, sentence {sentence_index}) not in candidate pool; "
        "loading it separately."
    )
    mat_path = resolve_mat_path_for_subject(mat_paths, subject_id)
    return load_query_sample(
        mat_path,
        sentence_index,
        min_fixations,
        device,
        subject_id=subject_id,
    )


@torch.no_grad()
def encode_brain_sample(
    model: BrainRetrievalModel,
    sample: AnySample,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(sample, RawRetrievalSample):
        batch = collate_raw_fixation_batch([sample])
        assert batch.eeg is not None and batch.bandpowers is not None
        return model(
            None,
            batch.adjacency.to(device),
            batch.lengths.to(device),
            key_padding_mask=batch.key_padding_mask.to(device),
            eeg=batch.eeg.to(device),
            bandpowers=batch.bandpowers.to(device),
            subject_ids=batch.subject_ids,
        ).squeeze(0)

    batch = collate_fixation_batch([sample])
    return model(
        batch.node_features.to(device),
        batch.adjacency.to(device),
        batch.lengths.to(device),
    ).squeeze(0)


@torch.no_grad()
def build_candidate_bank(
    text_encoder: FrozenSentenceEncoder,
    dataset: AnyDataset,
) -> tuple[torch.Tensor, list[str], list[int], list[str]]:
    texts = [sample.sentence_text for sample in dataset.samples]
    subject_ids = [sample.subject_id for sample in dataset.samples]
    indices = [sample.sentence_index for sample in dataset.samples]
    embeddings = text_encoder.encode(texts).cpu()
    return embeddings, subject_ids, indices, texts


@torch.no_grad()
def retrieve_top_k(
    brain_embedding: torch.Tensor,
    text_bank: torch.Tensor,
    subject_ids: list[str],
    sentence_indices: list[int],
    texts: list[str],
    true_sentence_index: int,
    top_k: int,
) -> list[RetrievalResult]:
    """Rank gallery texts; correctness is by sentence_index (shared text id)."""
    scores = brain_embedding @ text_bank.T
    ranked = scores.argsort(descending=True)[:top_k]

    results: list[RetrievalResult] = []
    for rank, candidate_idx in enumerate(ranked.tolist(), start=1):
        sentence_index = sentence_indices[candidate_idx]
        results.append(
            RetrievalResult(
                rank=rank,
                subject_id=subject_ids[candidate_idx],
                sentence_index=sentence_index,
                score=float(scores[candidate_idx].item()),
                text=texts[candidate_idx],
                is_correct=sentence_index == true_sentence_index,
            )
        )
    return results


def select_candidate_dataset(
    full_dataset: AnyDataset,
    *,
    candidate_scope: str,
    query_subject_id: str | None,
    held_out_subject: str | None,
) -> AnyDataset:
    candidate_scope = candidate_scope.lower()
    if candidate_scope == "all_subjects":
        return full_dataset
    if candidate_scope == "same_subject":
        if not query_subject_id:
            raise ValueError("--candidate-scope same_subject requires --subject-id.")
        return full_dataset.filter_by_subject(query_subject_id)
    if candidate_scope == "held_out_only":
        subject = held_out_subject or query_subject_id
        if not subject:
            raise ValueError(
                "--candidate-scope held_out_only requires --held-out-subject "
                "or --subject-id."
            )
        return full_dataset.filter_by_subject(subject)
    raise ValueError(
        f"Unknown candidate scope {candidate_scope!r}. "
        "Expected same_subject, all_subjects, or held_out_only."
    )


def unique_text_dataset(dataset: AnyDataset) -> AnyDataset:
    """
    Deduplicate candidate texts by sentence_index (keep first subject occurrence).

    Useful for all_subjects pools where the same sentence text repeats per subject.
    """
    seen: set[int] = set()
    unique_samples = []
    for sample in dataset.samples:
        if sample.sentence_index in seen:
            continue
        seen.add(sample.sentence_index)
        unique_samples.append(sample)

    if isinstance(dataset, MultiSubjectRawZuCoDataset):
        return MultiSubjectRawZuCoDataset(
            cache_dir=dataset.cache_dir,
            samples=unique_samples,
            mat_paths=dataset.mat_paths,
            min_fixations=dataset.min_fixations,
            bandpower_stats=dataset.bandpower_stats,
            apply_zscore=dataset.apply_zscore,
        )
    return MultiSubjectZuCoDataset(
        samples=unique_samples,
        mat_paths=dataset.mat_paths,
        min_fixations=dataset.min_fixations,
        cache_dir=dataset.cache_dir,
        write_cache=False,
    )


@torch.no_grad()
def encode_dataset_aligned(
    model: BrainRetrievalModel,
    text_encoder: FrozenSentenceEncoder,
    dataset: AnyDataset,
    device: torch.device,
    *,
    temporal_shuffle: bool = False,
    gaussian_noise: float = 0.0,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    brain_embeddings: list[torch.Tensor] = []
    texts: list[str] = []
    for sample in iter_eval_samples(dataset):
        controlled = apply_control(
            sample,
            temporal_shuffle=temporal_shuffle,
            gaussian_noise=gaussian_noise,
            seed=seed,
        )
        brain_embeddings.append(encode_brain_sample(model, controlled, device).cpu())
        texts.append(sample.sentence_text)
    brain_matrix = torch.stack(brain_embeddings, dim=0)
    text_matrix = text_encoder.encode(texts).cpu()
    return brain_matrix, text_matrix


def mean_pool_by_sentence_index(
    brain_matrix: torch.Tensor,
    text_matrix: torch.Tensor,
    sentence_indices: list[int],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """
    Average brain embeddings that share a sentence_index; keep one text row.

    Mean of L2-normalized vectors is re-normalized. This is a diagnostic:
    shared sentence signal after cancelling subject-specific noise.
    """
    groups: dict[int, list[int]] = {}
    for row_idx, sent_idx in enumerate(sentence_indices):
        groups.setdefault(int(sent_idx), []).append(row_idx)

    pooled_brain: list[torch.Tensor] = []
    pooled_text: list[torch.Tensor] = []
    n_subjects: list[int] = []
    for sent_idx in sorted(groups):
        rows = groups[sent_idx]
        n_subjects.append(len(rows))
        mean_brain = brain_matrix[rows].mean(dim=0)
        pooled_brain.append(torch.nn.functional.normalize(mean_brain, dim=0))
        pooled_text.append(text_matrix[rows[0]])

    stats = {
        "n_unique_sentences": float(len(groups)),
        "mean_subjects_per_sentence": float(sum(n_subjects) / max(len(n_subjects), 1)),
        "min_subjects_per_sentence": float(min(n_subjects) if n_subjects else 0),
        "max_subjects_per_sentence": float(max(n_subjects) if n_subjects else 0),
    }
    return torch.stack(pooled_brain, dim=0), torch.stack(pooled_text, dim=0), stats


def unique_text_gallery_from_aligned(
    text_matrix: torch.Tensor,
    sentence_indices: list[int],
) -> tuple[torch.Tensor, torch.Tensor, list[int], dict[str, float]]:
    """
    Collapse duplicate SBERT rows by sentence_index; keep every EEG query.

    Returns unique text rows, a (N,) map from query row → unique gallery row,
    the source row of each unique text, and stats. Chance top-1 is 1 / n_unique_texts.
    """
    sent_to_u: dict[int, int] = {}
    unique_rows: list[int] = []
    for row_idx, sent_idx in enumerate(sentence_indices):
        sent_idx = int(sent_idx)
        if sent_idx not in sent_to_u:
            sent_to_u[sent_idx] = len(unique_rows)
            unique_rows.append(row_idx)

    gallery = text_matrix[unique_rows]
    query_to_gallery = torch.tensor(
        [sent_to_u[int(sent_idx)] for sent_idx in sentence_indices],
        dtype=torch.long,
    )
    n_unique = float(len(unique_rows))
    stats = {
        "n_queries": float(len(sentence_indices)),
        "n_unique_texts": n_unique,
        "chance_top1": float(1.0 / n_unique) if n_unique else 0.0,
    }
    return gallery, query_to_gallery, unique_rows, stats


@torch.no_grad()
def evaluate_dataset_retrieval(
    model: BrainRetrievalModel,
    text_encoder: FrozenSentenceEncoder,
    dataset: AnyDataset,
    device: torch.device,
    pool_sizes: tuple[int, ...] = (10, 50, 100),
    *,
    temporal_shuffle: bool = False,
    gaussian_noise: float = 0.0,
    seed: int = 0,
    pool_subjects: str = "none",
    unique_text_gallery: bool = False,
) -> dict[str, dict[str, float]]:
    brain_matrix, text_bank = encode_dataset_aligned(
        model,
        text_encoder,
        dataset,
        device,
        temporal_shuffle=temporal_shuffle,
        gaussian_noise=gaussian_noise,
        seed=seed,
    )
    if pool_subjects == "mean":
        sentence_indices = [sample.sentence_index for sample in iter_eval_samples(dataset)]
        brain_matrix, text_bank, pool_stats = mean_pool_by_sentence_index(
            brain_matrix, text_bank, sentence_indices
        )
        print(
            f"Mean-pooled subjects by sentence_index: "
            f"{int(pool_stats['n_unique_sentences'])} unique texts, "
            f"mean {pool_stats['mean_subjects_per_sentence']:.1f} recordings/text "
            f"(min {int(pool_stats['min_subjects_per_sentence'])}, "
            f"max {int(pool_stats['max_subjects_per_sentence'])})"
        )
        return pool_retrieval_metrics(
            brain_matrix,
            text_bank,
            pool_sizes=pool_sizes,
            ks=(1, 5),
            seed=seed,
        )

    query_to_gallery = None
    if unique_text_gallery:
        sentence_indices = [sample.sentence_index for sample in iter_eval_samples(dataset)]
        text_bank, query_to_gallery, _, gallery_stats = unique_text_gallery_from_aligned(
            text_bank, sentence_indices
        )
        print(
            f"Unique-text gallery: {int(gallery_stats['n_queries'])} EEG queries vs "
            f"{int(gallery_stats['n_unique_texts'])} unique sentences "
            f"(chance top-1 ≈ {gallery_stats['chance_top1']:.4f}). "
            "Queries are not pooled or dropped."
        )
    return pool_retrieval_metrics(
        brain_matrix,
        text_bank,
        pool_sizes=pool_sizes,
        ks=(1, 5),
        seed=seed,
        query_to_gallery=query_to_gallery,
    )


def parse_pool_sizes(raw: str) -> tuple[int, ...]:
    sizes: list[int] = []
    for part in raw.split(","):
        part = part.strip().lower()
        if not part or part == "full":
            continue
        sizes.append(int(part))
    return tuple(sizes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrieve ZuCo sentences from EEG using a trained brain encoder.",
    )
    parser.add_argument(
        "--mat-dir",
        type=Path,
        default=None,
        help="Directory of resultsY*_NR.mat files.",
    )
    parser.add_argument(
        "--mat-path",
        type=Path,
        default=None,
        help="Single subject .mat path (V1 alias).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).parent / "checkpoints" / "best.pt",
    )
    parser.add_argument("--subject-id", type=str, default=None)
    parser.add_argument("--sentence-index", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-fixations", type=int, default=2)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--max-sentences", type=int, default=None)
    parser.add_argument("--max-sentences-per-subject", type=int, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Stage-3: load raw EEG cache (eeg + bandpowers + adjacency).",
    )
    parser.add_argument(
        "--subject-zscore",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stage-3: apply train-only per-subject bandpower z-score (default on with --raw).",
    )
    parser.add_argument(
        "--candidate-scope",
        type=str,
        default="same_subject",
        choices=["same_subject", "all_subjects", "held_out_only"],
    )
    parser.add_argument(
        "--dedupe-texts",
        action="store_true",
        help="Shrink BOTH queries and gallery to one EEG per sentence_index "
        "(first subject only). Historical Stage 1–3 scorecard. Prefer "
        "--unique-text-gallery for all-EEG vs unique-text eval.",
    )
    parser.add_argument(
        "--unique-text-gallery",
        action="store_true",
        help="Keep every EEG query; rank against one SBERT vector per "
        "sentence_index. Correct if argmax_s cos(z_i, t_s) equals e_i's "
        "sentence_index. Do not combine with --dedupe-texts or --pool-subjects mean.",
    )
    parser.add_argument(
        "--pool-subjects",
        type=str,
        default="none",
        choices=["none", "mean"],
        help="Diagnostic: mean-pool brain embeddings that share sentence_index, "
        "then retrieve against one text per sentence. Do not combine with --dedupe-texts.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        choices=["within_subject", "mixed_subject", "loso"],
        help="If set, evaluate on the matching test split from training.",
    )
    parser.add_argument("--held-out-subject", type=str, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.0)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--pool-sizes",
        type=str,
        default="10,50,100,full",
        help="Comma-separated pool sizes for metrics (include 'full').",
    )
    parser.add_argument("--eval-all", action="store_true")
    parser.add_argument(
        "--temporal-shuffle",
        action="store_true",
        help="Control: shuffle fixation order before encoding.",
    )
    parser.add_argument(
        "--gaussian-noise",
        type=float,
        default=0.0,
        help="Stub control flag for future additive noise (not applied yet).",
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.mat_dir is None and args.mat_path is None:
        parser.error("Provide --mat-dir and/or --mat-path.")
    if args.split == "loso" and not (args.held_out_subject or args.subject_id):
        parser.error("--split loso requires --held-out-subject (or --subject-id).")
    if args.max_sentences_per_subject is None:
        args.max_sentences_per_subject = args.max_sentences
    if args.raw and args.cache_dir is None:
        parser.error("--raw requires --cache-dir pointing at datasets/cache_raw.")
    if args.pool_subjects == "mean" and args.dedupe_texts:
        parser.error(
            "--pool-subjects mean needs every subject's recording of a sentence; "
            "do not pass --dedupe-texts."
        )
    if args.unique_text_gallery and args.dedupe_texts:
        parser.error(
            "--unique-text-gallery keeps all EEG queries; do not pass --dedupe-texts."
        )
    if args.unique_text_gallery and args.pool_subjects == "mean":
        parser.error(
            "--unique-text-gallery and --pool-subjects mean are different evals; "
            "run them separately."
        )
    return args


def print_retrieval_report(
    sample: AnySample,
    results: list[RetrievalResult],
) -> None:
    print(f"\nQuery subject: {sample.subject_id}")
    print(f"Query sentence index: {sample.sentence_index}")
    print(f"Fixations: {sample.length}")
    print(f"True text:\n  {sample.sentence_text}\n")
    print(f"Top-{len(results)} retrieved sentences:")
    for result in results:
        marker = "OK" if result.is_correct else "--"
        preview = result.text if len(result.text) <= 120 else result.text[:117] + "..."
        print(
            f"  [{marker}] #{result.rank} | {result.subject_id} "
            f"idx={result.sentence_index:4d} | "
            f"score={result.score:+.4f} | {preview}"
        )

    top1_correct = results[0].is_correct if results else False
    print(f"\nTop-1 correct: {top1_correct}")


def print_metrics_table(metrics_by_pool: dict[str, dict[str, float]]) -> None:
    print("\nRetrieval metrics by candidate pool size:")
    header = f"{'pool':>8} | {'top1':>8} | {'top5':>8} | {'mrr':>8}"
    print(header)
    print("-" * len(header))
    for pool_name, metrics in metrics_by_pool.items():
        print(
            f"{pool_name:>8} | "
            f"{metrics.get('top1', 0.0):8.4f} | "
            f"{metrics.get('top5', 0.0):8.4f} | "
            f"{metrics.get('mrr', 0.0):8.4f}"
        )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    peek = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    peek_config = peek.get("config") or {}
    peek_args = peek.get("args") or {}
    if peek_config.get("use_eegnet") or peek_args.get("eegnet"):
        args.raw = True
        args.subject_zscore = False
        if args.cache_dir is None:
            raise ValueError(
                "EEGNet checkpoint requires --cache-dir pointing at datasets/cache_word_locked."
            )
        print("Checkpoint is EEGNet CLIP; loading word-locked cache (bandpower z-score off).")
    del peek

    mat_paths = discover_mat_files(
        mat_dir=args.mat_dir,
        mat_path=args.mat_path,
        max_subjects=args.max_subjects,
    )
    held_out = (args.held_out_subject or args.subject_id or "").upper() or None

    print("Loading candidate sentence pool...")
    if args.raw:
        if args.split is not None:
            if args.split == "loso" and held_out is None:
                raise ValueError("LOSO evaluation requires --held-out-subject.")
            _, _, test_dataset = build_train_val_raw_datasets(
                cache_dir=args.cache_dir,
                mat_path=args.mat_path,
                mat_dir=args.mat_dir,
                val_fraction=args.val_fraction,
                test_fraction=args.test_fraction if args.split != "loso" else 0.0,
                split=args.split,
                split_seed=args.split_seed,
                held_out_subject=held_out,
                min_fixations=args.min_fixations,
                max_subjects=args.max_subjects,
                max_sentences_per_subject=args.max_sentences_per_subject,
                subject_zscore=args.subject_zscore,
            )
            if test_dataset is None or len(test_dataset) == 0:
                raise RuntimeError(
                    f"Split {args.split!r} produced an empty test set. "
                    "For within/mixed splits, set --test-fraction > 0."
                )
            full_dataset: AnyDataset = test_dataset
            print(
                f"Using {args.split} raw test split "
                f"({len(full_dataset)} samples, subjects={full_dataset.subject_ids})"
            )
        else:
            # Without an explicit split, still fit z-score on a train-like partition
            # when subject_zscore is on so eval matches training hygiene.
            if args.subject_zscore:
                train_ds, _, _ = build_train_val_raw_datasets(
                    cache_dir=args.cache_dir,
                    mat_path=args.mat_path,
                    mat_dir=args.mat_dir,
                    val_fraction=args.val_fraction,
                    test_fraction=args.test_fraction,
                    split="within_subject",
                    split_seed=args.split_seed,
                    held_out_subject=held_out,
                    min_fixations=args.min_fixations,
                    max_subjects=args.max_subjects,
                    max_sentences_per_subject=args.max_sentences_per_subject,
                    subject_zscore=True,
                )
                full_dataset = MultiSubjectRawZuCoDataset(
                    cache_dir=args.cache_dir,
                    mat_paths=mat_paths,
                    min_fixations=args.min_fixations,
                    max_subjects=args.max_subjects,
                    max_sentences_per_subject=args.max_sentences_per_subject,
                    bandpower_stats=train_ds.bandpower_stats,
                    apply_zscore=True,
                )
            else:
                full_dataset = MultiSubjectRawZuCoDataset(
                    cache_dir=args.cache_dir,
                    mat_paths=mat_paths,
                    min_fixations=args.min_fixations,
                    max_subjects=args.max_subjects,
                    max_sentences_per_subject=args.max_sentences_per_subject,
                    apply_zscore=False,
                )
    elif args.split is not None:
        if args.split == "loso" and held_out is None:
            raise ValueError("LOSO evaluation requires --held-out-subject.")
        _, _, test_dataset = build_train_val_datasets(
            mat_path=args.mat_path,
            mat_dir=args.mat_dir,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction if args.split != "loso" else 0.0,
            split=args.split,
            split_seed=args.split_seed,
            held_out_subject=held_out,
            min_fixations=args.min_fixations,
            max_subjects=args.max_subjects,
            max_sentences_per_subject=args.max_sentences_per_subject,
            cache_dir=args.cache_dir,
            write_cache=True,
            device=device,
        )
        if test_dataset is None or len(test_dataset) == 0:
            raise RuntimeError(
                f"Split {args.split!r} produced an empty test set. "
                "For within/mixed splits, set --test-fraction > 0."
            )
        full_dataset = test_dataset
        print(
            f"Using {args.split} test split "
            f"({len(full_dataset)} samples, subjects={full_dataset.subject_ids})"
        )
    else:
        full_dataset = MultiSubjectZuCoDataset(
            mat_paths=mat_paths,
            min_fixations=args.min_fixations,
            max_subjects=args.max_subjects,
            max_sentences_per_subject=args.max_sentences_per_subject,
            cache_dir=args.cache_dir,
            device=device,
        )

    query_subject = args.subject_id.upper() if args.subject_id else None
    if query_subject is None and args.candidate_scope == "same_subject":
        if len(full_dataset.subject_ids) == 1:
            query_subject = full_dataset.subject_ids[0]
        elif args.sentence_index is not None:
            raise ValueError("--subject-id is required for multi-subject queries.")

    candidate_dataset = select_candidate_dataset(
        full_dataset,
        candidate_scope=args.candidate_scope,
        query_subject_id=query_subject,
        held_out_subject=held_out,
    )
    if args.dedupe_texts and args.candidate_scope == "all_subjects":
        candidate_dataset = unique_text_dataset(candidate_dataset)

    print(
        f"Candidate pool: {len(candidate_dataset)} samples "
        f"(scope={args.candidate_scope}, subjects={candidate_dataset.subject_ids})"
    )
    if args.pool_subjects == "mean":
        print(
            "Pooling: mean brain embedding per sentence_index "
            "(all subjects kept, then averaged)."
        )
    if args.unique_text_gallery:
        print(
            "Gallery: one unique sentence text per sentence_index; "
            "all EEG recordings remain queries."
        )

    model = load_brain_model(args.checkpoint, candidate_dataset.feature_dim, device)
    if model.config.use_eegnet:
        head = (
            f"mean-pool MLP {model.config.eegnet_embed_dim}→"
            f"{model.config.mlp_hidden_dim}→768"
            if model.config.mean_pool_mlp
            else "TT+Q-Former"
        )
        print(
            "Loaded checkpoint with EEGNet frontend "
            f"(head={head}, per_trial_norm={model.config.per_trial_norm}, "
            f"subject_zscore={model.config.eegnet_subject_zscore}, "
            f"n_subjects={len(model._eegnet_subject_ids)})."
        )
    elif model.config.use_cnn_frontend:
        print("Loaded checkpoint with CNN frontend.")
    text_encoder = FrozenSentenceEncoder(device=device)
    text_bank, bank_subjects, sentence_indices, texts = build_candidate_bank(
        text_encoder, candidate_dataset
    )
    if args.unique_text_gallery:
        text_bank, _, unique_rows, gallery_stats = unique_text_gallery_from_aligned(
            text_bank, sentence_indices
        )
        bank_subjects = [bank_subjects[i] for i in unique_rows]
        texts = [texts[i] for i in unique_rows]
        sentence_indices = [sentence_indices[i] for i in unique_rows]
        print(
            f"Single-query gallery collapsed to {int(gallery_stats['n_unique_texts'])} "
            f"unique texts (chance top-1 ≈ {gallery_stats['chance_top1']:.4f})."
        )

    pool_sizes = parse_pool_sizes(args.pool_sizes)

    if args.eval_all:
        metrics = evaluate_dataset_retrieval(
            model,
            text_encoder,
            candidate_dataset,
            device,
            pool_sizes=pool_sizes,
            temporal_shuffle=args.temporal_shuffle,
            gaussian_noise=args.gaussian_noise,
            seed=args.split_seed,
            pool_subjects=args.pool_subjects,
            unique_text_gallery=args.unique_text_gallery,
        )
        print_metrics_table(metrics)
        full = metrics.get("full", {})
        print(
            f"\nFull-pool summary — top1={full.get('top1', 0.0):.4f} "
            f"top5={full.get('top5', 0.0):.4f} mrr={full.get('mrr', 0.0):.4f}"
        )

    if args.sentence_index is None:
        if not args.eval_all:
            raise ValueError("Provide --sentence-index or pass --eval-all.")
        return

    if query_subject is None:
        raise ValueError("--subject-id is required with --sentence-index.")

    sample = get_query_sample(
        candidate_dataset,
        mat_paths,
        query_subject,
        args.sentence_index,
        args.min_fixations,
        device,
    )
    sample = apply_control(
        sample,
        temporal_shuffle=args.temporal_shuffle,
        gaussian_noise=args.gaussian_noise,
        seed=args.split_seed,
    )
    brain_embedding = encode_brain_sample(model, sample, device).cpu()
    results = retrieve_top_k(
        brain_embedding,
        text_bank,
        bank_subjects,
        sentence_indices,
        texts,
        true_sentence_index=sample.sentence_index,
        top_k=args.top_k,
    )
    print_retrieval_report(sample, results)


if __name__ == "__main__":
    main()
