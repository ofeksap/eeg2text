"""Symmetric CLIP contrastive loss for EEG-text retrieval.

Standard CLIP uses a B×B diagonal. Unique-text CLIP collapses duplicate SBERT
rows: EEG→text is many-to-one CE over unique sentences; text→EEG is
multi-positive InfoNCE over brains that share a sentence_index.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def clip_logits(
    brain_emb: torch.Tensor,
    text_emb: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_scale_max: float = 100.0,
) -> torch.Tensor:
    """
    Compute scaled similarity logits between brain and text embeddings.

    Args:
        brain_emb: (B, D) L2-normalized
        text_emb: (B, D) L2-normalized
        logit_scale: scalar log(1/temperature) parameter

    Returns:
        Logits of shape (B, B).
    """
    scale = logit_scale.exp().clamp(max=logit_scale_max)
    return scale * (brain_emb @ text_emb.T)


def clip_contrastive_loss(
    brain_emb: torch.Tensor,
    text_emb: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_scale_max: float = 100.0,
) -> torch.Tensor:
    """
    Symmetric CLIP loss with in-batch negatives.

    Returns:
        Scalar loss averaging EEG→text and text→EEG cross-entropy.
    """
    batch_size = brain_emb.size(0)
    labels = torch.arange(batch_size, device=brain_emb.device)
    logits = clip_logits(brain_emb, text_emb, logit_scale, logit_scale_max)

    loss_brain_to_text = F.cross_entropy(logits, labels)
    loss_text_to_brain = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_brain_to_text + loss_text_to_brain)


def unique_text_clip_loss(
    brain_emb: torch.Tensor,
    unique_text_emb: torch.Tensor,
    brain_to_text: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_scale_max: float = 100.0,
) -> torch.Tensor:
    """
    Symmetric CLIP with a unique-text gallery.

    EEG→text: many-to-one CE over the U unique SBERT vectors (label = sentence).
    Text→EEG: Khosla multi-positive InfoNCE — each unique text has all brains
    of that sentence as positives (denominator = all brains in the batch).

    When every text is unique (U = B, identity mapping), this matches
    ``clip_contrastive_loss``.
    """
    n_text = unique_text_emb.size(0)
    logits = clip_logits(brain_emb, unique_text_emb, logit_scale, logit_scale_max)

    loss_brain_to_text = F.cross_entropy(logits, brain_to_text)

    log_prob = logits.T - logits.T.logsumexp(dim=1, keepdim=True)
    pos = brain_to_text.unsqueeze(0) == torch.arange(
        n_text, device=brain_emb.device
    ).unsqueeze(1)
    n_pos = pos.sum(dim=1).to(dtype=logits.dtype).clamp_min(1.0)
    loss_text_to_brain = -(log_prob.masked_fill(~pos, 0.0).sum(dim=1) / n_pos).mean()
    return 0.5 * (loss_brain_to_text + loss_text_to_brain)


def conditional_tt_infonce(
    brain_emb: torch.Tensor,
    gallery_emb: torch.Tensor,
    labels: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_scale_max: float = 100.0,
) -> torch.Tensor:
    """One-positive EEG→text InfoNCE over a restricted (t, T) gallery.

    Gallery rows are contextual BERT words. The single positive is the
    matching sentence at the same textual position; same lexical items in
    other sentences stay negatives.
    """
    logits = clip_logits(brain_emb, gallery_emb, logit_scale, logit_scale_max)
    return F.cross_entropy(logits, labels)


def conditional_tt_top1(
    brain_emb: torch.Tensor,
    gallery_emb: torch.Tensor,
    labels: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_scale_max: float = 100.0,
) -> float:
    if brain_emb.size(0) == 0 or gallery_emb.size(0) == 0:
        return 0.0
    logits = clip_logits(brain_emb, gallery_emb, logit_scale, logit_scale_max)
    return float((logits.argmax(dim=1) == labels).float().mean().item())


def batch_top1_accuracy(
    brain_emb: torch.Tensor,
    text_emb: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_scale_max: float = 100.0,
) -> float:
    """Fraction of batch items where the matched text/brain pair has highest logit."""
    batch_size = brain_emb.size(0)
    if batch_size == 0:
        return 0.0

    labels = torch.arange(batch_size, device=brain_emb.device)
    logits = clip_logits(brain_emb, text_emb, logit_scale, logit_scale_max)

    brain_to_text = (logits.argmax(dim=1) == labels).float().mean().item()
    text_to_brain = (logits.argmax(dim=0) == labels).float().mean().item()
    return 0.5 * (brain_to_text + text_to_brain)


def unique_text_batch_accuracy(
    brain_emb: torch.Tensor,
    unique_text_emb: torch.Tensor,
    brain_to_text: torch.Tensor,
    logit_scale: torch.Tensor,
    logit_scale_max: float = 100.0,
) -> float:
    """Mean of EEG→unique-text top-1 and unique-text→EEG top-1 (hit if a true brain)."""
    if brain_emb.size(0) == 0 or unique_text_emb.size(0) == 0:
        return 0.0
    logits = clip_logits(brain_emb, unique_text_emb, logit_scale, logit_scale_max)
    brain_hit = (logits.argmax(dim=1) == brain_to_text).float().mean()
    pred_brain = logits.argmax(dim=0)
    text_ids = torch.arange(unique_text_emb.size(0), device=brain_emb.device)
    text_hit = (brain_to_text[pred_brain] == text_ids).float().mean()
    return (0.5 * (brain_hit + text_hit)).item()


def retrieval_top1_accuracy(brain_emb: torch.Tensor, text_emb: torch.Tensor) -> float:
    """
    Full retrieval top-1: each brain embedding ranked against all text embeddings.

    Args:
        brain_emb: (N, D) L2-normalized
        text_emb: (N, D) L2-normalized, aligned with brain_emb
    """
    return retrieval_metrics(brain_emb, text_emb, ks=(1,))["top1"]


def retrieval_ranks(
    brain_emb: torch.Tensor,
    text_emb: torch.Tensor,
    query_to_gallery: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    1-based rank of the matched text for each brain query.

    Args:
        brain_emb: (N, D) L2-normalized queries
        text_emb: (U, D) L2-normalized gallery. U == N when row-aligned.
        query_to_gallery: (N,) gallery row of the true sentence. Default: identity
            (row i matches gallery i).

    Returns:
        Long tensor of shape (N,) with ranks in [1, U].
    """
    n_query = brain_emb.size(0)
    if n_query == 0:
        return torch.empty(0, dtype=torch.long, device=brain_emb.device)

    if query_to_gallery is None:
        if brain_emb.size(0) != text_emb.size(0):
            raise ValueError(
                "Aligned retrieval requires equal query/gallery rows, "
                "or pass query_to_gallery."
            )
        labels = torch.arange(n_query, device=brain_emb.device)
    else:
        labels = query_to_gallery.to(device=brain_emb.device, dtype=torch.long)

    similarity = brain_emb @ text_emb.T
    order = similarity.argsort(dim=1, descending=True)
    matches = order == labels.unsqueeze(1)
    ranks = matches.float().argmax(dim=1) + 1
    return ranks.long()


def retrieval_metrics(
    brain_emb: torch.Tensor,
    text_emb: torch.Tensor,
    ks: tuple[int, ...] = (1, 5),
    query_to_gallery: torch.Tensor | None = None,
) -> dict[str, float]:
    """
    Compute top-k accuracy and mean reciprocal rank over a full candidate pool.

    Args:
        brain_emb: (N, D) L2-normalized query embeddings
        text_emb: (U, D) L2-normalized gallery embeddings
        ks: top-k cutoffs to report (e.g. 1, 5)
        query_to_gallery: (N,) true gallery row per query; default identity
    """
    n = brain_emb.size(0)
    if n == 0:
        metrics = {f"top{k}": 0.0 for k in ks}
        metrics["mrr"] = 0.0
        return metrics

    ranks = retrieval_ranks(
        brain_emb, text_emb, query_to_gallery=query_to_gallery
    ).float()
    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"top{k}"] = (ranks <= float(k)).float().mean().item()
    metrics["mrr"] = (1.0 / ranks).mean().item()
    return metrics


def pool_retrieval_metrics(
    brain_emb: torch.Tensor,
    text_emb: torch.Tensor,
    pool_sizes: tuple[int, ...] = (10, 50, 100),
    ks: tuple[int, ...] = (1, 5),
    seed: int = 42,
    query_to_gallery: torch.Tensor | None = None,
) -> dict[str, dict[str, float]]:
    """
    Evaluate retrieval inside random candidate pools of the given sizes.

    For each query, the pool always includes the true gallery text plus
    (pool_size - 1) other gallery rows sampled without replacement. ``full``
    uses the entire gallery. When ``query_to_gallery`` is set, queries and
    gallery can have different lengths (all EEG vs unique texts).
    """
    n_query = brain_emb.size(0)
    n_gallery = text_emb.size(0)
    results: dict[str, dict[str, float]] = {
        "full": retrieval_metrics(
            brain_emb, text_emb, ks=ks, query_to_gallery=query_to_gallery
        ),
    }
    if n_query == 0:
        for pool_size in pool_sizes:
            results[str(pool_size)] = {f"top{k}": 0.0 for k in ks}
            results[str(pool_size)]["mrr"] = 0.0
        return results

    if query_to_gallery is None:
        labels = torch.arange(n_query)
    else:
        labels = query_to_gallery.detach().cpu().long()

    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)

    for pool_size in pool_sizes:
        if pool_size >= n_gallery:
            results[str(pool_size)] = results["full"]
            continue

        all_ranks: list[float] = []
        for query_idx in range(n_query):
            true_g = int(labels[query_idx].item())
            other = [j for j in range(n_gallery) if j != true_g]
            perm = torch.randperm(len(other), generator=rng)[: pool_size - 1]
            candidate_idx = [true_g] + [other[int(i)] for i in perm.tolist()]

            query = brain_emb[query_idx : query_idx + 1]
            gallery = text_emb[candidate_idx]
            scores = (query @ gallery.T).squeeze(0)
            # True match is always at position 0 in this local gallery.
            rank = int((scores.argsort(descending=True) == 0).nonzero(as_tuple=False).item()) + 1
            all_ranks.append(float(rank))

        ranks_t = torch.tensor(all_ranks)
        pool_metrics: dict[str, float] = {}
        for k in ks:
            pool_metrics[f"top{k}"] = (ranks_t <= float(k)).float().mean().item()
        pool_metrics["mrr"] = (1.0 / ranks_t).mean().item()
        results[str(pool_size)] = pool_metrics

    return results
