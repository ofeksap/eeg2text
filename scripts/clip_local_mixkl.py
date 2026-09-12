"""Length-matched local mix-KL + global mix-KL in CLIP BERT space.

Teachers are off-diagonal BERT-L12 softmax (same as the mix-KL that worked).
Students are softmax of cos(e_i, t_j) / τ_E over a candidate set or the
full train text bank. EEGNet is not updated here.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from dual_head_clip import LOGIT_SCALE_MAX
from eeg_input_controls import chance_normalized_score, text_n_words


def offdiag_softmax(sim: torch.Tensor, tau: float) -> torch.Tensor:
    """Row softmax over j ≠ i."""
    n = sim.size(0)
    if n <= 1:
        return torch.zeros_like(sim)
    logits = sim / float(tau)
    eye = torch.eye(n, device=sim.device, dtype=torch.bool)
    return torch.softmax(logits.masked_fill(eye, float("-inf")), dim=-1)


def mix_identity_teacher(q_sem: torch.Tensor, alpha: float) -> torch.Tensor:
    """q* = (1-α) I + α q_sem, with q_sem off-diagonal (rows sum to 1)."""
    n = q_sem.size(0)
    eye = torch.eye(n, device=q_sem.device, dtype=q_sem.dtype)
    return (1.0 - float(alpha)) * eye + float(alpha) * q_sem


def tau_from_logit_scale(logit_scale: torch.Tensor) -> torch.Tensor:
    scale = logit_scale.exp().clamp(max=LOGIT_SCALE_MAX)
    return 1.0 / scale


def student_log_probs(
    query: torch.Tensor,
    keys: torch.Tensor,
    logit_scale: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """log softmax_j (cos(query, keys_j) / τ_E). query (B, D), keys (B, K, D) or (N, D)."""
    query = F.normalize(query, dim=-1)
    scale = logit_scale.exp().clamp(max=LOGIT_SCALE_MAX)
    if keys.ndim == 2:
        keys = F.normalize(keys, dim=-1)
        logits = scale * (query @ keys.T)
        return logits.log_softmax(dim=-1)
    keys = keys / keys.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    logits = scale * torch.einsum("bd,bkd->bk", query, keys)
    if valid is not None:
        logits = logits.masked_fill(~valid, float("-inf"))
    return logits.log_softmax(dim=-1)


def kl_qp(log_p: torch.Tensor, q: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """Mean_i KL(q_i || p_i). q is detached. Invalid slots must have q=0."""
    q = q.detach()
    log_q = q.clamp_min(1e-12).log()
    if valid is not None:
        log_p = torch.where(valid, log_p, torch.zeros_like(log_p))
        log_q = torch.where(q > 0, log_q, torch.zeros_like(log_q))
    return (q * (log_q - log_p)).sum(dim=-1).mean()


def _shuffle(rng: np.random.Generator, items: list[str]) -> list[str]:
    if not items:
        return []
    order = rng.permutation(len(items))
    return [items[int(i)] for i in order]


class LengthCandidateSampler:
    """H_i = {i} ∪ same-n (then ±1) others; R_i = random texts outside H_i."""

    def __init__(
        self,
        texts: list[str],
        n_h: int = 12,
        n_r: int = 4,
    ):
        self.texts = list(dict.fromkeys(texts))
        if not self.texts:
            raise ValueError("Need at least one train text for the candidate pool.")
        self.n_h = int(n_h)
        self.n_r = int(n_r)
        self.n_by = {t: text_n_words(t) for t in self.texts}
        self.by_n: dict[int, list[str]] = defaultdict(list)
        for text in self.texts:
            self.by_n[self.n_by[text]].append(text)

    def has_text(self, text: str) -> bool:
        return text in self.n_by

    def sample(self, anchor: str, rng: np.random.Generator) -> dict:
        if anchor not in self.n_by:
            raise KeyError(f"Anchor text not in train pool: {anchor[:80]!r}")
        n_q = self.n_by[anchor]
        need = max(self.n_h - 1, 0)
        exact = [t for t in self.by_n[n_q] if t != anchor]
        exact = _shuffle(rng, exact)
        selected = exact[:need]
        mode = "exact"
        n_exact_others = len(selected)
        if len(selected) < need:
            used = set(selected) | {anchor}
            pm1 = [
                t
                for t in self.texts
                if t not in used and abs(self.n_by[t] - n_q) == 1
            ]
            pm1 = _shuffle(rng, pm1)
            extra = pm1[: need - len(selected)]
            selected.extend(extra)
            if extra:
                mode = "pm1"
        if not selected:
            mode = "self_only"
        h = [anchor] + selected
        used = set(h)
        rest = [t for t in self.texts if t not in used]
        rest = _shuffle(rng, rest)
        r = rest[: self.n_r]
        return {
            "H": h,
            "R": r,
            "C": h + r,
            "mode": mode,
            "n_h": len(h),
            "n_r": len(r),
            "n_exact_others": int(n_exact_others),
            "n_query": int(n_q),
        }


class ExactLengthBankSampler:
    """H_i = every train text with n_j = n_i. No cap, no ±1 fill. Skip singletons."""

    def __init__(self, texts: list[str], min_bank: int = 2):
        self.texts = list(dict.fromkeys(texts))
        if not self.texts:
            raise ValueError("Need at least one train text for the exact-length bank.")
        self.min_bank = int(min_bank)
        self.n_r = 0
        self.n_by = {t: text_n_words(t) for t in self.texts}
        self.by_n: dict[int, list[str]] = defaultdict(list)
        for text in self.texts:
            self.by_n[self.n_by[text]].append(text)
        self.eligible = [t for t in self.texts if len(self.by_n[self.n_by[t]]) >= self.min_bank]
        sizes = [len(self.by_n[self.n_by[t]]) for t in self.eligible]
        self.n_h = int(max(sizes)) if sizes else 1

    def has_text(self, text: str) -> bool:
        return text in self.n_by and len(self.by_n[self.n_by[text]]) >= self.min_bank

    def sample(self, anchor: str, rng: np.random.Generator | None = None) -> dict:
        if not self.has_text(anchor):
            raise KeyError(f"Anchor text not in exact-length bank: {anchor[:80]!r}")
        n_q = self.n_by[anchor]
        others = [t for t in self.by_n[n_q] if t != anchor]
        h = [anchor] + others
        return {
            "H": h,
            "R": [],
            "C": h,
            "mode": "exact_all",
            "n_h": len(h),
            "n_r": 0,
            "n_exact_others": len(others),
            "n_query": int(n_q),
        }


def length_group_sizes(texts: list[str]) -> dict[int, int]:
    counts: Counter[int] = Counter(text_n_words(t) for t in dict.fromkeys(texts))
    return dict(sorted(counts.items()))


def drop_singleton_length_records(recs: list) -> tuple[list, dict]:
    """Keep recordings whose unique text shares n_words with at least one other train text."""
    texts = sorted({r.text for r in recs})
    n_of = {t: text_n_words(t) for t in texts}
    freq = Counter(n_of.values())
    eligible = {t for t in texts if freq[n_of[t]] >= 2}
    kept = [r for r in recs if r.text in eligible]
    dropped = [t for t in texts if t not in eligible]
    return kept, {
        "n_texts_before": len(texts),
        "n_texts_after": len(eligible),
        "n_singleton_texts": len(dropped),
        "n_recs_before": len(recs),
        "n_recs_after": len(kept),
        "singleton_lengths": sorted({n_of[t] for t in dropped}),
        "length_histogram": {str(k): int(v) for k, v in sorted(freq.items())},
    }


def _row_entropy(prob: torch.Tensor) -> torch.Tensor:
    return -(prob * prob.clamp_min(1e-12).log()).sum(dim=-1)


def local_sem_teacher_row_stats(prob: torch.Tensor, abs_h: int) -> dict[str, float]:
    """Stats for one q_i^{sem,L} row (off-diagonal softmax, identity mass is 0)."""
    abs_h = int(abs_h)
    ent = float(_row_entropy(prob).item()) if prob.numel() else float("nan")
    k = min(2, int(prob.numel()))
    top = torch.topk(prob, k=k).values if k else torch.empty(0)
    log_h = math.log(abs_h) if abs_h > 1 else float("nan")
    log_off = math.log(abs_h - 1) if abs_h > 2 else (0.0 if abs_h == 2 else float("nan"))
    return {
        "entropy": ent,
        "abs_h": float(abs_h),
        "log_abs_h": float(log_h),
        "log_offdiag": float(log_off),
        "h_over_log_h": float(ent / log_h) if log_h and log_h > 0 else float("nan"),
        "h_over_log_offdiag": (
            float(ent / log_off) if log_off and log_off > 0 else float("nan")
        ),
        "top1": float(top[0].item()) if top.numel() >= 1 else float("nan"),
        "top2": float(top[1].item()) if top.numel() >= 2 else 0.0,
    }


def _stack_bert(texts: list[str], bert_bank: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.stack([bert_bank[t].float() for t in texts], dim=0)


def _iter_capped_H(
    texts: list[str],
    n_h: int,
    seed: int,
    n_samples: int,
) -> list[list[str]]:
    sampler = LengthCandidateSampler(texts, n_h=n_h, n_r=0)
    rng = np.random.default_rng(int(seed))
    out: list[list[str]] = []
    for _ in range(max(int(n_samples), 1)):
        for text in texts:
            spec = sampler.sample(text, rng)
            if int(spec["n_h"]) >= 2:
                out.append(list(spec["H"]))
    return out


def _iter_exact_H(texts: list[str]) -> list[list[str]]:
    sampler = ExactLengthBankSampler(texts, min_bank=2)
    return [list(sampler.sample(t)["H"]) for t in sampler.eligible]


def inspect_local_teacher_entropy(
    texts: list[str],
    bert_bank: dict[str, torch.Tensor],
    taus: list[float],
    *,
    mode: str = "capped",
    n_h: int = 12,
    seed: int = 42,
    n_samples: int = 1,
) -> tuple[float, list[dict], dict]:
    """Scan τ_T for q_i^{sem,L} = offdiag softmax over H_i. Not the global N-way teacher.

    Picks τ_T whose mean entropy is closest to 0.5 * mean(log |H_i|).
    """
    if mode == "capped":
        neighborhoods = _iter_capped_H(texts, n_h=n_h, seed=seed, n_samples=n_samples)
    elif mode == "exact_all":
        neighborhoods = _iter_exact_H(texts)
    else:
        raise ValueError(f"Unknown local entropy mode: {mode}")
    if not neighborhoods:
        raise ValueError(f"No local H_i with |H|>=2 for mode={mode}.")
    abs_h = np.asarray([len(h) for h in neighborhoods], dtype=np.float64)
    mean_log_h = float(np.mean(np.log(abs_h)))
    mean_log_off = float(np.mean(np.log(np.maximum(abs_h - 1.0, 1.0))))
    target = 0.5 * mean_log_h
    target_off = 0.5 * mean_log_off
    rows: list[dict] = []
    best_tau = float(taus[0])
    best_dist = float("inf")
    best_tau_off = float(taus[0])
    best_dist_off = float("inf")
    for tau in taus:
        ents: list[float] = []
        ratios: list[float] = []
        ratios_off: list[float] = []
        top1: list[float] = []
        top2: list[float] = []
        for group in neighborhoods:
            mat = F.normalize(_stack_bert(group, bert_bank), dim=-1)
            q = offdiag_softmax(mat @ mat.T, float(tau))
            stats = local_sem_teacher_row_stats(q[0], len(group))
            ents.append(stats["entropy"])
            ratios.append(stats["h_over_log_h"])
            ratios_off.append(stats["h_over_log_offdiag"])
            top1.append(stats["top1"])
            top2.append(stats["top2"])
        mean_ent = float(np.mean(ents))
        row = {
            "tau_t": float(tau),
            "mode": mode,
            "n_rows": int(len(neighborhoods)),
            "mean_abs_h": float(np.mean(abs_h)),
            "mean_entropy": mean_ent,
            "mean_log_abs_h": mean_log_h,
            "mean_h_over_log_h": float(np.nanmean(np.asarray(ratios, dtype=np.float64))),
            "mean_log_offdiag": mean_log_off,
            "mean_h_over_log_offdiag": float(
                np.nanmean(np.asarray(ratios_off, dtype=np.float64))
            ),
            "target_half_log_h": target,
            "target_half_log_offdiag": target_off,
            "mean_top1": float(np.mean(top1)),
            "mean_top2": float(np.mean(top2)),
            "p50_entropy": float(np.median(ents)),
            "p90_entropy": float(np.quantile(ents, 0.9)),
            "p50_top1": float(np.median(top1)),
        }
        rows.append(row)
        dist = abs(mean_ent - target)
        if dist < best_dist:
            best_dist = dist
            best_tau = float(tau)
        dist_off = abs(mean_ent - target_off)
        if dist_off < best_dist_off:
            best_dist_off = dist_off
            best_tau_off = float(tau)
    sizes = length_group_sizes(texts)
    n_single = sum(1 for c in sizes.values() if c < 2)
    summary = {
        "mode": mode,
        "n_h_cap": int(n_h) if mode == "capped" else None,
        "n_texts": len(list(dict.fromkeys(texts))),
        "n_neighborhoods": len(neighborhoods),
        "n_singleton_lengths": int(n_single),
        "mean_abs_h": float(np.mean(abs_h)),
        "min_abs_h": float(np.min(abs_h)),
        "max_abs_h": float(np.max(abs_h)),
        "picked_tau_half_log_h": best_tau,
        "picked_tau_half_log_offdiag": best_tau_off,
        "target_half_log_h": target,
        "target_half_log_offdiag": target_off,
        "length_histogram": {str(k): int(v) for k, v in sizes.items()},
    }
    return best_tau, rows, summary


def local_teacher_row(
    h_bert: torch.Tensor,
    alpha: float,
    tau_t: float,
) -> torch.Tensor:
    """q* over H, anchor at index 0. h_bert is (h, D) L2 BERT rows.

    α=0 is one-hot identity (InfoNCE / CE). α>0 mixes in off-diagonal BERT softmax.
    """
    h = int(h_bert.size(0))
    if h <= 1:
        return torch.ones(1, device=h_bert.device, dtype=h_bert.dtype)
    if float(alpha) <= 0.0:
        q = torch.zeros(h, device=h_bert.device, dtype=h_bert.dtype)
        q[0] = 1.0
        return q
    sim = h_bert @ h_bert.T
    q_sem = offdiag_softmax(sim, tau_t)
    q_star = mix_identity_teacher(q_sem, alpha)
    return q_star[0]


def build_global_teacher(
    train_bert: torch.Tensor,
    alpha_g: float,
    tau_t: float,
) -> torch.Tensor:
    """(N, N) mix-KL teacher over the train BERT bank. Anchor rows sum to 1."""
    sim = train_bert @ train_bert.T
    q_sem = offdiag_softmax(sim, tau_t)
    return mix_identity_teacher(q_sem, alpha_g).detach()


def local_and_global_kl(
    eeg_bert: torch.Tensor,
    texts: list[str],
    bert_bank: dict[str, torch.Tensor],
    train_order: list[str],
    train_bert: torch.Tensor | None,
    q_global: torch.Tensor | None,
    sampler: LengthCandidateSampler | ExactLengthBankSampler,
    rng: np.random.Generator,
    logit_scale: torch.Tensor,
    alpha: float,
    tau_t: float,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """L = L_local + β L_global for a batch of EEG CLIP-BERT queries."""
    device = eeg_bert.device
    dtype = eeg_bert.dtype
    keep = [i for i, text in enumerate(texts) if sampler.has_text(text)]
    n_skip = len(texts) - len(keep)
    zero = eeg_bert.sum() * 0.0
    n_bank = int(train_bert.size(0)) if train_bert is not None and train_bert.ndim == 2 else 0
    empty_stats = {
        "mean_n_h": float("nan"),
        "mean_n_exact_others": float("nan"),
        "pm1_rate": 0.0,
        "self_only_rate": 0.0,
        "n_bank": float(n_bank),
        "n_used": 0.0,
        "n_skipped": float(n_skip),
    }
    if not keep:
        return zero, zero, zero, empty_stats
    if len(keep) < len(texts):
        eeg_bert = eeg_bert[keep]
        texts = [texts[i] for i in keep]
    batch = int(eeg_bert.size(0))
    text_to_idx = {t: i for i, t in enumerate(train_order)}
    max_c = max(int(sampler.n_h) + int(sampler.n_r), 1)
    keys = torch.zeros(batch, max_c, eeg_bert.size(-1), device=device, dtype=dtype)
    q_local = torch.zeros(batch, max_c, device=device, dtype=dtype)
    valid = torch.zeros(batch, max_c, device=device, dtype=torch.bool)
    use_global = float(beta) != 0.0 and q_global is not None and train_bert is not None
    bank_idx = torch.empty(batch, device=device, dtype=torch.long) if use_global else None
    n_h_list: list[int] = []
    n_exact: list[int] = []
    n_pm1 = 0
    n_self = 0
    for i, text in enumerate(texts):
        spec = sampler.sample(text, rng)
        cand = spec["C"]
        k = len(cand)
        if k > max_c:
            raise RuntimeError(f"Candidate set |C|={k} exceeds pad width {max_c}.")
        stacked = torch.stack([bert_bank[t].to(device=device, dtype=dtype) for t in cand], dim=0)
        keys[i, :k] = stacked
        valid[i, :k] = True
        h_len = int(spec["n_h"])
        q_h = local_teacher_row(stacked[:h_len], alpha, tau_t)
        q_local[i, :h_len] = q_h.to(dtype=dtype)
        n_h_list.append(h_len)
        n_exact.append(int(spec["n_exact_others"]))
        if spec["mode"] == "pm1":
            n_pm1 += 1
        elif spec["mode"] == "self_only":
            n_self += 1
        if bank_idx is not None:
            bank_idx[i] = int(text_to_idx[text])

    log_p_local = student_log_probs(eeg_bert, keys, logit_scale, valid=valid)
    loss_local = kl_qp(log_p_local, q_local, valid=valid)

    if use_global:
        log_p_global = student_log_probs(eeg_bert, train_bert, logit_scale)
        q_g_rows = q_global.index_select(0, bank_idx)
        loss_global = kl_qp(log_p_global, q_g_rows)
        loss = loss_local + float(beta) * loss_global
    else:
        loss_global = zero
        loss = loss_local
    stats = {
        "mean_n_h": float(np.mean(n_h_list)) if n_h_list else float("nan"),
        "mean_n_exact_others": float(np.mean(n_exact)) if n_exact else float("nan"),
        "pm1_rate": float(n_pm1 / max(batch, 1)),
        "self_only_rate": float(n_self / max(batch, 1)),
        "n_bank": float(n_bank),
        "n_used": float(batch),
        "n_skipped": float(n_skip),
    }
    return loss, loss_local, loss_global, stats


def unique_text_order(texts: list[str]) -> tuple[list[str], list[int]]:
    order: list[str] = []
    seen: dict[str, int] = {}
    for text in texts:
        if text not in seen:
            seen[text] = len(order)
            order.append(text)
    return order, [seen[t] for t in texts]


def exact_length_unique_text_metrics(
    h_bert: torch.Tensor,
    texts: list[str],
    bert_bank: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Hard CLIP ranking among unique texts with the same n_words as the query."""
    order, labels = unique_text_order(texts)
    n_g = np.asarray([text_n_words(t) for t in order], dtype=np.int64)
    t_bert = torch.stack([bert_bank[t] for t in order], dim=0)
    sim = h_bert.float() @ t_bert.float().T
    n_query = int(sim.size(0))
    ranks: list[float] = []
    k_list: list[int] = []
    for q in range(n_query):
        n_q = int(text_n_words(texts[q]))
        gidx = np.flatnonzero(n_g == n_q)
        k = int(gidx.size)
        true = int(labels[q])
        true_pos = int(np.where(gidx == true)[0][0])
        scores = sim[q, torch.as_tensor(gidx, dtype=torch.long, device=sim.device)]
        order_s = scores.argsort(descending=True)
        rank = int((order_s == true_pos).nonzero(as_tuple=False).item()) + 1
        ranks.append(float(rank))
        k_list.append(k)
    ranks_np = np.asarray(ranks, dtype=np.float64)
    k_np = np.asarray(k_list, dtype=np.float64)
    hits = (ranks_np <= 1.0).astype(np.float64)
    chance = float((1.0 / k_np).mean()) if n_query else float("nan")
    r1 = float(hits.mean()) if n_query else 0.0
    return {
        "top1": r1,
        "mrr": float((1.0 / ranks_np).mean()) if n_query else 0.0,
        "n_queries": float(n_query),
        "n_unique_texts": float(len(order)),
        "mean_k": float(k_np.mean()) if n_query else float("nan"),
        "chance_top1": chance,
        "s_exact": chance_normalized_score(r1, chance),
        "hits": hits.tolist(),
        "ks": k_np.astype(int).tolist(),
    }


def _sentence_means(
    texts: list[str],
    values: list[float] | np.ndarray,
    ks: list[int] | np.ndarray | None = None,
) -> tuple[list[str], np.ndarray]:
    """Mean of ``values`` per unique sentence. Drops k=1 identities when ``ks`` given."""
    groups: dict[str, list[float]] = {}
    k_groups: dict[str, list[int]] = {}
    for i, text in enumerate(texts):
        groups.setdefault(text, []).append(float(values[i]))
        if ks is not None:
            k_groups.setdefault(text, []).append(int(ks[i]))
    order = sorted(groups)
    if ks is not None:
        order = [t for t in order if float(np.mean(k_groups[t])) > 1.0 + 1e-12]
    means = np.asarray([float(np.mean(groups[t])) for t in order], dtype=np.float64)
    return order, means


def sentence_bootstrap_vs_epoch0(
    row: dict,
    epoch0: dict,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float | int | list[float]]:
    """Sentence-identity bootstrap of ΔR@1_exact and Δ(clean−swap) vs epoch 0.

    Resamples unique val sentence identities (k>1 only). Each sentence is the
    mean of its recordings. Swap uses the per-query mean over the fixed maps.
    """
    texts = list(epoch0["query_texts"])
    if list(row.get("query_texts") or []) != texts:
        raise ValueError("query_texts mismatch between epoch and epoch 0.")
    ks = epoch0.get("exact_ks")
    _order, r1_0 = _sentence_means(texts, epoch0["exact_hits"], ks)
    _, r1_e = _sentence_means(texts, row["exact_hits"], ks)
    _, sw_0 = _sentence_means(texts, epoch0["swap_hits_mean"], ks)
    _, sw_e = _sentence_means(texts, row["swap_hits_mean"], ks)
    d_r1 = r1_e - r1_0
    d_gap = (r1_e - sw_e) - (r1_0 - sw_0)
    n = int(d_r1.size)
    if n == 0:
        nan = float("nan")
        return {
            "n_sentences": 0,
            "n_boot": int(n_boot),
            "delta_exact_r1": nan,
            "delta_swap": nan,
            "p_delta_exact_gt0": nan,
            "p_delta_swap_gt0": nan,
            "delta_exact_ci": [nan, nan, nan],
            "delta_swap_ci": [nan, nan, nan],
        }
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_r1 = d_r1[idx].mean(axis=1)
    boot_gap = d_gap[idx].mean(axis=1)
    return {
        "n_sentences": n,
        "n_boot": int(n_boot),
        "delta_exact_r1": float(d_r1.mean()),
        "delta_swap": float(d_gap.mean()),
        "p_delta_exact_gt0": float((boot_r1 > 0.0).mean()),
        "p_delta_swap_gt0": float((boot_gap > 0.0).mean()),
        "delta_exact_ci": [
            float(np.quantile(boot_r1, 0.05)),
            float(np.quantile(boot_r1, 0.50)),
            float(np.quantile(boot_r1, 0.95)),
        ],
        "delta_swap_ci": [
            float(np.quantile(boot_gap, 0.05)),
            float(np.quantile(boot_gap, 0.50)),
            float(np.quantile(boot_gap, 0.95)),
        ],
    }


def select_mixkl_checkpoint(
    history: list[dict],
    *,
    full_r1_floor_frac: float = 0.5,
    bootstrap: bool = False,
    bootstrap_pmin: float = 0.95,
) -> tuple[dict, bool]:
    """Pick a val epoch. Fallback is always epoch 0.

    Default: highest exact-length R@1 among epochs with Δ_swap-norm>0 and
    intact full R@1.

    With ``bootstrap=True``: also require a sentence-identity bootstrap vs
    epoch 0 with P(ΔR@1_exact>0) and P(Δ(clean−swap)>0) both ≥ ``bootstrap_pmin``.
    Epoch 0 itself is never bootstrap-eligible.
    """
    if not history:
        raise ValueError("Empty history.")
    epoch0 = next(r for r in history if int(r["epoch"]) == 0)
    floor = max(
        float(epoch0.get("full_chance", 0.0)),
        float(full_r1_floor_frac) * float(epoch0["full_r1"]),
    )
    eligible = []
    for r in history:
        if float(r["delta_swap_norm"]) <= 0.0 or float(r["full_r1"]) < floor:
            continue
        if bootstrap:
            if int(r["epoch"]) == 0:
                continue
            boot = r.get("bootstrap_vs_epoch0") or {}
            p_r1 = float(boot.get("p_delta_exact_gt0", float("nan")))
            p_sw = float(boot.get("p_delta_swap_gt0", float("nan")))
            if not (p_r1 >= float(bootstrap_pmin) and p_sw >= float(bootstrap_pmin)):
                continue
        eligible.append(r)
    if not eligible:
        return epoch0, False
    eligible.sort(
        key=lambda r: (
            -float(r["exact_r1"]),
            -float(r["delta_swap_norm"]),
            -float(r["full_r1"]),
        )
    )
    return eligible[0], True

