"""EEG-input corruptions applied before EEGNet (word-locked T x 105 x 350).

Does not shuffle word order. Padding t >= length is left as zeros.
"""

from __future__ import annotations

from collections import defaultdict
from math import lgamma
from typing import Sequence

import numpy as np
import torch


def text_n_words(text: str) -> int:
    return len(str(text).split())


def _seeds_for_batch(base_seed: int, sentence_indices: Sequence[int]) -> list[int]:
    return [int(base_seed) + int(s) * 1_000_003 for s in sentence_indices]


def matched_random_eeg(
    eeg: torch.Tensor,
    lengths: torch.Tensor,
    seeds: Sequence[int],
) -> torch.Tensor:
    """Replace each valid word epoch with N(μ_c, σ_c) using that epoch's channel stats."""
    out = eeg.detach().cpu().numpy().copy()
    length_np = lengths.detach().cpu().numpy()
    for i, seed in enumerate(seeds):
        n = int(length_np[i])
        rng = np.random.default_rng(int(seed))
        for t in range(n):
            epoch = out[i, t]
            mu = epoch.mean(axis=-1, keepdims=True)
            std = np.maximum(epoch.std(axis=-1, keepdims=True), 1e-6)
            noise = rng.standard_normal(epoch.shape).astype(epoch.dtype, copy=False)
            out[i, t] = mu + std * noise
    return torch.from_numpy(out).to(device=eeg.device, dtype=eeg.dtype)


def within_word_time_shuffle(
    eeg: torch.Tensor,
    lengths: torch.Tensor,
    seeds: Sequence[int],
) -> torch.Tensor:
    """Independently permute the 350 time samples of every valid word."""
    out = eeg.detach().cpu().numpy().copy()
    length_np = lengths.detach().cpu().numpy()
    n_time = out.shape[-1]
    for i, seed in enumerate(seeds):
        n = int(length_np[i])
        rng = np.random.default_rng(int(seed))
        for t in range(n):
            perm = rng.permutation(n_time)
            out[i, t] = out[i, t][:, perm]
    return torch.from_numpy(out).to(device=eeg.device, dtype=eeg.dtype)


def electrode_permute(
    eeg: torch.Tensor,
    lengths: torch.Tensor,
    seeds: Sequence[int],
) -> torch.Tensor:
    """One electrode permutation per recording, shared across that recording's words."""
    out = eeg.detach().cpu().numpy().copy()
    length_np = lengths.detach().cpu().numpy()
    n_ch = out.shape[2]
    for i, seed in enumerate(seeds):
        n = int(length_np[i])
        if n <= 0:
            continue
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(n_ch)
        out[i, :n] = out[i, :n][:, perm, :]
    return torch.from_numpy(out).to(device=eeg.device, dtype=eeg.dtype)


def crop_or_pad_words(eeg: np.ndarray, n_query: int) -> np.ndarray:
    """Crop or pad a (T, C, N) epoch stack to n_query words."""
    t = int(eeg.shape[0])
    if t == n_query:
        return eeg
    if t > n_query:
        return eeg[:n_query]
    pad = np.zeros((n_query - t, eeg.shape[1], eeg.shape[2]), dtype=eeg.dtype)
    return np.concatenate([eeg, pad], axis=0)


def build_swap_donors(
    subjects: Sequence[str],
    datasets: Sequence[str],
    texts: Sequence[str],
    lengths: Sequence[int],
    seed: int,
) -> tuple[list[int], dict[str, float]]:
    """Prefer same subject+dataset, different text, closest n_words. Injective when possible."""
    n = len(subjects)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    used: set[int] = set()
    donors = [-1] * n
    rand_key = rng.random(n)

    def score(i: int, j: int) -> tuple:
        same_subj = subjects[j].upper() == subjects[i].upper()
        same_ds = datasets[j] == datasets[i]
        diff_text = texts[j] != texts[i]
        dn = abs(int(lengths[j]) - int(lengths[i]))
        unused = j not in used
        return (
            0 if unused else 1,
            0 if (same_subj and same_ds and diff_text) else 1,
            0 if (same_subj and same_ds) else 1,
            0 if same_ds else 1,
            dn,
            float(rand_key[j]),
        )

    for i in order:
        i = int(i)
        cands = [j for j in range(n) if j != i]
        if not cands:
            donors[i] = i
            continue
        j = min(cands, key=lambda jj: score(i, jj))
        if j not in used:
            used.add(j)
        donors[i] = j

    exact = 0
    abs_dn: list[int] = []
    same_subj = 0
    same_ds = 0
    diff_text = 0
    for i, j in enumerate(donors):
        abs_dn.append(abs(int(lengths[j]) - int(lengths[i])))
        if abs_dn[-1] == 0:
            exact += 1
        if subjects[j].upper() == subjects[i].upper():
            same_subj += 1
        if datasets[j] == datasets[i]:
            same_ds += 1
        if texts[j] != texts[i]:
            diff_text += 1

    return donors, {
        "n": float(n),
        "exact_length_rate": float(exact / max(n, 1)),
        "mean_abs_dn": float(sum(abs_dn) / max(len(abs_dn), 1)),
        "same_subject_rate": float(same_subj / max(n, 1)),
        "same_dataset_rate": float(same_ds / max(n, 1)),
        "different_text_rate": float(diff_text / max(n, 1)),
        "n_unique_donors": float(len(set(donors))),
    }


def apply_eeg_swap(
    eeg: torch.Tensor,
    lengths: torch.Tensor,
    global_indices: Sequence[int],
    donors: Sequence[int],
    donor_eeg: Sequence[np.ndarray],
) -> torch.Tensor:
    out = eeg.detach().cpu().numpy().copy()
    length_np = lengths.detach().cpu().numpy()
    for row, gi in enumerate(global_indices):
        n = int(length_np[row])
        if n <= 0:
            continue
        src = np.asarray(donor_eeg[int(donors[int(gi)])], dtype=out.dtype)
        out[row, :n] = crop_or_pad_words(src, n)
    return torch.from_numpy(out).to(device=eeg.device, dtype=eeg.dtype)


def _harmonic(k: int) -> float:
    return float(sum(1.0 / r for r in range(1, int(k) + 1)))


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return lgamma(n + 1.0) - lgamma(k + 1.0) - lgamma(n - k + 1.0)


def _hypergeom_pmf(x: int, population: int, n_success: int, n_draws: int) -> float:
    """P(X=x) drawing n_draws from population with n_success same-length items."""
    if n_draws <= 0:
        return 1.0 if x == 0 else 0.0
    n_draws = min(n_draws, population)
    lo = max(0, n_draws - (population - n_success))
    hi = min(n_draws, n_success)
    if x < lo or x > hi:
        return 0.0
    return float(
        np.exp(
            _log_comb(n_success, x)
            + _log_comb(population - n_success, n_draws - x)
            - _log_comb(population, n_draws)
        )
    )


def _expected_given_k(k: int) -> tuple[float, float, float]:
    """Uniform rank among k tied best-length items: E[R@1], E[R@5], E[MRR]."""
    k = int(k)
    if k <= 0:
        return 0.0, 0.0, 0.0
    return 1.0 / k, min(1.0, 5.0 / k), _harmonic(k) / k


def _expected_in_random_pool(
    k_full: int, n_gallery: int, pool_size: int
) -> tuple[float, float, float]:
    """True item always in the pool; other same-length items are hypergeometric."""
    if pool_size >= n_gallery:
        return _expected_given_k(k_full)
    n_draws = pool_size - 1
    population = n_gallery - 1
    n_success = max(0, int(k_full) - 1)
    lo = max(0, n_draws - (population - n_success))
    hi = min(n_draws, n_success)
    r1 = r5 = mrr = 0.0
    for x in range(lo, hi + 1):
        p = _hypergeom_pmf(x, population, n_success, n_draws)
        t1, t5, tm = _expected_given_k(1 + x)
        r1 += p * t1
        r5 += p * t5
        mrr += p * tm
    return r1, r5, mrr


def expected_length_metrics(
    n_query: Sequence[int],
    n_gallery: Sequence[int],
    labels: Sequence[int],
    pool_sizes: tuple[int, ...],
) -> dict[str, dict[str, float]]:
    """E[R@1] = mean_q 1/k_q among gallery items tied at the best length.

    No jitter. If k_q candidates share the query's best length,
    P(correct top-1 | q) = 1/k_q. Restricted pools keep the true item and
    draw the rest; then take E[1/k_pool].
    """
    n_q = np.asarray(n_query, dtype=np.int64)
    n_g = np.asarray(n_gallery, dtype=np.int64)
    y = np.asarray(labels, dtype=np.int64)
    n_query_n = int(n_q.size)
    n_gallery_n = int(n_g.size)
    empty_row = {
        "top1": 0.0,
        "top5": 0.0,
        "mrr": 0.0,
        "n_queries": 0,
        "n_gallery": n_gallery_n,
        "chance_top1": float("nan"),
        "tie_break": "expected_uniform_among_best_length",
    }
    if n_query_n == 0:
        results = {"full": dict(empty_row)}
        for pool_size in pool_sizes:
            results[str(pool_size)] = dict(empty_row)
        return results

    k_q = np.empty(n_query_n, dtype=np.int64)
    in_best = np.zeros(n_query_n, dtype=np.bool_)
    for q in range(n_query_n):
        diffs = np.abs(n_g - int(n_q[q]))
        best = int(diffs.min())
        tied = diffs == best
        k_q[q] = int(tied.sum())
        true = int(y[q])
        in_best[q] = bool(0 <= true < n_gallery_n and tied[true])

    def _mean_over_queries(kind: str, pool_size: int | None) -> tuple[float, float, float]:
        r1 = r5 = mrr = 0.0
        for q in range(n_query_n):
            if not in_best[q]:
                continue
            if kind == "full":
                t1, t5, tm = _expected_given_k(int(k_q[q]))
            else:
                t1, t5, tm = _expected_in_random_pool(
                    int(k_q[q]), n_gallery_n, int(pool_size)
                )
            r1 += t1
            r5 += t5
            mrr += tm
        inv = 1.0 / n_query_n
        return r1 * inv, r5 * inv, mrr * inv

    top1, top5, mrr = _mean_over_queries("full", None)
    chance = 1.0 / n_gallery_n if n_gallery_n else float("nan")
    full = {
        "top1": float(top1),
        "top5": float(top5),
        "mrr": float(mrr),
        "n_queries": n_query_n,
        "n_gallery": n_gallery_n,
        "chance_top1": float(chance),
        "mean_k": float(k_q.mean()),
        "median_k": float(np.median(k_q)),
        "tie_break": "expected_uniform_among_best_length",
    }
    results: dict[str, dict[str, float]] = {"full": full}
    for pool_size in pool_sizes:
        if pool_size >= n_gallery_n:
            results[str(pool_size)] = dict(full)
            continue
        t1, t5, tm = _mean_over_queries("pool", int(pool_size))
        results[str(pool_size)] = {
            "top1": float(t1),
            "top5": float(t5),
            "mrr": float(tm),
            "n_queries": n_query_n,
            "n_gallery": n_gallery_n,
            "chance_top1": float(chance),
            "tie_break": "expected_uniform_among_best_length",
        }
    return results


def expected_decoded_length_metrics(
    n_hat: Sequence[float],
    n_gallery: Sequence[float],
    labels: Sequence[int],
) -> dict[str, float]:
    """Retrieval by score(i,j)=-|n̂_i - n_j|. Uniform among tied closest n_j.

    n̂ may be continuous (Ridge). Gallery n_j are true word counts.
    If the true text is not in the closest-length set, that query contributes 0.
    """
    n_q = np.asarray(n_hat, dtype=np.float64).reshape(-1)
    n_g = np.asarray(n_gallery, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n_query_n = int(n_q.size)
    n_gallery_n = int(n_g.size)
    if n_query_n == 0:
        return {
            "top1": 0.0,
            "top5": 0.0,
            "mrr": 0.0,
            "n_queries": 0,
            "n_gallery": n_gallery_n,
            "chance_top1": 1.0 / n_gallery_n if n_gallery_n else float("nan"),
            "mean_k": float("nan"),
            "median_k": float("nan"),
            "frac_true_in_best_bin": float("nan"),
            "tie_break": "expected_uniform_among_closest_n",
            "score": "-|n_hat - n_gallery|",
        }

    k_q = np.empty(n_query_n, dtype=np.int64)
    in_best = np.zeros(n_query_n, dtype=np.bool_)
    r1 = r5 = mrr = 0.0
    for q in range(n_query_n):
        diffs = np.abs(n_g - n_q[q])
        best = float(diffs.min())
        tied = np.isclose(diffs, best, rtol=0.0, atol=1e-9)
        k = int(tied.sum())
        k_q[q] = k
        true = int(y[q])
        hit = bool(0 <= true < n_gallery_n and tied[true])
        in_best[q] = hit
        if hit:
            t1, t5, tm = _expected_given_k(k)
            r1 += t1
            r5 += t5
            mrr += tm
    inv = 1.0 / n_query_n
    chance = 1.0 / n_gallery_n if n_gallery_n else float("nan")
    return {
        "top1": float(r1 * inv),
        "top5": float(r5 * inv),
        "mrr": float(mrr * inv),
        "n_queries": float(n_query_n),
        "n_gallery": float(n_gallery_n),
        "chance_top1": float(chance),
        "mean_k": float(k_q.mean()),
        "median_k": float(np.median(k_q)),
        "frac_true_in_best_bin": float(in_best.mean()),
        "tie_break": "expected_uniform_among_closest_n",
        "score": "-|n_hat - n_gallery|",
    }


def unique_text_length_gallery(texts: Sequence[str]) -> tuple[list[str], list[int], list[int]]:
    """First-occurrence unique-text order, matching CLIP unique-text retrieval."""
    order: list[str] = []
    seen: dict[str, int] = {}
    for text in texts:
        if text not in seen:
            seen[text] = len(order)
            order.append(text)
    labels = [seen[t] for t in texts]
    n_gallery = [text_n_words(t) for t in order]
    return order, labels, n_gallery


def length_collision_stats(texts: Sequence[str]) -> dict:
    unique = list(dict.fromkeys(texts))
    counts: dict[int, int] = defaultdict(int)
    n_by_text = {t: text_n_words(t) for t in unique}
    for n in n_by_text.values():
        counts[int(n)] += 1
    collisions = []
    for text in texts:
        n = n_by_text[text]
        collisions.append(counts[int(n)])
    hist = {str(k): int(v) for k, v in sorted(counts.items())}
    return {
        "n_unique_texts": len(unique),
        "n_words_histogram": hist,
        "mean_texts_sharing_query_length": float(sum(collisions) / max(len(collisions), 1)),
        "median_texts_sharing_query_length": float(np.median(collisions) if collisions else 0.0),
    }


def summarize_vectors(values: np.ndarray) -> dict[str, float]:
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return {"n": 0.0, "mean": float("nan"), "sd": float("nan"), "median": float("nan")}
    return {
        "n": float(x.size),
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=0)),
        "median": float(np.median(x)),
    }


def _shuffle_list(rng: np.random.Generator, items: list) -> list:
    if not items:
        return []
    order = rng.permutation(len(items))
    return [items[int(i)] for i in order]


def build_exact_length_galleries(unique_texts: Sequence[str]) -> dict[str, dict]:
    """G_q = all unique texts with the same n_words as the query (includes self)."""
    unique = sorted(set(unique_texts))
    n_by = {t: text_n_words(t) for t in unique}
    by_n: dict[int, list[str]] = defaultdict(list)
    for text in unique:
        by_n[n_by[text]].append(text)
    galleries: dict[str, dict] = {}
    for text in unique:
        group = by_n[n_by[text]]
        others = [u for u in group if u != text]
        galleries[text] = {
            "gallery": [text] + others,
            "k": 1 + len(others),
            "n_query": int(n_by[text]),
            "n_gallery": [int(n_by[text])] * (1 + len(others)),
            "max_abs_dn": 0,
            "match_mode": "exact_all",
        }
    return galleries


def build_fixed_k_galleries(
    unique_texts: Sequence[str],
    n_distractors: int = 4,
    seed: int = 42,
) -> dict[str, dict]:
    """Fixed-size gallery: true sentence + n_distractors length-matched others.

    Prefer exact n_words, then |Δn|=1, then 2, … until the gallery is full.
    Same gallery for every EEG recording of that sentence_text.
    """
    unique = sorted(set(unique_texts))
    n_by = {t: text_n_words(t) for t in unique}
    rng = np.random.default_rng(int(seed))
    n_vals = [n_by[t] for t in unique]
    max_radius = int(max(n_vals) - min(n_vals)) if n_vals else 0
    galleries: dict[str, dict] = {}
    for text in unique:
        n_q = int(n_by[text])
        selected: list[str] = []
        max_dn = 0
        for radius in range(0, max_radius + 1):
            pool = [
                u
                for u in unique
                if u != text and u not in selected and abs(int(n_by[u]) - n_q) == radius
            ]
            pool = _shuffle_list(rng, pool)
            need = n_distractors - len(selected)
            take = pool[:need]
            selected.extend(take)
            if take:
                max_dn = max(max_dn, radius)
            if len(selected) >= n_distractors:
                break
        if len(selected) < n_distractors:
            continue
        gallery = [text] + selected
        n_gallery = [int(n_by[t]) for t in gallery]
        n_exact = sum(1 for n in n_gallery[1:] if n == n_q)
        if max_dn == 0:
            mode = "exact"
        elif max_dn == 1:
            mode = "pm1"
        else:
            mode = f"radius_{max_dn}"
        galleries[text] = {
            "gallery": gallery,
            "k": 1 + n_distractors,
            "n_query": n_q,
            "n_gallery": n_gallery,
            "max_abs_dn": int(max_dn),
            "n_exact_distractors": int(n_exact),
            "match_mode": mode,
        }
    return galleries


def length_oracle_expected(n_query: int, n_gallery: Sequence[int]) -> tuple[float, float, float]:
    """Uniform among gallery items tied at the best |Δn|. True item is index 0."""
    diffs = np.abs(np.asarray(n_gallery, dtype=np.int64) - int(n_query))
    if diffs.size == 0:
        return 0.0, 0.0, 0.0
    best = int(diffs.min())
    tied = diffs == best
    k = int(tied.sum())
    if not bool(tied[0]):
        return 0.0, 0.0, 0.0
    return _expected_given_k(k)


def gallery_construction_stats(galleries: dict[str, dict]) -> dict:
    modes: dict[str, int] = defaultdict(int)
    max_dn: list[int] = []
    k_vals: list[int] = []
    n_exact = 0
    for spec in galleries.values():
        modes[str(spec.get("match_mode", ""))] += 1
        max_dn.append(int(spec.get("max_abs_dn", 0)))
        k_vals.append(int(spec.get("k", len(spec.get("gallery", [])))))
        if int(spec.get("max_abs_dn", 0)) == 0:
            n_exact += 1
    return {
        "n_unique_texts_with_gallery": len(galleries),
        "mean_k": float(np.mean(k_vals)) if k_vals else float("nan"),
        "median_k": float(np.median(k_vals)) if k_vals else float("nan"),
        "mean_max_abs_dn": float(np.mean(max_dn)) if max_dn else float("nan"),
        "n_exact_length_galleries": int(n_exact),
        "match_mode_counts": dict(modes),
    }


def chance_normalized_score(r1: float, chance: float) -> float:
    """S = (R@1 - chance) / (1 - chance). Undefined if chance >= 1."""
    denom = 1.0 - float(chance)
    if not np.isfinite(r1) or not np.isfinite(chance) or denom <= 1e-12:
        return float("nan")
    return (float(r1) - float(chance)) / denom


def _s_norm_arr(r1: np.ndarray, chance: np.ndarray) -> np.ndarray:
    denom = np.maximum(1.0 - chance, 1e-12)
    out = (r1 - chance) / denom
    out = np.where((chance >= 1.0 - 1e-12) | ~np.isfinite(chance), np.nan, out)
    return out


def clustered_binary_inference(
    hits: np.ndarray,
    chance: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int = 2000,
    n_perm: int = 2000,
    seed: int = 42,
) -> dict[str, float | int | str | list[float]]:
    """Word-weighted R@1 with sentence-recording clusters.

    Bootstrap resamples sentence recordings, then recomputes the same
    word-weighted R@1 and S. Permutation is a sign-flip of each cluster's
    sum(hit − 1/k) under the null of no EEG–text association.
    """
    hits = np.asarray(hits, dtype=np.float64).reshape(-1)
    chance = np.asarray(chance, dtype=np.float64).reshape(-1)
    cluster_ids = np.asarray(cluster_ids).reshape(-1)
    n = int(hits.size)
    r1 = float(hits.mean()) if n else 0.0
    ch = float(chance.mean()) if n else float("nan")
    s_norm = chance_normalized_score(r1, ch)
    nan = float("nan")
    base: dict[str, float | int | str | list[float]] = {
        "cluster": "sentence_recording",
        "n_queries": float(n),
        "n_sentences": 0,
        "n_boot": int(n_boot),
        "n_perm": int(n_perm),
        "r1": r1,
        "chance": ch,
        "s_norm": s_norm,
        "r1_ci": [nan, nan, nan],
        "s_norm_ci": [nan, nan, nan],
        "perm_p_two_sided": nan,
        "perm_p_r1_gt_chance": nan,
    }
    if n == 0:
        return base
    _uniq, inverse = np.unique(cluster_ids, return_inverse=True)
    n_sent = int(_uniq.size)
    n_c = np.zeros(n_sent, dtype=np.float64)
    hit_c = np.zeros(n_sent, dtype=np.float64)
    ch_c = np.zeros(n_sent, dtype=np.float64)
    np.add.at(n_c, inverse, 1.0)
    np.add.at(hit_c, inverse, hits)
    np.add.at(ch_c, inverse, chance)
    base["n_sentences"] = float(n_sent)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_sent, size=(int(n_boot), n_sent))
    boot_n = n_c[idx].sum(axis=1)
    boot_r1 = hit_c[idx].sum(axis=1) / np.maximum(boot_n, 1e-12)
    boot_ch = ch_c[idx].sum(axis=1) / np.maximum(boot_n, 1e-12)
    boot_s = _s_norm_arr(boot_r1, boot_ch)
    resid_c = hit_c - ch_c
    t_obs = float(resid_c.sum())
    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_perm), n_sent))
    t_perm = (signs * resid_c).sum(axis=1)
    n_extreme = int(np.sum(np.abs(t_perm) >= abs(t_obs)))
    n_pos = int(np.sum(t_perm >= t_obs))
    base.update(
        {
            "r1_ci": [
                float(np.quantile(boot_r1, 0.025)),
                float(np.quantile(boot_r1, 0.50)),
                float(np.quantile(boot_r1, 0.975)),
            ],
            "s_norm_ci": [
                float(np.nanquantile(boot_s, 0.025)),
                float(np.nanquantile(boot_s, 0.50)),
                float(np.nanquantile(boot_s, 0.975)),
            ],
            "perm_p_two_sided": float((1.0 + n_extreme) / (int(n_perm) + 1.0)),
            "perm_p_r1_gt_chance": float((1.0 + n_pos) / (int(n_perm) + 1.0)),
        }
    )
    return base


def clustered_paired_delta_inference(
    hits_a: np.ndarray,
    hits_b: np.ndarray,
    chance: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int = 2000,
    n_perm: int = 2000,
    seed: int = 42,
) -> dict[str, float | int | str | list[float]]:
    """Sentence-clustered bootstrap/permutation of ΔR@1 = R_a − R_b and ΔS."""
    hits_a = np.asarray(hits_a, dtype=np.float64).reshape(-1)
    hits_b = np.asarray(hits_b, dtype=np.float64).reshape(-1)
    chance = np.asarray(chance, dtype=np.float64).reshape(-1)
    cluster_ids = np.asarray(cluster_ids).reshape(-1)
    if hits_a.shape != hits_b.shape or hits_a.shape != chance.shape:
        raise ValueError("Paired inference requires aligned hit/chance arrays.")
    n = int(hits_a.size)
    r_a = float(hits_a.mean()) if n else 0.0
    r_b = float(hits_b.mean()) if n else 0.0
    ch = float(chance.mean()) if n else float("nan")
    s_a = chance_normalized_score(r_a, ch)
    s_b = chance_normalized_score(r_b, ch)
    nan = float("nan")
    base: dict[str, float | int | str | list[float]] = {
        "cluster": "sentence_recording",
        "n_queries": float(n),
        "n_sentences": 0,
        "n_boot": int(n_boot),
        "n_perm": int(n_perm),
        "r1_a": r_a,
        "r1_b": r_b,
        "chance": ch,
        "delta_r1": r_a - r_b,
        "s_a": s_a,
        "s_b": s_b,
        "delta_s": s_a - s_b,
        "delta_r1_ci": [nan, nan, nan],
        "delta_s_ci": [nan, nan, nan],
        "perm_p_two_sided": nan,
        "perm_p_delta_gt0": nan,
    }
    if n == 0:
        return base
    _uniq, inverse = np.unique(cluster_ids, return_inverse=True)
    n_sent = int(_uniq.size)
    n_c = np.zeros(n_sent, dtype=np.float64)
    a_c = np.zeros(n_sent, dtype=np.float64)
    b_c = np.zeros(n_sent, dtype=np.float64)
    ch_c = np.zeros(n_sent, dtype=np.float64)
    np.add.at(n_c, inverse, 1.0)
    np.add.at(a_c, inverse, hits_a)
    np.add.at(b_c, inverse, hits_b)
    np.add.at(ch_c, inverse, chance)
    base["n_sentences"] = float(n_sent)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_sent, size=(int(n_boot), n_sent))
    boot_n = n_c[idx].sum(axis=1)
    boot_a = a_c[idx].sum(axis=1) / np.maximum(boot_n, 1e-12)
    boot_b = b_c[idx].sum(axis=1) / np.maximum(boot_n, 1e-12)
    boot_ch = ch_c[idx].sum(axis=1) / np.maximum(boot_n, 1e-12)
    boot_d = boot_a - boot_b
    boot_ds = _s_norm_arr(boot_a, boot_ch) - _s_norm_arr(boot_b, boot_ch)
    resid_c = a_c - b_c
    t_obs = float(resid_c.sum())
    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_perm), n_sent))
    t_perm = (signs * resid_c).sum(axis=1)
    n_extreme = int(np.sum(np.abs(t_perm) >= abs(t_obs)))
    n_pos = int(np.sum(t_perm >= t_obs))
    base.update(
        {
            "delta_r1_ci": [
                float(np.quantile(boot_d, 0.025)),
                float(np.quantile(boot_d, 0.50)),
                float(np.quantile(boot_d, 0.975)),
            ],
            "delta_s_ci": [
                float(np.nanquantile(boot_ds, 0.025)),
                float(np.nanquantile(boot_ds, 0.50)),
                float(np.nanquantile(boot_ds, 0.975)),
            ],
            "perm_p_two_sided": float((1.0 + n_extreme) / (int(n_perm) + 1.0)),
            "perm_p_delta_gt0": float((1.0 + n_pos) / (int(n_perm) + 1.0)),
        }
    )
    return base


def rank_metrics(
    ranks: np.ndarray,
    *,
    k_gallery: np.ndarray | None = None,
    fixed_k: int | None = None,
    chance_top1: float | None = None,
) -> dict[str, float]:
    ranks = np.asarray(ranks, dtype=np.float64).reshape(-1)
    n = int(ranks.size)
    empty = {
        "top1": 0.0,
        "top5": 0.0,
        "mrr": 0.0,
        "n_queries": 0,
        "n_gallery": int(fixed_k) if fixed_k is not None else 0,
        "chance_top1": float("nan") if chance_top1 is None else float(chance_top1),
        "s_norm": float("nan"),
    }
    if n == 0:
        empty["s_norm"] = chance_normalized_score(empty["top1"], empty["chance_top1"])
        return empty
    out: dict[str, float] = {
        "top1": float((ranks <= 1.0).mean()),
        "top5": float((ranks <= 5.0).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "n_queries": float(n),
    }
    if k_gallery is not None:
        k = np.asarray(k_gallery, dtype=np.float64).reshape(-1)
        out["n_gallery"] = float("nan")
        out["mean_k"] = float(k.mean())
        out["median_k"] = float(np.median(k))
        out["chance_top1"] = float((1.0 / k).mean())
        out["chance_top5"] = float(np.minimum(1.0, 5.0 / k).mean())
    else:
        out["n_gallery"] = float(fixed_k) if fixed_k is not None else float("nan")
        if chance_top1 is not None:
            out["chance_top1"] = float(chance_top1)
        elif fixed_k:
            out["chance_top1"] = 1.0 / float(fixed_k)
        else:
            out["chance_top1"] = float("nan")
    out["s_norm"] = chance_normalized_score(out["top1"], out["chance_top1"])
    return out


def stratified_indices(
    datasets: Sequence[str],
    n_take: int,
    seed: int,
    group_a: str,
    group_b: str,
) -> list[int]:
    rng = np.random.default_rng(seed)
    a = [i for i, d in enumerate(datasets) if d == group_a]
    b = [i for i, d in enumerate(datasets) if d == group_b]
    rng.shuffle(a)
    rng.shuffle(b)
    if n_take <= 0:
        return []
    n_a = min(len(a), n_take // 2)
    n_b = min(len(b), n_take - n_a)
    if n_a + n_b < n_take:
        extra_a = min(len(a) - n_a, n_take - n_a - n_b)
        n_a += extra_a
        extra_b = min(len(b) - n_b, n_take - n_a - n_b)
        n_b += extra_b
    chosen = list(a[:n_a]) + list(b[:n_b])
    rng.shuffle(chosen)
    return chosen
