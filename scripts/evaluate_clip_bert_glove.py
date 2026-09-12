#!/usr/bin/env python3
"""Stage-6-style retrieval controls for clip_bert_glove_combined.

Isolation: writes reports/clip_bert_glove_combined/eval_controls.json only.
Does not touch checkpoints, probe dirs, or caches.

Test split of the global unique-text split. w* is locked from the CLIP run
(default 1 = BERT-L12). Mean-pool is by sentence_text within each scope;
pooled averages 1.0 and 2.0 recordings of the same string.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dual_head_clip import (
    DualHeadClipModel,
    TaggedEegDataset,
    build_text_banks,
    collate_tagged_batch,
    fused_retrieval_metrics,
)
from global_text_split import (
    DATASET_ZUCO1,
    DATASET_ZUCO2,
    build_global_split,
    filter_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CLIP BERT+GloVe retrieval controls on the combined test split.",
    )
    parser.add_argument(
        "--cache-zuco1",
        type=Path,
        default=Path("../datasets/cache_word_locked_zuco1"),
    )
    parser.add_argument(
        "--cache-zuco2",
        type=Path,
        default=Path("../datasets/cache_word_locked"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("../checkpoints/clip_bert_glove_combined/best.pt"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("../reports/clip_bert_glove_combined/eval_controls.json"),
    )
    parser.add_argument("--w-star", type=float, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.10)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gaussian-noise", type=float, default=0.1)
    parser.add_argument("--n-permutations", type=int, default=5000)
    parser.add_argument("--perm-seed", type=int, default=42)
    parser.add_argument(
        "--pool-sizes",
        type=str,
        default="10,50,100",
        help="Comma-separated pool sizes besides full.",
    )
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def parse_pool_sizes(raw: str) -> tuple[int, ...]:
    sizes: list[int] = []
    for part in raw.split(","):
        part = part.strip().lower()
        if not part or part == "full":
            continue
        sizes.append(int(part))
    return tuple(sizes)


def shuffle_word_order(
    eeg: torch.Tensor,
    lengths: torch.Tensor,
    sentence_indices: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    out = eeg.clone()
    for i in range(eeg.size(0)):
        n = int(lengths[i].item())
        if n <= 1:
            continue
        rng = np.random.default_rng(int(seed) + int(sentence_indices[i].item()))
        order = rng.permutation(n)
        out[i, :n] = eeg[i, order]
    return out


@torch.no_grad()
def encode_recordings(
    model: DualHeadClipModel,
    dataset: TaggedEegDataset,
    device: torch.device,
    batch_size: int,
    *,
    temporal_shuffle: bool = False,
    gaussian_noise: float = 0.0,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str], list[int]]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_tagged_batch,
        num_workers=0,
    )
    bert_parts: list[torch.Tensor] = []
    glove_parts: list[torch.Tensor] = []
    texts: list[str] = []
    datasets: list[str] = []
    sent_idx: list[int] = []
    for batch in tqdm(loader, desc="encode", leave=False):
        eeg = batch["eeg"].to(device)
        lengths = batch["lengths"].to(device)
        if temporal_shuffle:
            eeg = shuffle_word_order(eeg, lengths, batch["sentence_index"], seed)
        noise_seeds = None
        if gaussian_noise > 0.0:
            noise_seeds = [int(seed) + int(s) for s in batch["sentence_index"].tolist()]
        h_bert, h_glove = model(
            eeg,
            lengths,
            batch["subject_ids"],
            gaussian_noise=gaussian_noise,
            noise_seeds=noise_seeds,
        )
        bert_parts.append(h_bert.cpu())
        glove_parts.append(h_glove.cpu())
        texts.extend(batch["sentence_texts"])
        datasets.extend(batch["datasets"])
        sent_idx.extend(int(s) for s in batch["sentence_index"].tolist())
    return (
        torch.cat(bert_parts, dim=0),
        torch.cat(glove_parts, dim=0),
        texts,
        datasets,
        sent_idx,
    )


def subset(mask: list[int], *arrays):
    index = torch.tensor(mask, dtype=torch.long)
    out = []
    for arr in arrays:
        if torch.is_tensor(arr):
            out.append(arr[index])
        else:
            out.append([arr[i] for i in mask])
    return tuple(out)


def scope_mask(datasets: list[str], keep: str | None) -> list[int]:
    if keep is None:
        return list(range(len(datasets)))
    return [i for i, name in enumerate(datasets) if name == keep]


def aligned_text_gallery(
    texts: list[str],
    bert_bank: dict[str, torch.Tensor],
    glove_bank: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t_bert = torch.stack([bert_bank[t] for t in texts], dim=0)
    t_glove = torch.stack([glove_bank[t] for t in texts], dim=0)
    labels = torch.arange(len(texts), dtype=torch.long)
    return t_bert, t_glove, labels


def unique_text_gallery(
    texts: list[str],
    bert_bank: dict[str, torch.Tensor],
    glove_bank: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    order: list[str] = []
    seen: dict[str, int] = {}
    for text in texts:
        if text not in seen:
            seen[text] = len(order)
            order.append(text)
    labels = torch.tensor([seen[t] for t in texts], dtype=torch.long)
    t_bert = torch.stack([bert_bank[t] for t in order], dim=0)
    t_glove = torch.stack([glove_bank[t] for t in order], dim=0)
    return t_bert, t_glove, labels, order


def mean_pool_by_text(
    h_bert: torch.Tensor,
    h_glove: torch.Tensor,
    texts: list[str],
) -> tuple[torch.Tensor, torch.Tensor, list[str], dict[str, float]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, text in enumerate(texts):
        groups[text].append(i)
    unique = sorted(groups)
    pooled_b: list[torch.Tensor] = []
    pooled_g: list[torch.Tensor] = []
    n_rec: list[int] = []
    for text in unique:
        rows = groups[text]
        n_rec.append(len(rows))
        pooled_b.append(F.normalize(h_bert[rows].mean(dim=0), dim=0))
        pooled_g.append(F.normalize(h_glove[rows].mean(dim=0), dim=0))
    stats = {
        "n_unique_texts": float(len(unique)),
        "mean_recordings_per_text": float(sum(n_rec) / max(len(n_rec), 1)),
        "min_recordings_per_text": float(min(n_rec) if n_rec else 0),
        "max_recordings_per_text": float(max(n_rec) if n_rec else 0),
    }
    return torch.stack(pooled_b, dim=0), torch.stack(pooled_g, dim=0), unique, stats


def fused_sim(
    h_bert: torch.Tensor,
    h_glove: torch.Tensor,
    t_bert: torch.Tensor,
    t_glove: torch.Tensor,
    w: float,
) -> torch.Tensor:
    return float(w) * (h_bert @ t_bert.T) + (1.0 - float(w)) * (h_glove @ t_glove.T)


def pool_from_sim(
    sim: torch.Tensor,
    labels: torch.Tensor,
    pool_sizes: tuple[int, ...],
    seed: int,
    ks: tuple[int, ...] = (1, 5),
) -> dict[str, dict[str, float]]:
    labels = labels.to(dtype=torch.long)
    full = fused_retrieval_metrics(sim, torch.zeros_like(sim), labels, w=1.0, ks=ks)
    full.pop("w", None)
    results: dict[str, dict[str, float]] = {"full": full}
    n_query = sim.size(0)
    n_gallery = sim.size(1)
    if n_query == 0:
        for pool_size in pool_sizes:
            results[str(pool_size)] = {f"top{k}": 0.0 for k in ks}
            results[str(pool_size)]["mrr"] = 0.0
        return results

    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)
    for pool_size in pool_sizes:
        if pool_size >= n_gallery:
            results[str(pool_size)] = results["full"]
            continue
        ranks: list[float] = []
        for q in range(n_query):
            true_g = int(labels[q].item())
            other = [j for j in range(n_gallery) if j != true_g]
            perm = torch.randperm(len(other), generator=rng)[: pool_size - 1]
            cands = [true_g] + [other[int(i)] for i in perm.tolist()]
            scores = sim[q, cands]
            rank = int((scores.argsort(descending=True) == 0).nonzero(as_tuple=False).item()) + 1
            ranks.append(float(rank))
        ranks_t = torch.tensor(ranks)
        pool_metrics = {f"top{k}": float((ranks_t <= float(k)).float().mean().item()) for k in ks}
        pool_metrics["mrr"] = float((1.0 / ranks_t).mean().item())
        results[str(pool_size)] = pool_metrics
    return results


def rank_from_sim(sim: np.ndarray, labels: np.ndarray) -> np.ndarray:
    true = sim[np.arange(sim.shape[0]), labels]
    return 1.0 + (sim > true[:, None]).sum(axis=1).astype(np.float64)


def permutation_test(
    sim: torch.Tensor,
    labels: torch.Tensor,
    n_perm: int,
    seed: int,
) -> dict[str, float]:
    sim_np = np.asarray(sim.cpu().numpy(), dtype=np.float64)
    labels_np = np.asarray(labels.cpu().numpy(), dtype=np.int64)
    n_gallery = sim_np.shape[1]
    obs_ranks = rank_from_sim(sim_np, labels_np)
    obs_r1 = float((obs_ranks <= 1.0).mean())
    obs_mrr = float((1.0 / obs_ranks).mean())
    if n_perm <= 0 or n_gallery < 2:
        return {
            "n_permutations": n_perm,
            "observed_top1": obs_r1,
            "observed_mrr": obs_mrr,
            "p_top1": float("nan"),
            "p_mrr": float("nan"),
        }
    rng = np.random.default_rng(seed)
    null_r1 = np.empty(n_perm, dtype=np.float64)
    null_mrr = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        perm = rng.permutation(n_gallery)
        ranks = rank_from_sim(sim_np[:, perm], labels_np)
        null_r1[p] = float((ranks <= 1.0).mean())
        null_mrr[p] = float((1.0 / ranks).mean())
        if (p + 1) % 1000 == 0 or p == 0:
            print(f"  permutation {p + 1}/{n_perm}")
    p_top1 = float((1.0 + np.sum(null_r1 >= obs_r1)) / (n_perm + 1))
    p_mrr = float((1.0 + np.sum(null_mrr >= obs_mrr)) / (n_perm + 1))
    return {
        "n_permutations": n_perm,
        "observed_top1": obs_r1,
        "observed_mrr": obs_mrr,
        "null_top1_mean": float(null_r1.mean()),
        "null_mrr_mean": float(null_mrr.mean()),
        "p_top1": p_top1,
        "p_mrr": p_mrr,
    }


def print_pool_table(title: str, pools: dict[str, dict[str, float]]) -> None:
    print(f"\n{title}")
    print(f"{'pool':>8} | {'top1':>8} | {'top5':>8} | {'mrr':>8}")
    print("-" * 41)
    order = ["full"] + [k for k in pools if k != "full"]
    for key in order:
        row = pools[key]
        print(
            f"{key:>8} | {row['top1']:8.4f} | {row.get('top5', float('nan')):8.4f} | "
            f"{row['mrr']:8.4f}"
        )
    full = pools["full"]
    extra = ""
    if "chance_top1" in full:
        extra = f" chance={full['chance_top1']:.4f} n={full.get('n_queries')} gallery={full.get('n_gallery')}"
    print(f"Full-pool summary — top1={full['top1']:.4f} top5={full.get('top5', float('nan')):.4f} mrr={full['mrr']:.4f}{extra}")


def retrieval_block(
    h_bert: torch.Tensor,
    h_glove: torch.Tensor,
    t_bert: torch.Tensor,
    t_glove: torch.Tensor,
    labels: torch.Tensor,
    w: float,
    pool_sizes: tuple[int, ...],
    seed: int,
) -> tuple[dict[str, dict[str, float]], torch.Tensor]:
    sim = fused_sim(h_bert, h_glove, t_bert, t_glove, w)
    pools = pool_from_sim(sim, labels, pool_sizes, seed)
    return pools, sim


def run_scope(
    name: str,
    h_bert: torch.Tensor,
    h_glove: torch.Tensor,
    texts: list[str],
    bert_bank: dict[str, torch.Tensor],
    glove_bank: dict[str, torch.Tensor],
    w: float,
    pool_sizes: tuple[int, ...],
    seed: int,
    n_perm: int,
    perm_seed: int,
    run_perm: bool,
) -> dict:
    t_align_b, t_align_g, labels_id = aligned_text_gallery(texts, bert_bank, glove_bank)
    honest_pools, honest_sim = retrieval_block(
        h_bert, h_glove, t_align_b, t_align_g, labels_id, w, pool_sizes, seed
    )
    print_pool_table(f"{name} honest (no dedupe)", honest_pools)

    t_uni_b, t_uni_g, labels_uni, unique = unique_text_gallery(texts, bert_bank, glove_bank)
    unique_pools, unique_sim = retrieval_block(
        h_bert, h_glove, t_uni_b, t_uni_g, labels_uni, w, pool_sizes, seed
    )
    print(
        f"Unique-text gallery: {len(texts)} EEG queries vs {len(unique)} unique texts "
        f"(chance top-1 ≈ {1.0 / max(len(unique), 1):.4f})."
    )
    print_pool_table(f"{name} unique-text gallery", unique_pools)

    p_bert, p_glove, pooled_texts, pool_stats = mean_pool_by_text(h_bert, h_glove, texts)
    t_pool_b, t_pool_g, labels_pool, _ = unique_text_gallery(
        pooled_texts, bert_bank, glove_bank
    )
    print(
        f"Mean-pooled by sentence_text: {int(pool_stats['n_unique_texts'])} unique texts, "
        f"mean {pool_stats['mean_recordings_per_text']:.1f} recordings/text "
        f"(min {int(pool_stats['min_recordings_per_text'])}, "
        f"max {int(pool_stats['max_recordings_per_text'])})"
    )
    mean_pools, mean_sim = retrieval_block(
        p_bert, p_glove, t_pool_b, t_pool_g, labels_pool, w, pool_sizes, seed
    )
    print_pool_table(f"{name} mean-pool subjects per text", mean_pools)

    perms = {}
    if run_perm:
        print(f"[{name}] sentence-label permutations n={n_perm} (honest)...")
        perms["honest"] = permutation_test(honest_sim, labels_id, n_perm, perm_seed)
        print(
            f"  honest p_top1={perms['honest']['p_top1']:.4g} "
            f"p_mrr={perms['honest']['p_mrr']:.4g}"
        )
        print(f"[{name}] sentence-label permutations n={n_perm} (unique-text)...")
        perms["unique_text"] = permutation_test(
            unique_sim, labels_uni, n_perm, perm_seed + 17
        )
        print(
            f"  unique-text p_top1={perms['unique_text']['p_top1']:.4g} "
            f"p_mrr={perms['unique_text']['p_mrr']:.4g}"
        )
        print(f"[{name}] sentence-label permutations n={n_perm} (mean-pool)...")
        perms["mean_pool"] = permutation_test(
            mean_sim, labels_pool, n_perm, perm_seed + 31
        )
        print(
            f"  mean-pool p_top1={perms['mean_pool']['p_top1']:.4g} "
            f"p_mrr={perms['mean_pool']['p_mrr']:.4g}"
        )

    return {
        "n": len(texts),
        "n_unique_texts": len(unique),
        "mean_pool_stats": pool_stats,
        "honest": honest_pools,
        "unique_text": unique_pools,
        "mean_pool": mean_pools,
        "permutations": perms or None,
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")
    if not args.checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    print("Building global unique-text split...")
    assigned, split_meta = build_global_split(
        args.cache_zuco1,
        args.cache_zuco2,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.split_seed,
    )
    test_recs = filter_records(assigned, splits={"test"})
    print(f"Test recordings: {len(test_recs)}")
    test_ds = TaggedEegDataset(test_recs, preload=False)

    unique_texts = sorted({r.text for r in assigned})
    bert_bank, glove_bank = build_text_banks(unique_texts, device)

    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if args.w_star is not None:
        w_star = float(args.w_star)
    else:
        w_star = 1.0
        clip_json = Path(__file__).resolve().parent.parent / "reports" / "clip_bert_glove_combined.json"
        if clip_json.exists():
            meta = json.loads(clip_json.read_text(encoding="utf-8"))
            w_star = float(meta.get("w_star", 1.0))
    print(f"Using w*={w_star:g} (locked from CLIP val)")

    model = DualHeadClipModel(
        embed_dim=int(payload.get("embed_dim", 128)),
        hidden_dim=int(payload.get("mlp_hidden_dim", 256)),
        dropout=float(payload.get("mlp_dropout", 0.1)),
    ).to(device)
    model.load_trained_state(payload["model"], payload.get("subject_ids"))
    model.freeze_eegnet()
    print(
        f"Loaded {args.checkpoint} (epoch {payload.get('epoch')}, "
        f"val_r1_mean={payload.get('val_r1_mean')})"
    )

    pool_sizes = parse_pool_sizes(args.pool_sizes)
    controls = {
        "clean": {"temporal_shuffle": False, "gaussian_noise": 0.0},
        "temporal_shuffle": {"temporal_shuffle": True, "gaussian_noise": 0.0},
        "gaussian_noise": {
            "temporal_shuffle": False,
            "gaussian_noise": float(args.gaussian_noise),
        },
    }
    scopes = {
        "pooled": None,
        DATASET_ZUCO1: DATASET_ZUCO1,
        DATASET_ZUCO2: DATASET_ZUCO2,
    }

    report: dict = {
        "checkpoint": str(args.checkpoint.resolve()),
        "w_star": w_star,
        "gaussian_noise_sigma": args.gaussian_noise,
        "n_permutations": args.n_permutations,
        "split": {k: v for k, v in split_meta.items() if k != "text_to_split"},
        "controls": {},
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }

    for control_name, flags in controls.items():
        print("\n" + "=" * 60)
        print(
            f"{control_name}: shuffle={flags['temporal_shuffle']} "
            f"noise={flags['gaussian_noise']}"
        )
        print("=" * 60)
        h_bert, h_glove, texts, datasets, _sent = encode_recordings(
            model,
            test_ds,
            device,
            args.eval_batch_size,
            temporal_shuffle=flags["temporal_shuffle"],
            gaussian_noise=flags["gaussian_noise"],
            seed=args.seed,
        )
        control_out: dict = {}
        for scope_name, keep in scopes.items():
            idx = scope_mask(datasets, keep)
            if not idx:
                continue
            hb, hg, tx = subset(idx, h_bert, h_glove, texts)
            print(f"\n----- {control_name} / {scope_name} n={len(tx)} -----")
            control_out[scope_name] = run_scope(
                f"{control_name}/{scope_name}",
                hb,
                hg,
                tx,
                bert_bank,
                glove_bank,
                w_star,
                pool_sizes,
                args.seed,
                args.n_permutations,
                args.perm_seed,
                run_perm=(control_name == "clean"),
            )
        report["controls"][control_name] = control_out

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {args.output_json}")


if __name__ == "__main__":
    main()
