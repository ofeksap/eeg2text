#!/usr/bin/env python3
"""Synthetic alignment and planted-effect checks for lexical-offset RSA."""

from __future__ import annotations

import numpy as np
import torch

from evaluate_word_temporal_offset_rsa import (
    DEPENDENTS,
    OFFSET_NAMES,
    PREDICTOR_NAMES,
    build_macro_offset_items,
    build_pair_table,
    offset_metrics,
)


def unit(index: int, dim: int = 12) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float64)
    vector[index % dim] = 1.0
    return vector


def test_common_support_and_offset_indexing() -> None:
    record = {
        "text": "one two three four five six",
        "n_sentence_words": 6,
        "positions": torch.tensor([2, 3]),
        "pooled": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    }
    final_rows = {
        "clean_final": [torch.tensor([[1.0, 0.0], [0.0, 1.0]])],
        "zero_final": [torch.tensor([[0.7, 0.3], [0.3, 0.7]])],
        "swap_0_final": [torch.tensor([[0.2, 0.8], [0.8, 0.2]])],
    }
    swapped = [[{**record, "pooled": torch.tensor([[0.2, 0.8], [0.8, 0.2]])}]]
    semantics = {(record["text"], t): unit(t) for t in range(6)}
    items, counts = build_macro_offset_items(
        [record], final_rows, swapped, semantics
    )
    assert counts["n_common_support_items"] == 2
    assert [item["t"] for item in items] == [2, 3]
    assert np.allclose(items[0]["semantics"][0], semantics[(record["text"], 0)])
    assert np.allclose(items[0]["semantics"][4], semantics[(record["text"], 4)])
    missing = dict(semantics)
    del missing[(record["text"], 0)]
    items_missing, _ = build_macro_offset_items(
        [record], final_rows, swapped, missing
    )
    assert [item["t"] for item in items_missing] == [3]


def fake_item(text: str, t: int, total: int, index: int) -> dict:
    embeddings = {
        "clean_local": unit(index),
        "clean_final": unit(index + 1),
        "zero_final": unit(index + 2),
        "swap_0_local": unit(index + 3),
        "swap_0_final": unit(index + 4),
    }
    return {
        "text": text,
        "t": t,
        "T": total,
        "semantics": [unit(index + k) for k in range(5)],
        "fixation_pattern": np.asarray([1.0, index % 2, 1.0]),
        "fixation_count": float(2 + index % 2),
        "embeddings": embeddings,
    }


def test_exact_slot_pairing() -> None:
    items = [
        fake_item("a", 2, 8, 0),
        fake_item("b", 2, 8, 1),
        fake_item("c", 2, 8, 2),
        fake_item("d", 3, 8, 3),
        fake_item("e", 3, 8, 4),
    ]
    table, counts = build_pair_table(items, n_swap=1)
    assert counts["n_pairs"] == 4
    assert set(table.slots.tolist()) == {"2,8", "3,8"}
    assert set(table.y) == set(DEPENDENTS)


def test_planted_central_peak() -> None:
    rng = np.random.default_rng(8)
    n = 800
    x = rng.normal(size=(n, len(PREDICTOR_NAMES)))
    y = 0.95 * x[:, 2] + 0.08 * rng.normal(size=n)
    metrics = offset_metrics(x, y, np.ones(n))
    central = abs(metrics["rho"]["k+0"])
    flank = max(
        abs(value)
        for name, value in metrics["rho"].items()
        if name != "k+0"
    )
    assert central > 0.95
    assert central > flank + 0.8
    assert metrics["joint_beta"]["k+0"] > 0.95
    assert list(metrics["rho"]) == list(OFFSET_NAMES)


def main() -> None:
    test_common_support_and_offset_indexing()
    test_exact_slot_pairing()
    test_planted_central_peak()
    print("word temporal offset RSA unit checks passed")


if __name__ == "__main__":
    main()
