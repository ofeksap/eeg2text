#!/usr/bin/env python3
"""Synthetic tests for sentence-level bag/Transformer comparison."""

from __future__ import annotations

import numpy as np
import torch

from train_sentence_bag_comparison import (
    SentenceEegEncoder,
    collate_pooled,
    retrieval_table,
)


def test_bag_is_exactly_token_permutation_invariant() -> None:
    torch.manual_seed(2)
    model = SentenceEegEncoder(
        "bag", embed_dim=4, d_model=6, bert_dim=5, dropout=0.0
    ).eval()
    tokens = torch.randn(2, 4, 4)
    positions = torch.tensor([[0, 2, 3, 0], [1, 2, 4, 5]])
    mask = torch.tensor(
        [[True, True, True, False], [True, True, True, True]]
    )
    output = model(tokens, positions, mask)
    permuted = tokens.clone()
    permuted[0, :3] = permuted[0, torch.tensor([2, 0, 1])]
    permuted[1] = permuted[1, torch.tensor([3, 1, 0, 2])]
    changed_positions = positions.flip(1)
    assert torch.allclose(
        output, model(permuted, changed_positions, mask), atol=1e-6
    )


def test_collation_retains_textual_positions_and_mask() -> None:
    records = [
        {
            "pooled": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            "positions": torch.tensor([0, 3]),
            "n_pooled": 2,
            "n_sentence_words": 5,
            "text": "a",
            "dataset": "d",
        },
        {
            "pooled": torch.tensor([[5.0, 6.0]]),
            "positions": torch.tensor([2]),
            "n_pooled": 1,
            "n_sentence_words": 4,
            "text": "b",
            "dataset": "d",
        },
    ]
    batch = collate_pooled(records)
    assert torch.equal(batch["positions"], torch.tensor([[0, 3], [2, 0]]))
    assert torch.equal(
        batch["mask"], torch.tensor([[True, True], [True, False]])
    )
    assert torch.equal(batch["T"], torch.tensor([5, 4]))


def test_conditional_gallery_uses_only_same_length_sentences() -> None:
    bank = {
        "a": torch.tensor([1.0, 0.0]),
        "b": torch.tensor([0.0, 1.0]),
        "c": torch.tensor([-1.0, 0.0]),
    }
    encoded = [
        {"embedding": bank["a"], "text": "a", "dataset": "d", "T": 5},
        {"embedding": bank["b"], "text": "b", "dataset": "d", "T": 5},
        {"embedding": bank["c"], "text": "c", "dataset": "d", "T": 7},
    ]
    conditional = retrieval_table(
        encoded, bank, conditional_T=True, macro_by_text=False
    )
    global_table = retrieval_table(
        encoded, bank, conditional_T=False, macro_by_text=False
    )
    assert conditional["query_keys"] == ["a", "b"]
    assert np.allclose(conditional["chance"], 0.5)
    assert global_table["query_keys"] == ["a", "b", "c"]
    assert np.allclose(global_table["chance"], 1.0 / 3.0)


if __name__ == "__main__":
    test_bag_is_exactly_token_permutation_invariant()
    test_collation_retains_textual_positions_and_mask()
    test_conditional_gallery_uses_only_same_length_sentences()
    print("sentence bag comparison synthetic tests passed")
