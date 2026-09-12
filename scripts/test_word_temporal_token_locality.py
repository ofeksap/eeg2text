#!/usr/bin/env python3
"""Synthetic tests for causal word-token locality controls."""

from __future__ import annotations

import numpy as np
import torch

from evaluate_word_temporal_token_locality import (
    average_retrieval_tables,
    build_position_matched_donors,
    decode_single_token_replacements,
    paired_retrieval_table,
    permuted_record_copies,
)


def record(
    text: str,
    subject: str,
    positions: list[int],
    values: list[list[float]],
) -> dict:
    return {
        "text": text,
        "subject": subject,
        "dataset": "zuco2",
        "positions": torch.tensor(positions),
        "pooled": torch.tensor(values),
        "n_pooled": len(positions),
        "n_sentence_words": 5,
    }


def test_donor_matching_is_cross_sentence_and_position_matched() -> None:
    records = [
        record("a", "S1", [0, 2], [[1.0, 0.0], [2.0, 0.0]]),
        record("b", "S1", [0, 2], [[3.0, 0.0], [4.0, 0.0]]),
        record("c", "S2", [0, 2], [[5.0, 0.0], [6.0, 0.0]]),
    ]
    donors, stats = build_position_matched_donors(records, seed=4)
    assert donors[0] == {0: 1, 2: 1}
    assert donors[1] == {0: 0, 2: 0}
    assert donors[2] == {}
    assert stats["same_subject_rate"] == 1.0
    assert stats["n_unavailable"] == 2


class IdentityDecoder:
    def decode_from_pooled(self, pooled, positions, mask):
        self.pooled = pooled.detach().cpu()
        self.positions = positions.detach().cpu()
        self.mask = mask.detach().cpu()
        return pooled


def test_single_token_intervention_changes_exact_compact_slot() -> None:
    records = [
        record("a", "S1", [0, 2], [[1.0, 10.0], [2.0, 20.0]]),
        record("b", "S1", [0, 2], [[3.0, 30.0], [4.0, 40.0]]),
    ]
    model = IdentityDecoder()
    outputs, counts = decode_single_token_replacements(
        model,
        records,
        [{0: 1, 2: 1}, {0: 0, 2: 0}],
        offset=1,
        device=torch.device("cpu"),
        batch_size=8,
    )
    assert counts["n_interventions"] == 2
    assert torch.equal(model.positions[0, :2], records[0]["positions"])
    assert torch.equal(model.mask[0, :2], torch.tensor([True, True]))
    assert torch.equal(model.pooled[0, 0], records[0]["pooled"][0])
    assert torch.equal(model.pooled[0, 1], records[1]["pooled"][1])
    assert torch.equal(outputs[(0, 0)], records[0]["pooled"][0])


def test_random_permutation_preserves_multiset_and_metadata() -> None:
    records = [
        record(
            "a",
            "S1",
            [0, 2, 4],
            [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]],
        )
    ]
    permuted, stats = permuted_record_copies(records, seed=11)
    assert torch.equal(permuted[0]["positions"], records[0]["positions"])
    assert sorted(map(tuple, permuted[0]["pooled"].tolist())) == sorted(
        map(tuple, records[0]["pooled"].tolist())
    )
    assert not torch.equal(permuted[0]["pooled"], records[0]["pooled"])
    assert stats["preserves_token_multiset"] is True


def test_fixed_same_tt_gallery_and_map_averaging() -> None:
    gallery = {
        "vectors": {
            ("a", 0): torch.tensor([1.0, 0.0]),
            ("b", 0): torch.tensor([0.0, 1.0]),
        },
        "lengths": {("a", 0): {5}, ("b", 0): {5}},
        "by_t": {0: [("a", 0), ("b", 0)]},
    }
    base = {
        "record_i": 0,
        "text": "a",
        "t": 0,
        "T": 5,
        "clean": torch.tensor([1.0, 0.0]),
    }
    table_a = paired_retrieval_table(
        [{**base, "corrupt": torch.tensor([0.0, 1.0])}], gallery
    )
    table_b = paired_retrieval_table(
        [{**base, "corrupt": torch.tensor([1.0, 0.0])}], gallery
    )
    averaged = average_retrieval_tables([table_a, table_b])
    assert np.array_equal(averaged["clean_hits"], np.asarray([1.0]))
    assert np.array_equal(averaged["chance"], np.asarray([0.5]))
    assert np.array_equal(averaged["corrupt_hits"], np.asarray([0.5]))


if __name__ == "__main__":
    test_donor_matching_is_cross_sentence_and_position_matched()
    test_single_token_intervention_changes_exact_compact_slot()
    test_random_permutation_preserves_multiset_and_metadata()
    test_fixed_same_tt_gallery_and_map_averaging()
    print("token locality synthetic tests passed")
