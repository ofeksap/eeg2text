#!/usr/bin/env python3
"""Focused unit checks for evaluate_word_temporal_mrrsa.py."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from fasttext_semantics import FastTextSemantics
from evaluate_word_temporal_mrrsa import (
    PREDICTORS,
    PairTable,
    assert_disjoint_text_splits,
    build_pair_table,
    empirical_train_test_transform,
    fdr_bh,
    induced_permutation_indices,
    regression_summary,
)


def unit_vector(index: int, dim: int = 16) -> np.ndarray:
    out = np.zeros(dim, dtype=np.float64)
    out[index % dim] = 1.0
    return out


def fake_item(text: str, t: int, total: int, index: int) -> dict:
    embeddings = {
        "clean": unit_vector(index),
        "within_word_time": unit_vector(index + 1),
        "electrode_perm": unit_vector(index + 2),
        "zero_eeg": unit_vector(t),
        "swap_0": unit_vector(index + 3),
        "swap_1": unit_vector(index + 4),
    }
    return {
        "text": text,
        "t": t,
        "T": total,
        "target_glove": unit_vector(index, 8),
        "context_glove": unit_vector(index + 1, 8),
        "pos": ["NOUN", "VERB", "ADJ"][index % 3],
        "lemma": f"lemma-{index}",
        "frequency": float(index),
        "length": index + 2,
        "fixation_pattern": np.asarray([1.0, index % 2, 1.0]),
        "fixation_count": float(2 + index % 2),
        "embeddings": embeddings,
    }


def test_exact_slot_pairs() -> None:
    items = [
        fake_item("a", 0, 3, 0),
        fake_item("b", 0, 3, 1),
        fake_item("c", 0, 3, 2),
        fake_item("d", 1, 3, 3),
        fake_item("e", 1, 3, 4),
    ]
    table, counts = build_pair_table(items)
    assert counts["n_pairs"] == 4
    assert counts["n_slots_analyzed"] == 2
    assert set(table.slots.tolist()) == {"0,3", "1,3"}
    assert not any(
        (a in {"a", "b", "c"} and b in {"d", "e"})
        for a, b in zip(table.text_a, table.text_b, strict=True)
    )
    perm = induced_permutation_indices(items, np.random.default_rng(1))
    assert sorted(perm) == [(0, 3), (1, 3)]
    assert sorted(perm[(0, 3)].tolist()) == [0, 1, 2]


def test_regression_recovers_predictor() -> None:
    rng = np.random.default_rng(4)
    n = 500
    x = rng.normal(size=(n, len(PREDICTORS)))
    y = 0.9 * x[:, 0] + 0.1 * rng.normal(size=n)
    texts = np.asarray([f"text-{i % 40}" for i in range(n)], dtype=object)
    table = PairTable(
        x=x,
        y={"clean": y},
        text_a=texts,
        text_b=np.roll(texts, 1),
        slots=np.asarray(["0,10"] * n, dtype=object),
        slot_weight=np.ones(n),
        pair_weight=np.ones(n),
    )
    result = regression_summary(table, y, np.ones(n), n_folds=5, seed=3)
    assert result["beta"]["target_semantics"] > 0.9
    assert result["drop_one_delta_r2"]["target_semantics"] > 0.8
    assert result["r2"] > 0.9


def test_train_fitted_empirical_transform() -> None:
    train = np.asarray([0.0, 1.0, 2.0, 3.0])
    test = np.asarray([-10.0, 1.5, 20.0])
    transformed_train, transformed_test = empirical_train_test_transform(
        train, test, np.ones(train.size)
    )
    assert abs(float(transformed_train.mean())) < 1e-12
    assert transformed_test[0] < transformed_test[1] < transformed_test[2]
    shifted_train, shifted_test = empirical_train_test_transform(
        train, np.asarray([1.5]), np.ones(train.size)
    )
    assert np.allclose(transformed_train, shifted_train)
    assert np.allclose(transformed_test[1], shifted_test[0])


def test_fasttext_never_uses_placeholder() -> None:
    class FakeSubwordModel:
        @staticmethod
        def get_word_vector(token: str) -> np.ndarray:
            assert token not in {"[UNK]", "<unk>"}
            return np.asarray([len(token), 1.0, 2.0], dtype=np.float32)

    encoder = FastTextSemantics.__new__(FastTextSemantics)
    encoder.model = FakeSubwordModel()
    encoder.dimension = 3
    vectors, valid, normalized = encoder.encode_tokens(["UnseenWord", " ... "])
    assert normalized == ["unseenword", ""]
    assert valid.tolist() == [True, False]
    assert np.linalg.norm(vectors[0]) > 0.99
    assert np.all(vectors[1] == 0)


def test_split_and_fdr_guards() -> None:
    train = [SimpleNamespace(text="train")]
    val = [SimpleNamespace(text="val")]
    test = [SimpleNamespace(text="test")]
    assert_disjoint_text_splits(train, val, test)
    try:
        assert_disjoint_text_splits(train, [SimpleNamespace(text="train")], test)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Text leakage was not detected")
    adjusted = fdr_bh({"a": 0.001, "b": 0.02, "c": 0.5})
    assert adjusted["a"] <= adjusted["b"] <= adjusted["c"]
    assert all(0.0 <= value <= 1.0 for value in adjusted.values())


def main() -> None:
    test_exact_slot_pairs()
    test_regression_recovers_predictor()
    test_train_fitted_empirical_transform()
    test_fasttext_never_uses_placeholder()
    test_split_and_fdr_guards()
    print("word temporal mrRSA unit checks passed")


if __name__ == "__main__":
    main()
