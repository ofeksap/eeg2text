#!/usr/bin/env python3
"""Synthetic integrity tests for conditional-tT generalization."""

from __future__ import annotations

import numpy as np
import torch

from bert_word_encoder import words_key
from global_text_split import Recording
from word_temporal_generalization import (
    Protocol,
    aggregate_query_rows,
    aligned_average_tables,
    build_normalization_stats,
    fixed_gallery_from_texts,
    normalize_pooled_records,
    randomly_permute_records,
    retrieval_table,
    table_metrics,
    validate_protocols,
    zero_pooled_records,
)


def info(
    text: str,
    split: str,
    *,
    subject: str = "S1",
    dataset: str = "zuco1",
) -> Recording:
    return Recording(
        path=f"/tmp/{subject}_{text}.npz",
        subject_id=subject,
        sentence_index=0,
        dataset=dataset,
        text=text,
        split=split,
    )


def pooled(
    text: str,
    subject: str,
    values: list[list[float]],
    *,
    dataset: str = "zuco1",
) -> dict:
    n = len(values)
    return {
        "text": text,
        "subject": subject,
        "dataset": dataset,
        "positions": torch.arange(n),
        "pooled": torch.tensor(values, dtype=torch.float32),
        "n_pooled": n,
        "n_sentence_words": n,
        "all_word_texts": [f"w{i}" for i in range(n)],
    }


def assert_raises(error_type, message: str, function, *args) -> None:
    try:
        function(*args)
    except error_type as error:
        assert message in str(error)
    else:
        raise AssertionError(f"Expected {error_type.__name__}: {message}")


def test_protocol_rejects_text_and_subject_leakage() -> None:
    records = [info("a", "train"), info("a", "test"), info("b", "val")]
    leaking = Protocol(
        "bad",
        "heldout_text",
        None,
        None,
        None,
        (0,),
        (2,),
        (1,),
        (),
    )
    assert_raises(
        RuntimeError,
        "train text leaked",
        validate_protocols,
        records,
        {"bad": leaking},
    )
    loso_records = [
        info("a", "train", subject="S1"),
        info("b", "val", subject="S2"),
        info("c", "test", subject="S1"),
    ]
    bad_loso = Protocol(
        "bad_loso",
        "loso",
        "zuco1",
        "zuco1",
        "S1",
        (0,),
        (1,),
        (2,),
        (),
    )
    assert_raises(
        RuntimeError,
        "held subject leaked",
        validate_protocols,
        loso_records,
        {"bad_loso": bad_loso},
    )


def test_strict_normalization_never_uses_target_and_has_no_identity_fallback() -> None:
    source = [
        pooled("a", "S1", [[1.0, 2.0], [3.0, 4.0]]),
        pooled("b", "S2", [[5.0, 6.0]]),
    ]
    target = [pooled("c", "T1", [[100.0, 200.0]])]
    stats, audit = build_normalization_stats(
        source,
        target,
        policy="strict",
        all_subjects=[("zuco1", "S1"), ("zuco1", "S2"), ("zuco1", "T1")],
    )
    assert audit["uses_target_distribution"] is False
    assert audit["target_calibration_token_count"] == 0
    assert torch.equal(stats["zuco1::S1"][0], stats["zuco1::T1"][0])
    normalized = normalize_pooled_records(target, stats)
    assert not torch.equal(normalized[0]["pooled"], target[0]["pooled"])
    assert_raises(
        KeyError,
        "Missing normalization row",
        normalize_pooled_records,
        [pooled("x", "UNKNOWN", [[0.0, 0.0]])],
        stats,
    )


def test_adapted_normalization_uses_only_supplied_calibration_subject() -> None:
    source = [pooled("a", "S1", [[1.0, 2.0], [3.0, 4.0]])]
    calibration = [pooled("b", "T1", [[10.0, 20.0], [14.0, 24.0]])]
    stats, audit = build_normalization_stats(
        source,
        calibration,
        policy="adapted",
        all_subjects=[("zuco1", "S1"), ("zuco1", "T1")],
    )
    assert audit["uses_target_distribution"] is True
    assert audit["n_target_calibration_subjects"] == 1
    assert torch.allclose(
        stats["zuco1::T1"][0], torch.tensor([12.0, 22.0])
    )
    assert not torch.equal(
        stats["zuco1::S1"][0], stats["zuco1::T1"][0]
    )


def test_literal_zero_and_permutation_preserve_alignment() -> None:
    records = [
        pooled("a", "S1", [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    ]
    zero = zero_pooled_records(records)
    assert torch.count_nonzero(zero[0]["pooled"]) == 0
    assert torch.equal(zero[0]["positions"], records[0]["positions"])
    permuted = randomly_permute_records(records, seed=4)
    assert torch.equal(permuted[0]["positions"], records[0]["positions"])
    assert sorted(map(tuple, permuted[0]["pooled"].tolist())) == sorted(
        map(tuple, records[0]["pooled"].tolist())
    )
    assert not torch.equal(permuted[0]["pooled"], records[0]["pooled"])


def test_fixed_gallery_is_exact_tT_and_macro_averages_recordings() -> None:
    words = {"a": ["x", "y"], "b": ["u", "v"], "c": ["long"]}
    bank = {
        words_key(words["a"]): torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        words_key(words["b"]): torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
        words_key(words["c"]): torch.tensor([[0.7, 0.7]]),
    }
    gallery = fixed_gallery_from_texts(words, words, bank)
    rows = [
        {
            "record_i": 0,
            "subject": "S1",
            "dataset": "zuco1",
            "text": "a",
            "t": 0,
            "T": 2,
            "embedding": torch.tensor([1.0, 0.0]),
        },
        {
            "record_i": 1,
            "subject": "S2",
            "dataset": "zuco1",
            "text": "a",
            "t": 0,
            "T": 2,
            "embedding": torch.tensor([1.0, 0.0]),
        },
        {
            "record_i": 2,
            "subject": "S1",
            "dataset": "zuco1",
            "text": "b",
            "t": 0,
            "T": 2,
            "embedding": torch.tensor([0.0, 1.0]),
        },
    ]
    table = retrieval_table(rows, gallery)
    assert np.array_equal(table["hits"], np.ones(3))
    assert np.array_equal(table["chance"], np.full(3, 0.5))
    macro = aggregate_query_rows(rows)
    assert len(macro) == 2
    assert retrieval_table(macro, gallery)["hits"].size == 2
    # The length-one text cannot enter the length-two gallery.
    assert ("c", 0) not in gallery["by_slot"][(0, 2)]


def test_control_map_alignment_and_clustered_inference() -> None:
    base = {
        "hits": np.asarray([1.0, 0.0, 1.0]),
        "chance": np.asarray([0.5, 0.5, 0.5]),
        "ranks": np.asarray([1.0, 2.0, 1.0]),
        "reciprocal_ranks": np.asarray([1.0, 0.5, 1.0]),
        "recording_clusters": np.asarray([0, 0, 1], dtype=object),
        "text_clusters": np.asarray(["a", "a", "b"], dtype=object),
        "subject_clusters": np.asarray(["S1", "S1", "S2"], dtype=object),
        "keys": [(0, "a", 0, 2), (0, "a", 1, 2), (1, "b", 0, 2)],
    }
    second = {
        **base,
        "hits": np.asarray([0.0, 0.0, 1.0]),
        "ranks": np.asarray([2.0, 2.0, 1.0]),
        "reciprocal_ranks": np.asarray([0.5, 0.5, 1.0]),
    }
    averaged = aligned_average_tables([base, second])
    assert np.array_equal(averaged["hits"], np.asarray([0.5, 0.0, 1.0]))
    metrics = table_metrics(
        averaged, cluster="recording", n_boot=20, seed=3
    )
    assert metrics["n_queries"] == 3
    assert metrics["n_clusters"] == 2
    misaligned = {**second, "keys": list(reversed(second["keys"]))}
    assert_raises(
        ValueError,
        "unaligned",
        aligned_average_tables,
        [base, misaligned],
    )


if __name__ == "__main__":
    test_protocol_rejects_text_and_subject_leakage()
    test_strict_normalization_never_uses_target_and_has_no_identity_fallback()
    test_adapted_normalization_uses_only_supplied_calibration_subject()
    test_literal_zero_and_permutation_preserve_alignment()
    test_fixed_gallery_is_exact_tT_and_macro_averages_recordings()
    test_control_map_alignment_and_clustered_inference()
    print("generalization synthetic tests passed")
