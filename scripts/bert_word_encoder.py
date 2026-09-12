#!/usr/bin/env python3
"""Frozen BERT-base word embeddings aligned to a pre-tokenized word list."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from text_space_diagnostic import BERT_MODEL

BERT_DIM = 768
BERT_LAYER = 12
BERT_MAX_LENGTH = 256


def words_key(words: list[str]) -> str:
    return "\u0001".join(words)


def _pool_word_hidden(
    hidden_row: torch.Tensor,
    word_ids: list[int | None] | None,
    n_words: int,
) -> torch.Tensor:
    pooled = hidden_row.new_zeros(n_words, hidden_row.size(-1))
    counts = hidden_row.new_zeros(n_words, 1)
    if not word_ids:
        return torch.zeros(n_words, BERT_DIM, dtype=torch.float32)
    n_tokens = min(len(word_ids), hidden_row.size(0))
    for token_i in range(n_tokens):
        word_i = word_ids[token_i]
        if word_i is None or word_i < 0 or word_i >= n_words:
            continue
        pooled[word_i] = pooled[word_i] + hidden_row[token_i]
        counts[word_i] += 1
    pooled = pooled / counts.clamp(min=1.0)
    missing = counts.squeeze(-1) == 0
    if bool(missing.any()):
        pooled[missing] = 0.0
    return F.normalize(pooled.float(), p=2, dim=-1).cpu()


@torch.no_grad()
def encode_bert_words(
    word_lists: list[list[str]],
    device: torch.device,
    batch_size: int = 16,
    layer: int = BERT_LAYER,
    max_length: int = BERT_MAX_LENGTH,
) -> list[torch.Tensor]:
    """Contextual BERT embeddings, one vector per input word.

    Args:
        word_lists: each item is the full sentence as ZuCo words (including skips).
        layer: hidden-state index; 12 is last layer of bert-base (same as CLIP BERT-L12).

    Returns:
        List of (T_text, 768) L2-normalized float32 CPU tensors.
    """
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)
    model = AutoModel.from_pretrained(BERT_MODEL, output_hidden_states=True)
    model.to(device)
    model.eval()

    out: list[torch.Tensor] = []
    for start in range(0, len(word_lists), batch_size):
        batch = word_lists[start : start + batch_size]
        encode_batch = [words if words else [""] for words in batch]
        encoding = tokenizer(
            encode_batch,
            is_split_into_words=True,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        word_id_rows = [encoding.word_ids(batch_index=i) for i in range(len(encode_batch))]
        tensors = {key: value.to(device) for key, value in encoding.items()}
        hidden = model(**tensors).hidden_states[layer]
        for row, words in enumerate(batch):
            n_words = len(words)
            if n_words == 0:
                out.append(torch.zeros(0, BERT_DIM, dtype=torch.float32))
                continue
            out.append(_pool_word_hidden(hidden[row], word_id_rows[row], n_words))
        del hidden
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def encode_bert_word_bank(
    unique_word_lists: list[list[str]],
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, torch.Tensor]:
    """Map words_key(word_list) → (T_text, 768) CPU tensor."""
    unique: list[list[str]] = []
    seen: set[str] = set()
    for words in unique_word_lists:
        key = words_key(words)
        if key in seen:
            continue
        seen.add(key)
        unique.append(list(words))
    print(f"Encoding BERT-L12 words for {len(unique)} unique word lists...")
    mats = encode_bert_words(unique, device, batch_size=batch_size)
    return {words_key(words): mat for words, mat in zip(unique, mats, strict=True)}


def _self_check() -> None:
    hidden = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    # CLS, word0, word0, word1
    pooled = _pool_word_hidden(hidden, [None, 0, 0, 1], n_words=2)
    assert pooled.shape == (2, 3)
    assert abs(float(pooled[0].norm()) - 1.0) < 1e-5
    assert abs(float(pooled[1].norm()) - 1.0) < 1e-5
    print("bert_word_encoder pool self-check passed")


if __name__ == "__main__":
    _self_check()

