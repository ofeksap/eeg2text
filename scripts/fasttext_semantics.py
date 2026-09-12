"""Coverage-safe static semantics from the official fastText binary model."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from lemma_vocab import normalize_surface


DEFAULT_FASTTEXT_MODEL = (
    Path(__file__).resolve().parent.parent / "models" / "fasttext" / "cc.en.300.bin"
)


def normalize_fasttext_token(value: str) -> str:
    """Normalize a lexical token without ever inventing an unknown placeholder."""
    return normalize_surface(str(value)).strip().lower()


def l2_normalize_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(
        values,
        np.maximum(norms, 1e-12),
        out=np.zeros_like(values),
        where=norms > 1e-12,
    )


class FastTextSemantics:
    """Thin deterministic wrapper around ``fasttext.load_model``.

    Official binary models synthesize vectors from character n-grams for words
    absent from their explicit vocabulary. Empty normalized tokens are marked
    invalid rather than mapped to ``<unk>`` or another shared placeholder.
    """

    def __init__(self, model_path: Path | str):
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing fastText model: {path}. Run scripts/download_fasttext_cc_en.sh"
            )
        try:
            import fasttext
        except ImportError as exc:
            raise RuntimeError(
                "The fasttext package is required; install it with `pip install fasttext`."
            ) from exc
        self.path = path.resolve()
        self.model = fasttext.load_model(str(path))
        self.dimension = int(self.model.get_dimension())

    def encode_tokens(
        self, values: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        normalized = [normalize_fasttext_token(value) for value in values]
        vectors = np.zeros((len(normalized), self.dimension), dtype=np.float32)
        valid = np.zeros(len(normalized), dtype=bool)
        for i, token in enumerate(normalized):
            if not token:
                continue
            vector = np.asarray(self.model.get_word_vector(token), dtype=np.float32)
            if vector.shape == (self.dimension,) and np.all(np.isfinite(vector)):
                norm = float(np.linalg.norm(vector))
                if norm > 1e-12:
                    vectors[i] = vector / norm
                    valid[i] = True
        return vectors, valid, normalized

    def encode_contexts(
        self, contexts: Sequence[Sequence[str]]
    ) -> tuple[np.ndarray, np.ndarray]:
        vectors = np.zeros((len(contexts), self.dimension), dtype=np.float32)
        valid = np.zeros(len(contexts), dtype=bool)
        for i, words in enumerate(contexts):
            tokens = [
                token
                for value in words
                if (token := normalize_fasttext_token(value))
            ]
            if not tokens:
                continue
            matrix = np.stack(
                [
                    np.asarray(self.model.get_word_vector(token), dtype=np.float32)
                    for token in tokens
                ]
            )
            vector = matrix.mean(axis=0)
            norm = float(np.linalg.norm(vector))
            if np.all(np.isfinite(vector)) and norm > 1e-12:
                vectors[i] = vector / norm
                valid[i] = True
        return vectors, valid
