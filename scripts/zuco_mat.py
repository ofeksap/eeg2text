"""Open ZuCo NR ``sentenceData`` from HDF5 (2.0) or MATLAB v7 (1.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np
from scipy.io import loadmat

from import_dataset import extract_word_order_from_fixations

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
MATLAB5_PREFIX = b"MATLAB 5.0"
MATLAB73_PREFIX = b"MATLAB 7.3"
HDF5_USERBLOCK = 512


def mat_format(path: Path | str) -> str:
    """ZuCo 1.0 is MATLAB v7 (``MATLAB 5.0``). ZuCo 2.0 is v7.3 (HDF5 + 512-byte header)."""
    with open(path, "rb") as handle:
        head = handle.read(HDF5_USERBLOCK + len(HDF5_MAGIC))
    if head.startswith(HDF5_MAGIC) or head.startswith(MATLAB73_PREFIX):
        return "hdf5"
    if len(head) >= HDF5_USERBLOCK + len(HDF5_MAGIC) and head[HDF5_USERBLOCK:].startswith(
        HDF5_MAGIC
    ):
        return "hdf5"
    if head.startswith(MATLAB5_PREFIX):
        return "matlab5"
    raise ValueError(f"Unrecognized .mat format: {path}")


def _as_str(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    arr = np.asarray(value)
    if arr.size == 0:
        return ""
    if arr.dtype.kind == "U":
        return "".join(arr.flatten().tolist())
    if arr.dtype.kind == "S":
        return b"".join(arr.flatten().tolist()).decode("utf-8", errors="replace")
    item = arr.reshape(-1)[0]
    if isinstance(item, str):
        return item
    if isinstance(item, bytes):
        return item.decode("utf-8", errors="replace")
    return str(item)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if hasattr(value, "_fieldnames"):
        return False
    arr = np.asarray(value)
    if arr.dtype != object or arr.size != 1:
        return False
    inner = arr.reshape(-1)[0]
    if inner is value:
        return False
    return _is_missing(inner)


def _word_structs(sentence: Any) -> list[Any]:
    if not hasattr(sentence, "word"):
        return []
    words = sentence.word
    if _is_missing(words):
        return []
    return [w for w in np.atleast_1d(words).flat if not _is_missing(w)]


def _fixation_arrays(word: Any) -> list[np.ndarray]:
    raw = getattr(word, "rawEEG", None)
    if _is_missing(raw):
        return []
    out: list[np.ndarray] = []
    for item in np.atleast_1d(raw).flat:
        if _is_missing(item):
            continue
        arr = np.asarray(item)
        if arr.size == 0 or arr.ndim < 2:
            continue
        out.append(arr)
    return out


def _fix_positions(word: Any) -> np.ndarray:
    pos = getattr(word, "fixPositions", None)
    if _is_missing(pos):
        return np.zeros((0,), dtype=np.float64)
    return np.asarray(pos).flatten()


def _n_fix(word: Any, n_raw: int) -> int:
    n_fix = getattr(word, "nFixations", None)
    if _is_missing(n_fix):
        return n_raw
    try:
        return int(np.asarray(n_fix).flatten()[0])
    except (TypeError, ValueError, IndexError):
        return n_raw


class H5SentenceData:
    """ZuCo 2.0 / HDF5 ``sentenceData`` group."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._file = h5py.File(self.path, "r")
        self.group = self._file["sentenceData"]

    @property
    def n_sentences(self) -> int:
        return int(self.group["content"].shape[0])

    def word_contents_for_sentence(self, sentence_index: int) -> list[str]:
        from import_dataset import load_matlab_string

        word_ref = self.group["word"][int(sentence_index)][0]
        word_objects = self._file[word_ref]
        return [
            load_matlab_string(self._file[word_obj[0]])
            for word_obj in word_objects["content"]
        ]

    def __enter__(self) -> H5SentenceData:
        return self

    def __exit__(self, *exc: object) -> None:
        self._file.close()


class ZuCo1SentenceData:
    """ZuCo 1.0 MATLAB v7 ``sentenceData`` (one subject file in memory)."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        payload = loadmat(self.path, squeeze_me=False, struct_as_record=False)
        raw = payload["sentenceData"]
        if raw.ndim == 2:
            self.sentences = [raw[0, i] for i in range(raw.shape[1])]
        else:
            self.sentences = list(np.atleast_1d(raw).flat)

    @property
    def n_sentences(self) -> int:
        return len(self.sentences)

    def word_level_for_sentence(self, sentence_index: int) -> tuple[str, dict]:
        sent = self.sentences[int(sentence_index)]
        text = _as_str(getattr(sent, "content", ""))
        words = _word_structs(sent)
        word_level: dict[int | str, dict] = {}
        fix_order: list[np.ndarray] = []
        if not words:
            word_level["word_reading_order"] = []
            return text, word_level

        for idx, word in enumerate(words):
            raw_eegs = _fixation_arrays(word)
            word_level[idx] = {
                "content": _as_str(getattr(word, "content", "")),
                "RAW_EEG": raw_eegs,
                "nFix": _n_fix(word, len(raw_eegs)),
            }
            fix_order.append(_fix_positions(word))

        word_level["word_reading_order"] = extract_word_order_from_fixations(fix_order)
        return text, word_level

    def word_contents_for_sentence(self, sentence_index: int) -> list[str]:
        sent = self.sentences[int(sentence_index)]
        return [_as_str(getattr(word, "content", "")) for word in _word_structs(sent)]

    def __enter__(self) -> ZuCo1SentenceData:
        return self

    def __exit__(self, *exc: object) -> None:
        self.sentences = []


def open_sentence_data(path: Path | str) -> H5SentenceData | ZuCo1SentenceData:
    kind = mat_format(path)
    if kind == "hdf5":
        return H5SentenceData(path)
    return ZuCo1SentenceData(path)


def sentence_count(sentence_data: Any) -> int:
    n = getattr(sentence_data, "n_sentences", None)
    if n is not None:
        return int(n)
    return int(sentence_data["content"].shape[0])


def h5_group(sentence_data: Any):
    group = getattr(sentence_data, "group", None)
    return group if group is not None else sentence_data
