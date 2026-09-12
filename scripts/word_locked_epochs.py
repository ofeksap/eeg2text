"""Word-locked ERP epochs from ZuCo fixation EEG (does not modify Stage-3 loaders).

Each token is one **first landing** on a word. Time is a concatenated reading-order
stream of fixation snippets (saccades are missing in ZuCo ``rawEEG``). The epoch is
``[-100, +600] ms`` at 500 Hz → ``L=350`` samples:

    indices 0:50   → −100..0 ms  (baseline; previous-fixation tail when present)
    indices 50:350 → 0..+600 ms  (sample 50 is first-landing onset)
    300–500 ms N400 lives at indices 200:250, often while the eyes are on the next word.

Baseline correction: subtract the per-channel mean of the **real** pre-onset samples.
Left/right pads stay zero. Words without enough post-onset EEG to cover +500 ms are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from import_dataset import EEG_SAMPLE_RATE_HZ, N_ELECTRODES, build_adjacency
from node_features import extract_bandpowers, prepare_eeg

PRE_MS = 100
POST_MS = 600
N400_END_MS = 500
MIN_BASELINE_MS = 20
MIN_SAMPLES_FEATURES = 16

PRE_SAMPLES = PRE_MS * EEG_SAMPLE_RATE_HZ // 1000  # 50
POST_SAMPLES = POST_MS * EEG_SAMPLE_RATE_HZ // 1000  # 300
EEG_LEN = PRE_SAMPLES + POST_SAMPLES  # 350
ONSET_INDEX = PRE_SAMPLES  # 50
MIN_POST_SAMPLES = N400_END_MS * EEG_SAMPLE_RATE_HZ // 1000  # 250
MIN_BASELINE_SAMPLES = MIN_BASELINE_MS * EEG_SAMPLE_RATE_HZ // 1000  # 10


@dataclass(frozen=True)
class ReadingFixation:
    word_index: int
    word_text: str
    fixation_in_word: int
    eeg: np.ndarray  # (n_electrodes, n_samples)


@dataclass(frozen=True)
class WordLockedEpoch:
    word_index: int
    word_text: str
    eeg: np.ndarray  # (n_electrodes, EEG_LEN)
    n_pre: int
    n_post: int
    baseline_corrected: bool


@dataclass(frozen=True)
class FirstPassSentence:
    """First-pass epochs (possibly several per word) plus per-word visit metadata.

    ``epochs`` are ordered by sentence ``word_index``, then first-pass time.
    Metadata arrays are length ``len(all_word_texts)`` (full sentence, including skips).
    """

    sentence_text: str
    all_word_texts: list[str]
    epochs: list[WordLockedEpoch]
    n_visits: np.ndarray
    n_first_pass: np.ndarray
    total_duration_ms: np.ndarray
    first_pass_duration_ms: np.ndarray
    revisited: np.ndarray


def ms_to_samples(duration_ms: float, sample_rate_hz: int = EEG_SAMPLE_RATE_HZ) -> int:
    return int(round(duration_ms * sample_rate_hz / 1000.0))


def load_word_level(sentence_data, sentence_index: int) -> tuple[str, dict]:
    """ZuCo word structs + reading order for one sentence."""
    word_level_fn = getattr(sentence_data, "word_level_for_sentence", None)
    if word_level_fn is not None:
        return word_level_fn(sentence_index)
    from import_dataset import extract_word_level_data, load_sentence_text

    sentence_text = load_sentence_text(sentence_data, sentence_index)
    word_ref = sentence_data["word"][sentence_index][0]
    word_level_data = extract_word_level_data(sentence_data.file, sentence_data.file[word_ref])
    return sentence_text, word_level_data


def all_word_texts_from_level(word_level_data: dict) -> list[str]:
    idxs = [k for k in word_level_data if isinstance(k, int)]
    if not idxs:
        return []
    n_words = max(idxs) + 1
    return [
        str(word_level_data[i]["content"]) if i in word_level_data else ""
        for i in range(n_words)
    ]


def fixation_duration_ms(eeg: np.ndarray, sample_rate_hz: int = EEG_SAMPLE_RATE_HZ) -> float:
    if eeg.ndim != 2 or eeg.shape[1] < 1:
        return 0.0
    return float(eeg.shape[1]) / float(sample_rate_hz) * 1000.0


def collect_reading_fixations_from_level(word_level_data: dict) -> list[ReadingFixation]:
    reading_order = word_level_data["word_reading_order"]
    fixation_counters: dict[int, int] = {}
    fixations: list[ReadingFixation] = []
    for word_index in reading_order:
        word = word_level_data[word_index]
        fixation_in_word = fixation_counters.get(word_index, 0)
        fixation_counters[word_index] = fixation_in_word + 1
        raw_eeg_fixations = word["RAW_EEG"]
        if not raw_eeg_fixations or fixation_in_word >= len(raw_eeg_fixations):
            continue
        eeg = prepare_eeg(raw_eeg_fixations[fixation_in_word])
        if eeg.ndim != 2 or eeg.shape[0] < 2 or eeg.shape[1] < 1:
            continue
        fixations.append(
            ReadingFixation(
                word_index=int(word_index),
                word_text=str(word["content"]),
                fixation_in_word=int(fixation_in_word),
                eeg=eeg[:N_ELECTRODES],
            )
        )
    return fixations


def collect_reading_fixations(sentence_data, sentence_index: int) -> tuple[str, list[ReadingFixation]]:
    """Fixation snippets in reading order (same path as Stage 3, no node CNN)."""
    sentence_text, word_level_data = load_word_level(sentence_data, sentence_index)
    return sentence_text, collect_reading_fixations_from_level(word_level_data)


def concatenate_reading_stream(
    fixations: list[ReadingFixation],
) -> tuple[np.ndarray, np.ndarray, list[ReadingFixation]]:
    """
    Returns:
        stream: (n_electrodes, T_total)
        starts: (n_kept,) start sample of each kept fixation in ``stream``
        kept: fixations that were concatenated (aligned with ``starts``)
    """
    chunks: list[np.ndarray] = []
    starts: list[int] = []
    kept: list[ReadingFixation] = []
    t = 0
    for fix in fixations:
        eeg = prepare_eeg(fix.eeg)[:N_ELECTRODES]
        if eeg.ndim != 2 or eeg.shape[1] < 1:
            continue
        starts.append(t)
        chunks.append(eeg.astype(np.float32, copy=False))
        kept.append(fix)
        t += int(eeg.shape[1])
    if not chunks:
        empty = np.zeros((N_ELECTRODES, 0), dtype=np.float32)
        return empty, np.zeros((0,), dtype=np.int32), []
    stream = np.concatenate(chunks, axis=1)
    return stream, np.asarray(starts, dtype=np.int32), kept


def first_landing_onsets(
    kept: list[ReadingFixation],
    starts: np.ndarray,
) -> dict[int, tuple[int, str]]:
    """word_index -> (onset sample in concatenated stream, word_text). First visit only."""
    onsets: dict[int, tuple[int, str]] = {}
    for fix, t0 in zip(kept, starts.tolist(), strict=True):
        if fix.word_index not in onsets:
            onsets[fix.word_index] = (int(t0), fix.word_text)
    return onsets


def label_first_pass_fixations(kept: list[ReadingFixation]) -> list[bool]:
    """True iff the fixation is first-pass (progressive landing + within-word refixations).

    First-pass for word ``w`` is the contiguous run that begins when ``w`` becomes
    the rightmost fixated word. Later returns, and landings that do not advance
    the rightmost index (skip then regress in), are not first-pass.
    """
    rightmost = -1
    active: int | None = None
    closed: set[int] = set()
    labels: list[bool] = []
    for fix in kept:
        word = int(fix.word_index)
        if word > rightmost:
            if active is not None:
                closed.add(active)
            active = word
            rightmost = word
            labels.append(True)
            continue
        if active is not None and word == active and word not in closed:
            labels.append(True)
            continue
        if active is not None and word != active:
            closed.add(active)
            active = None
        labels.append(False)
    return labels


def visit_metadata(
    kept: list[ReadingFixation],
    first_pass: list[bool],
    n_sentence_words: int,
) -> dict[str, np.ndarray]:
    """Per textual word position: visit counts and durations. Does not enter the net."""
    n_visits = np.zeros(n_sentence_words, dtype=np.int32)
    n_fp = np.zeros(n_sentence_words, dtype=np.int32)
    total_ms = np.zeros(n_sentence_words, dtype=np.float32)
    fp_ms = np.zeros(n_sentence_words, dtype=np.float32)
    revisited = np.zeros(n_sentence_words, dtype=np.int32)
    for fix, is_fp in zip(kept, first_pass, strict=True):
        word = int(fix.word_index)
        if word < 0 or word >= n_sentence_words:
            continue
        dur = fixation_duration_ms(fix.eeg)
        n_visits[word] += 1
        total_ms[word] += dur
        if is_fp:
            n_fp[word] += 1
            fp_ms[word] += dur
        else:
            revisited[word] = 1
    return {
        "n_visits": n_visits,
        "n_first_pass": n_fp,
        "total_duration_ms": total_ms,
        "first_pass_duration_ms": fp_ms,
        "revisited": revisited,
    }


def slice_word_epoch(
    stream: np.ndarray,
    t0: int,
    *,
    pre_samples: int = PRE_SAMPLES,
    post_samples: int = POST_SAMPLES,
    min_post_samples: int = MIN_POST_SAMPLES,
    min_baseline_samples: int = MIN_BASELINE_SAMPLES,
) -> tuple[np.ndarray, int, int, bool] | None:
    """
    Slice ``[-pre, +post]`` around onset ``t0`` on the concatenated stream.

    Returns:
        epoch (n_electrodes, pre+post), n_pre, n_post, baseline_corrected
        or None if the N400 window (+500 ms) is not covered.
    """
    n_electrodes, t_total = stream.shape
    if t0 < 0 or t0 >= t_total:
        return None

    n_pre = min(pre_samples, t0)
    n_post = min(post_samples, t_total - t0)
    if n_post < min_post_samples:
        return None

    length = pre_samples + post_samples
    onset = pre_samples
    epoch = np.zeros((n_electrodes, length), dtype=np.float32)
    if n_pre > 0:
        epoch[:, onset - n_pre : onset] = stream[:, t0 - n_pre : t0]
    epoch[:, onset : onset + n_post] = stream[:, t0 : t0 + n_post]

    baseline_corrected = False
    if n_pre >= min_baseline_samples:
        baseline = epoch[:, onset - n_pre : onset].mean(axis=1, keepdims=True)
        epoch[:, onset - n_pre : onset + n_post] -= baseline
        baseline_corrected = True

    return epoch, int(n_pre), int(n_post), baseline_corrected


def build_word_locked_epochs(
    sentence_data,
    sentence_index: int,
    *,
    min_words: int = 2,
) -> tuple[str, list[WordLockedEpoch]] | None:
    """One epoch per first-landed word, in sentence (word_index) order."""
    sentence_text, fixations = collect_reading_fixations(sentence_data, sentence_index)
    if not fixations:
        return None
    stream, starts, kept = concatenate_reading_stream(fixations)
    if stream.shape[1] == 0:
        return None
    onsets = first_landing_onsets(kept, starts)

    epochs: list[WordLockedEpoch] = []
    for word_index in sorted(onsets):
        t0, word_text = onsets[word_index]
        sliced = slice_word_epoch(stream, t0)
        if sliced is None:
            continue
        eeg, n_pre, n_post, baseline_corrected = sliced
        epochs.append(
            WordLockedEpoch(
                word_index=word_index,
                word_text=word_text,
                eeg=eeg,
                n_pre=n_pre,
                n_post=n_post,
                baseline_corrected=baseline_corrected,
            )
        )
    if len(epochs) < min_words:
        return None
    return sentence_text, epochs


def build_first_pass_epochs(
    sentence_data,
    sentence_index: int,
    *,
    min_words: int = 2,
) -> FirstPassSentence | None:
    """First-pass epochs per word, in sentence ``word_index`` order.

    Several epochs may share a word_index (within-word first-pass refixations).
    Regressions are counted in metadata only.
    """
    sentence_text, word_level_data = load_word_level(sentence_data, sentence_index)
    all_word_texts = all_word_texts_from_level(word_level_data)
    n_sentence_words = len(all_word_texts)
    fixations = collect_reading_fixations_from_level(word_level_data)
    if not fixations:
        return None
    stream, starts, kept = concatenate_reading_stream(fixations)
    if stream.shape[1] == 0 or not kept:
        return None
    first_pass = label_first_pass_fixations(kept)
    meta = visit_metadata(kept, first_pass, n_sentence_words)

    fp_epochs: list[WordLockedEpoch] = []
    for fix, t0, is_fp in zip(kept, starts.tolist(), first_pass, strict=True):
        if not is_fp:
            continue
        sliced = slice_word_epoch(stream, int(t0))
        if sliced is None:
            continue
        eeg, n_pre, n_post, baseline_corrected = sliced
        fp_epochs.append(
            WordLockedEpoch(
                word_index=int(fix.word_index),
                word_text=str(fix.word_text),
                eeg=eeg,
                n_pre=n_pre,
                n_post=n_post,
                baseline_corrected=baseline_corrected,
            )
        )
    fp_epochs.sort(key=lambda ep: (ep.word_index, ))
    n_unique = len({ep.word_index for ep in fp_epochs})
    if n_unique < min_words:
        return None
    return FirstPassSentence(
        sentence_text=sentence_text,
        all_word_texts=all_word_texts,
        epochs=fp_epochs,
        n_visits=meta["n_visits"],
        n_first_pass=meta["n_first_pass"],
        total_duration_ms=meta["total_duration_ms"],
        first_pass_duration_ms=meta["first_pass_duration_ms"],
        revisited=meta["revisited"],
    )


def epoch_feature_window(epoch: WordLockedEpoch) -> np.ndarray:
    """Valid (non-padded) samples for bandpowers / adjacency."""
    onset = ONSET_INDEX
    start = onset - epoch.n_pre
    stop = onset + epoch.n_post
    return epoch.eeg[:, start:stop]


def _synthetic_self_check() -> None:
    rng = np.random.default_rng(0)
    # Three 200-sample fixations on words 0,1,2. Stream length 600.
    fixations = [
        ReadingFixation(0, "a", 0, rng.normal(size=(N_ELECTRODES, 200)).astype(np.float32)),
        ReadingFixation(1, "b", 0, rng.normal(size=(N_ELECTRODES, 200)).astype(np.float32)),
        ReadingFixation(2, "c", 0, rng.normal(size=(N_ELECTRODES, 200)).astype(np.float32)),
    ]
    stream, starts, kept = concatenate_reading_stream(fixations)
    assert stream.shape == (N_ELECTRODES, 600), stream.shape
    assert list(starts) == [0, 200, 400]
    assert [f.word_index for f in kept] == [0, 1, 2]

    onsets = first_landing_onsets(kept, starts)
    assert onsets[0][0] == 0 and onsets[1][0] == 200 and onsets[2][0] == 400

    w0 = slice_word_epoch(stream, 0)
    assert w0 is not None
    eeg0, n_pre0, n_post0, bc0 = w0
    assert eeg0.shape == (N_ELECTRODES, EEG_LEN)
    assert n_pre0 == 0 and n_post0 == POST_SAMPLES and bc0 is False
    assert float(np.max(np.abs(eeg0[:, :ONSET_INDEX]))) == 0.0

    w1 = slice_word_epoch(stream, 200)
    assert w1 is not None
    eeg1, n_pre1, n_post1, bc1 = w1
    assert n_pre1 == PRE_SAMPLES and n_post1 == POST_SAMPLES and bc1 is True
    # Baseline mean of real pre-onset samples should be ~0 after correction.
    assert float(np.max(np.abs(eeg1[:, :PRE_SAMPLES].mean(axis=1)))) < 1e-5

    w2 = slice_word_epoch(stream, 400)
    assert w2 is None, "last word must drop: +500 ms not covered"

    # Refixation: second visit to word 0 must not move onset.
    fix_refix = fixations + [
        ReadingFixation(0, "a", 1, rng.normal(size=(N_ELECTRODES, 80)).astype(np.float32)),
    ]
    stream_r, starts_r, kept_r = concatenate_reading_stream(fix_refix)
    onsets_r = first_landing_onsets(kept_r, starts_r)
    assert onsets_r[0][0] == 0
    assert stream_r.shape[1] == 680

    # First-pass: progressive 0,1,1,2 plus a later regression to 0.
    # Word 1 has a within-word refixation; word 0's second visit is not first-pass.
    labels_refix = label_first_pass_fixations(kept_r)
    assert labels_refix == [True, True, True, False], labels_refix

    skip_then_regress = [
        ReadingFixation(0, "a", 0, rng.normal(size=(N_ELECTRODES, 80)).astype(np.float32)),
        ReadingFixation(2, "c", 0, rng.normal(size=(N_ELECTRODES, 80)).astype(np.float32)),
        ReadingFixation(1, "b", 0, rng.normal(size=(N_ELECTRODES, 80)).astype(np.float32)),
    ]
    skip_labels = label_first_pass_fixations(skip_then_regress)
    assert skip_labels == [True, True, False], skip_labels
    skip_meta = visit_metadata(skip_then_regress, skip_labels, n_sentence_words=3)
    assert list(skip_meta["n_visits"]) == [1, 1, 1]
    assert list(skip_meta["n_first_pass"]) == [1, 0, 1]
    assert list(skip_meta["revisited"]) == [0, 1, 0]

    regress_after_leave = [
        ReadingFixation(0, "a", 0, rng.normal(size=(N_ELECTRODES, 80)).astype(np.float32)),
        ReadingFixation(1, "b", 0, rng.normal(size=(N_ELECTRODES, 80)).astype(np.float32)),
        ReadingFixation(1, "b", 1, rng.normal(size=(N_ELECTRODES, 80)).astype(np.float32)),
        ReadingFixation(2, "c", 0, rng.normal(size=(N_ELECTRODES, 80)).astype(np.float32)),
        ReadingFixation(1, "b", 2, rng.normal(size=(N_ELECTRODES, 80)).astype(np.float32)),
    ]
    leave_labels = label_first_pass_fixations(regress_after_leave)
    assert leave_labels == [True, True, True, True, False], leave_labels
    leave_meta = visit_metadata(regress_after_leave, leave_labels, n_sentence_words=3)
    assert int(leave_meta["n_first_pass"][1]) == 2
    assert int(leave_meta["n_visits"][1]) == 3
    assert int(leave_meta["revisited"][1]) == 1

    assert ms_to_samples(700) == EEG_LEN
    assert ms_to_samples(512) == 256
    print("word_locked_epochs self-check passed")


if __name__ == "__main__":
    _synthetic_self_check()
