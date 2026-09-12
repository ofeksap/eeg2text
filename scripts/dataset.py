"""Dataset and batching for ZuCo EEG-text retrieval training (V2 multi-subject)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from import_dataset import build_fixation_graph_sequence
from node_features import NodeFeatureExtractor

MAT_GLOB = "resultsY*_NR.mat"
MAT_GLOB_ANY_NR = "results*_NR.mat"
SUBJECT_ID_RE = re.compile(r"^results([A-Z]+)_NR$", re.IGNORECASE)


@dataclass(frozen=True)
class SampleKey:
    subject_id: str
    sentence_index: int


@dataclass(frozen=True)
class RetrievalSample:
    subject_id: str
    sentence_index: int
    sentence_text: str
    node_features: np.ndarray  # (T, n_electrodes, n_features)
    adjacency: np.ndarray  # (T, n_electrodes, n_electrodes)
    length: int


@dataclass(frozen=True)
class RetrievalBatch:
    node_features: torch.Tensor  # (B, T_max, n_electrodes, n_features)
    adjacency: torch.Tensor  # (B, T_max, n_electrodes, n_electrodes)
    lengths: torch.Tensor  # (B,)
    texts: list[str]
    sentence_indices: list[int]
    subject_ids: list[str]
    key_padding_mask: torch.Tensor  # (B, T_max), True for padded positions
    # Stage-3 raw frontend (optional; None for legacy feature caches)
    eeg: torch.Tensor | None = None  # (B, T_max, n_electrodes, L)
    bandpowers: torch.Tensor | None = None  # (B, T_max, n_electrodes, 4)


@dataclass(frozen=True)
class RawRetrievalSample:
    """Stage-3 sample: raw EEG windows + bandpowers + adjacency."""

    subject_id: str
    sentence_index: int
    sentence_text: str
    eeg: np.ndarray  # (T, n_electrodes, L)
    bandpowers: np.ndarray  # (T, n_electrodes, 4)
    adjacency: np.ndarray  # (T, n_electrodes, n_electrodes)
    length: int
    eeg_lengths: np.ndarray | None = None  # (T,)


def parse_subject_id(mat_path: Path | str) -> str:
    """Parse subject id from a ZuCo NR filename (e.g. resultsYAK_NR.mat → YAK)."""
    stem = Path(mat_path).stem
    match = SUBJECT_ID_RE.match(stem)
    if match:
        return match.group(1).upper()
    raise ValueError(f"Cannot parse subject_id from filename: {Path(mat_path).name}")


def discover_mat_files(
    mat_dir: Path | str | None = None,
    mat_paths: list[Path | str] | None = None,
    mat_path: Path | str | None = None,
    max_subjects: int | None = None,
    mat_glob: str | None = None,
) -> list[Path]:
    """Resolve subject .mat paths from a directory, explicit list, or single file."""
    paths: list[Path] = []

    if mat_paths:
        paths.extend(Path(p) for p in mat_paths)
    if mat_path is not None:
        paths.append(Path(mat_path))
    if mat_dir is not None:
        mat_dir = Path(mat_dir)
        glob_pat = mat_glob or MAT_GLOB
        if mat_glob is None and any(mat_dir.glob("resultsZ*_NR.mat")):
            glob_pat = MAT_GLOB_ANY_NR
        paths.extend(sorted(mat_dir.glob(glob_pat)))

    # Deduplicate while preserving order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        if not path.exists():
            raise FileNotFoundError(f"ZuCo .mat file not found: {path}")
        seen.add(resolved)
        unique.append(path)

    if not unique:
        raise FileNotFoundError(
            "No ZuCo NR .mat files found. Pass --mat-dir, --mat-path, or mat_paths."
        )

    unique.sort(key=lambda p: parse_subject_id(p))
    if max_subjects is not None:
        unique = unique[:max_subjects]
    return unique


def cache_file_path(cache_dir: Path, subject_id: str, sentence_index: int) -> Path:
    return cache_dir / f"{subject_id}_{sentence_index:04d}.npz"


def _npz_str(value: np.ndarray | str) -> str:
    if isinstance(value, np.ndarray):
        return str(value.item())
    return str(value)


def load_cached_sample(cache_path: Path) -> RetrievalSample | None:
    if not cache_path.exists():
        return None
    payload = np.load(cache_path, allow_pickle=False)
    return RetrievalSample(
        subject_id=_npz_str(payload["subject_id"]),
        sentence_index=int(payload["sentence_index"]),
        sentence_text=_npz_str(payload["sentence_text"]),
        node_features=payload["node_features"].astype(np.float32),
        adjacency=payload["adjacency"].astype(np.float32),
        length=int(payload["length"]),
    )


def save_cached_sample(cache_path: Path, sample: RetrievalSample) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        subject_id=np.asarray(sample.subject_id),
        sentence_index=np.int32(sample.sentence_index),
        sentence_text=np.asarray(sample.sentence_text),
        node_features=sample.node_features.astype(np.float32),
        adjacency=sample.adjacency.astype(np.float32),
        length=np.int32(sample.length),
    )


def split_sentence_indices(
    sentence_indices: list[int],
    val_fraction: float = 0.2,
    test_fraction: float = 0.0,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Random train/val/test split over sentence indices."""
    rng = np.random.default_rng(seed)
    indices = np.array(sentence_indices, dtype=np.int64)
    rng.shuffle(indices)

    if len(indices) < 2:
        raise ValueError("Need at least 2 sentences for a train/val split.")

    test_count = max(0, int(round(len(indices) * test_fraction)))
    val_count = max(1, int(round(len(indices) * val_fraction)))
    if test_count + val_count >= len(indices):
        test_count = max(0, min(test_count, len(indices) - 2))
        val_count = min(val_count, len(indices) - test_count - 1)
        val_count = max(1, val_count)

    test_indices = sorted(indices[:test_count].tolist())
    val_indices = sorted(indices[test_count : test_count + val_count].tolist())
    train_indices = sorted(indices[test_count + val_count :].tolist())
    return train_indices, val_indices, test_indices


def split_sample_keys(
    sample_keys: list[SampleKey],
    split: str = "within_subject",
    val_fraction: float = 0.2,
    test_fraction: float = 0.0,
    seed: int = 42,
    held_out_subject: str | None = None,
) -> tuple[list[SampleKey], list[SampleKey], list[SampleKey]]:
    """
    Split (subject, sentence) keys into train / val / test.

    Modes:
      - within_subject: same sentence_index split applied to every subject
      - mixed_subject: random split over all pairs
      - loso: held-out subject → test; remaining subjects split into train/val
      - held_out_subjects: split subjects (not sentences); every split keeps
        the same sentence_index / word positions
    """
    if not sample_keys:
        raise ValueError("Cannot split an empty sample key list.")

    split = split.lower()
    if split == "within_subject":
        unique_sentences = sorted({key.sentence_index for key in sample_keys})
        train_sents, val_sents, test_sents = split_sentence_indices(
            unique_sentences,
            val_fraction=val_fraction,
            test_fraction=test_fraction,
            seed=seed,
        )
        train_set, val_set, test_set = set(train_sents), set(val_sents), set(test_sents)
        train_keys = [k for k in sample_keys if k.sentence_index in train_set]
        val_keys = [k for k in sample_keys if k.sentence_index in val_set]
        test_keys = [k for k in sample_keys if k.sentence_index in test_set]
        return train_keys, val_keys, test_keys

    if split == "mixed_subject":
        rng = np.random.default_rng(seed)
        order = np.arange(len(sample_keys))
        rng.shuffle(order)
        shuffled = [sample_keys[i] for i in order.tolist()]

        test_count = max(0, int(round(len(shuffled) * test_fraction)))
        val_count = max(1, int(round(len(shuffled) * val_fraction)))
        if test_count + val_count >= len(shuffled):
            test_count = max(0, min(test_count, len(shuffled) - 2))
            val_count = min(val_count, len(shuffled) - test_count - 1)
            val_count = max(1, val_count)

        test_keys = shuffled[:test_count]
        val_keys = shuffled[test_count : test_count + val_count]
        train_keys = shuffled[test_count + val_count :]
        return train_keys, val_keys, test_keys

    if split == "loso":
        if not held_out_subject:
            raise ValueError("LOSO split requires held_out_subject.")
        held_out = held_out_subject.upper()
        test_keys = [k for k in sample_keys if k.subject_id == held_out]
        remaining = [k for k in sample_keys if k.subject_id != held_out]
        if not test_keys:
            raise ValueError(f"Held-out subject {held_out} has no samples.")
        if not remaining:
            raise ValueError("LOSO train set is empty after removing held-out subject.")

        # Val from remaining subjects (mixed over pairs); no nested test.
        train_keys, val_keys, _ = split_sample_keys(
            remaining,
            split="mixed_subject",
            val_fraction=val_fraction,
            test_fraction=0.0,
            seed=seed,
        )
        return train_keys, val_keys, test_keys

    if split == "held_out_subjects":
        rng = np.random.default_rng(seed)
        subjects = np.array(sorted({key.subject_id for key in sample_keys}))
        if len(subjects) < 3:
            raise ValueError(
                "held_out_subjects needs at least 3 subjects for train/val/test."
            )
        rng.shuffle(subjects)
        test_count = max(0, int(round(len(subjects) * test_fraction)))
        val_count = max(1, int(round(len(subjects) * val_fraction)))
        if test_count + val_count >= len(subjects):
            test_count = max(0, min(test_count, len(subjects) - 2))
            val_count = min(val_count, len(subjects) - test_count - 1)
            val_count = max(1, val_count)
        test_set = set(subjects[:test_count].tolist())
        val_set = set(subjects[test_count : test_count + val_count].tolist())
        train_set = set(subjects[test_count + val_count :].tolist())
        train_keys = [k for k in sample_keys if k.subject_id in train_set]
        val_keys = [k for k in sample_keys if k.subject_id in val_set]
        test_keys = [k for k in sample_keys if k.subject_id in test_set]
        if not train_keys:
            raise ValueError("held_out_subjects produced an empty train set.")
        return train_keys, val_keys, test_keys

    raise ValueError(
        f"Unknown split mode {split!r}. "
        "Expected one of: within_subject, mixed_subject, loso, held_out_subjects."
    )


def _extract_sample_from_mat(
    sentence_data: h5py.Group,
    subject_id: str,
    sentence_index: int,
    feature_extractor: NodeFeatureExtractor,
    min_fixations: int,
) -> RetrievalSample | None:
    try:
        sequence = build_fixation_graph_sequence(
            sentence_data,
            sentence_index,
            node_feature_extractor=feature_extractor,
        )
    except (AttributeError, KeyError, OSError, ValueError):
        return None

    if len(sequence.graphs) < min_fixations:
        return None

    node_features = np.stack(
        [graph.node_features for graph in sequence.graphs],
        axis=0,
    ).astype(np.float32)
    adjacency = np.stack(
        [graph.adjacency for graph in sequence.graphs],
        axis=0,
    ).astype(np.float32)

    return RetrievalSample(
        subject_id=subject_id,
        sentence_index=sentence_index,
        sentence_text=sequence.sentence_text,
        node_features=node_features,
        adjacency=adjacency,
        length=len(sequence.graphs),
    )


class MultiSubjectZuCoDataset(Dataset):
    """
    Fixation graph sequences across one or more ZuCo 2.0 NR subject files.

    Each example is a (subject_id, sentence_index) pair. Optional disk cache stores
    precomputed (node_features, adjacency) arrays to avoid rebuilding every run.
    """

    def __init__(
        self,
        mat_paths: list[Path | str] | None = None,
        mat_dir: Path | str | None = None,
        mat_path: Path | str | None = None,
        sample_keys: list[SampleKey] | None = None,
        min_fixations: int = 2,
        max_subjects: int | None = None,
        max_sentences_per_subject: int | None = None,
        cache_dir: Path | str | None = None,
        write_cache: bool = True,
        device: torch.device | str = "cpu",
        samples: list[RetrievalSample] | None = None,
    ):
        self.min_fixations = min_fixations
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.write_cache = write_cache
        self.samples: list[RetrievalSample] = []

        if samples is not None:
            self.samples = list(samples)
            self.mat_paths = discover_mat_files(
                mat_dir=mat_dir,
                mat_paths=mat_paths,
                mat_path=mat_path,
                max_subjects=max_subjects,
            ) if (mat_dir or mat_paths or mat_path) else []
            if not self.samples:
                raise RuntimeError("No samples provided to MultiSubjectZuCoDataset.")
            return

        self.mat_paths = discover_mat_files(
            mat_dir=mat_dir,
            mat_paths=mat_paths,
            mat_path=mat_path,
            max_subjects=max_subjects,
        )
        feature_extractor = NodeFeatureExtractor(device=device)

        allowed_keys: set[SampleKey] | None = None
        if sample_keys is not None:
            allowed_keys = set(sample_keys)

        for path in self.mat_paths:
            subject_id = parse_subject_id(path)
            with h5py.File(path, "r") as mat_file:
                sentence_data = mat_file["sentenceData"]
                n_sentences = int(sentence_data["content"].shape[0])

                if allowed_keys is not None:
                    sentence_indices = sorted(
                        key.sentence_index
                        for key in allowed_keys
                        if key.subject_id == subject_id
                        and 0 <= key.sentence_index < n_sentences
                    )
                else:
                    sentence_indices = list(range(n_sentences))

                n_kept_for_subject = 0
                for sentence_index in sentence_indices:
                    if (
                        max_sentences_per_subject is not None
                        and n_kept_for_subject >= max_sentences_per_subject
                    ):
                        break

                    sample: RetrievalSample | None = None
                    if self.cache_dir is not None:
                        cache_path = cache_file_path(
                            self.cache_dir, subject_id, sentence_index
                        )
                        sample = load_cached_sample(cache_path)
                        if sample is not None and sample.length < self.min_fixations:
                            sample = None

                    if sample is None:
                        sample = _extract_sample_from_mat(
                            sentence_data,
                            subject_id,
                            sentence_index,
                            feature_extractor,
                            self.min_fixations,
                        )
                        if (
                            sample is not None
                            and self.cache_dir is not None
                            and self.write_cache
                        ):
                            save_cached_sample(
                                cache_file_path(
                                    self.cache_dir, subject_id, sentence_index
                                ),
                                sample,
                            )

                    if sample is None:
                        continue
                    self.samples.append(sample)
                    n_kept_for_subject += 1

        if not self.samples:
            raise RuntimeError(
                f"No valid sentences found in {len(self.mat_paths)} subject file(s) "
                f"(min_fixations={self.min_fixations})."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> RetrievalSample:
        return self.samples[index]

    @property
    def feature_dim(self) -> int:
        return int(self.samples[0].node_features.shape[-1])

    @property
    def n_electrodes(self) -> int:
        return int(self.samples[0].node_features.shape[1])

    @property
    def subject_ids(self) -> list[str]:
        return sorted({sample.subject_id for sample in self.samples})

    def sample_keys(self) -> list[SampleKey]:
        return [
            SampleKey(sample.subject_id, sample.sentence_index)
            for sample in self.samples
        ]

    def filter_by_keys(self, keys: list[SampleKey]) -> MultiSubjectZuCoDataset:
        """Return a lightweight view containing only the requested keys."""
        key_set = set(keys)
        filtered = [
            sample
            for sample in self.samples
            if SampleKey(sample.subject_id, sample.sentence_index) in key_set
        ]
        if not filtered:
            raise RuntimeError("Filtered dataset is empty.")
        return MultiSubjectZuCoDataset(
            samples=filtered,
            mat_paths=self.mat_paths,
            min_fixations=self.min_fixations,
            cache_dir=self.cache_dir,
            write_cache=False,
        )

    def filter_by_subject(self, subject_id: str) -> MultiSubjectZuCoDataset:
        subject_id = subject_id.upper()
        filtered = [s for s in self.samples if s.subject_id == subject_id]
        if not filtered:
            raise RuntimeError(f"No samples for subject {subject_id}.")
        return MultiSubjectZuCoDataset(
            samples=filtered,
            mat_paths=self.mat_paths,
            min_fixations=self.min_fixations,
            cache_dir=self.cache_dir,
            write_cache=False,
        )


class ZuCoRetrievalDataset(MultiSubjectZuCoDataset):
    """Backward-compatible single-subject wrapper around MultiSubjectZuCoDataset."""

    def __init__(
        self,
        mat_path: Path | str,
        sentence_indices: list[int] | None = None,
        min_fixations: int = 2,
        max_sentences: int | None = None,
        device: torch.device | str = "cpu",
        cache_dir: Path | str | None = None,
        write_cache: bool = True,
    ):
        subject_id = parse_subject_id(mat_path)
        sample_keys = None
        if sentence_indices is not None:
            sample_keys = [
                SampleKey(subject_id=subject_id, sentence_index=idx)
                for idx in sentence_indices
            ]

        super().__init__(
            mat_path=mat_path,
            sample_keys=sample_keys,
            min_fixations=min_fixations,
            max_sentences_per_subject=max_sentences,
            cache_dir=cache_dir,
            write_cache=write_cache,
            device=device,
        )


def collate_fixation_batch(samples: list[RetrievalSample]) -> RetrievalBatch:
    """Pad variable-length fixation sequences within a batch."""
    batch_size = len(samples)
    lengths = torch.tensor([sample.length for sample in samples], dtype=torch.long)
    t_max = int(lengths.max().item())
    n_electrodes = samples[0].node_features.shape[1]
    n_features = samples[0].node_features.shape[2]

    node_features = torch.zeros(batch_size, t_max, n_electrodes, n_features, dtype=torch.float32)
    adjacency = torch.zeros(batch_size, t_max, n_electrodes, n_electrodes, dtype=torch.float32)
    key_padding_mask = torch.ones(batch_size, t_max, dtype=torch.bool)

    for batch_idx, sample in enumerate(samples):
        seq_len = sample.length
        node_features[batch_idx, :seq_len] = torch.from_numpy(sample.node_features)
        adjacency[batch_idx, :seq_len] = torch.from_numpy(sample.adjacency)
        key_padding_mask[batch_idx, :seq_len] = False

    return RetrievalBatch(
        node_features=node_features,
        adjacency=adjacency,
        lengths=lengths,
        texts=[sample.sentence_text for sample in samples],
        sentence_indices=[sample.sentence_index for sample in samples],
        subject_ids=[sample.subject_id for sample in samples],
        key_padding_mask=key_padding_mask,
    )


def build_train_val_datasets(
    mat_path: Path | str | None = None,
    mat_dir: Path | str | None = None,
    mat_paths: list[Path | str] | None = None,
    val_fraction: float = 0.2,
    test_fraction: float = 0.0,
    split: str = "within_subject",
    split_seed: int = 42,
    held_out_subject: str | None = None,
    min_fixations: int = 2,
    max_subjects: int | None = None,
    max_sentences: int | None = None,
    max_sentences_per_subject: int | None = None,
    cache_dir: Path | str | None = None,
    write_cache: bool = True,
    device: torch.device | str = "cpu",
) -> tuple[MultiSubjectZuCoDataset, MultiSubjectZuCoDataset, MultiSubjectZuCoDataset | None]:
    """
    Build train / val / optional test datasets for the requested split mode.

    ``max_sentences`` is kept as an alias of ``max_sentences_per_subject``.
    """
    if max_sentences_per_subject is None:
        max_sentences_per_subject = max_sentences

    full_dataset = MultiSubjectZuCoDataset(
        mat_paths=mat_paths,
        mat_dir=mat_dir,
        mat_path=mat_path,
        min_fixations=min_fixations,
        max_subjects=max_subjects,
        max_sentences_per_subject=max_sentences_per_subject,
        cache_dir=cache_dir,
        write_cache=write_cache,
        device=device,
    )

    train_keys, val_keys, test_keys = split_sample_keys(
        full_dataset.sample_keys(),
        split=split,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=split_seed,
        held_out_subject=held_out_subject,
    )

    train_dataset = full_dataset.filter_by_keys(train_keys)
    val_dataset = full_dataset.filter_by_keys(val_keys)
    test_dataset = full_dataset.filter_by_keys(test_keys) if test_keys else None
    return train_dataset, val_dataset, test_dataset


def _npz_str_safe(value: np.ndarray | str) -> str:
    if isinstance(value, np.ndarray):
        return str(value.item())
    return str(value)


def load_cached_raw_sample(cache_path: Path) -> RawRetrievalSample | None:
    if not cache_path.exists():
        return None
    payload = np.load(cache_path, allow_pickle=False)
    if "eeg" not in payload or "bandpowers" not in payload:
        return None
    eeg_lengths = None
    if "eeg_lengths" in payload:
        eeg_lengths = payload["eeg_lengths"].astype(np.int32)
    return RawRetrievalSample(
        subject_id=_npz_str_safe(payload["subject_id"]),
        sentence_index=int(payload["sentence_index"]),
        sentence_text=_npz_str_safe(payload["sentence_text"]),
        eeg=payload["eeg"].astype(np.float32),
        bandpowers=payload["bandpowers"].astype(np.float32),
        adjacency=payload["adjacency"].astype(np.float32),
        length=int(payload["length"]),
        eeg_lengths=eeg_lengths,
    )


def fit_subject_bandpower_stats(
    samples: list[RawRetrievalSample],
    eps: float = 1e-8,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Per-subject mean/std over bandpower feature dim (shape (4,)).

    Aggregates across all fixations and electrodes for train samples of that subject.
    """
    by_subject: dict[str, list[np.ndarray]] = {}
    for sample in samples:
        # (T, E, 4) -> (-1, 4)
        flat = sample.bandpowers.reshape(-1, sample.bandpowers.shape[-1])
        by_subject.setdefault(sample.subject_id, []).append(flat)

    stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for subject_id, chunks in by_subject.items():
        stacked = np.concatenate(chunks, axis=0)
        mean = stacked.mean(axis=0).astype(np.float32)
        std = stacked.std(axis=0).astype(np.float32)
        std = np.maximum(std, eps)
        stats[subject_id] = (mean, std)
    return stats


def apply_bandpower_zscore(
    sample: RawRetrievalSample,
    stats: dict[str, tuple[np.ndarray, np.ndarray]],
) -> RawRetrievalSample:
    if sample.subject_id not in stats:
        return sample
    mean, std = stats[sample.subject_id]
    z_bands = (sample.bandpowers - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)
    return RawRetrievalSample(
        subject_id=sample.subject_id,
        sentence_index=sample.sentence_index,
        sentence_text=sample.sentence_text,
        eeg=sample.eeg,
        bandpowers=z_bands.astype(np.float32),
        adjacency=sample.adjacency,
        length=sample.length,
        eeg_lengths=sample.eeg_lengths,
    )


class MultiSubjectRawZuCoDataset(Dataset):
    """Stage-3 dataset loading raw EEG caches (eeg + bandpowers + adjacency)."""

    def __init__(
        self,
        cache_dir: Path | str,
        mat_dir: Path | str | None = None,
        mat_path: Path | str | None = None,
        mat_paths: list[Path | str] | None = None,
        sample_keys: list[SampleKey] | None = None,
        min_fixations: int = 2,
        max_subjects: int | None = None,
        max_sentences_per_subject: int | None = None,
        samples: list[RawRetrievalSample] | None = None,
        bandpower_stats: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        apply_zscore: bool = False,
    ):
        self.cache_dir = Path(cache_dir)
        self.min_fixations = min_fixations
        self.bandpower_stats = bandpower_stats
        self.apply_zscore = apply_zscore
        self.samples: list[RawRetrievalSample] = []

        if samples is not None:
            self.samples = list(samples)
            self.mat_paths = (
                discover_mat_files(
                    mat_dir=mat_dir,
                    mat_paths=mat_paths,
                    mat_path=mat_path,
                    max_subjects=max_subjects,
                )
                if (mat_dir or mat_paths or mat_path)
                else []
            )
            if not self.samples:
                raise RuntimeError("No samples provided to MultiSubjectRawZuCoDataset.")
            return

        self.mat_paths = discover_mat_files(
            mat_dir=mat_dir,
            mat_paths=mat_paths,
            mat_path=mat_path,
            max_subjects=max_subjects,
        )

        allowed_keys: set[SampleKey] | None = set(sample_keys) if sample_keys else None
        cache_files = sorted(self.cache_dir.glob("*.npz"))
        if not cache_files:
            raise FileNotFoundError(f"No .npz files in raw cache dir: {self.cache_dir}")

        # Restrict to discovered subjects when mat paths are known.
        allowed_subjects = {parse_subject_id(p) for p in self.mat_paths} if self.mat_paths else None

        n_kept_by_subject: dict[str, int] = {}
        for cache_path in cache_files:
            sample = load_cached_raw_sample(cache_path)
            if sample is None or sample.length < self.min_fixations:
                continue
            if allowed_subjects is not None and sample.subject_id not in allowed_subjects:
                continue
            key = SampleKey(sample.subject_id, sample.sentence_index)
            if allowed_keys is not None and key not in allowed_keys:
                continue
            kept = n_kept_by_subject.get(sample.subject_id, 0)
            if (
                max_sentences_per_subject is not None
                and kept >= max_sentences_per_subject
            ):
                continue
            self.samples.append(sample)
            n_kept_by_subject[sample.subject_id] = kept + 1

        if not self.samples:
            raise RuntimeError(
                f"No valid raw samples in {self.cache_dir} "
                f"(min_fixations={self.min_fixations})."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> RawRetrievalSample:
        sample = self.samples[index]
        if self.apply_zscore and self.bandpower_stats is not None:
            return apply_bandpower_zscore(sample, self.bandpower_stats)
        return sample

    @property
    def feature_dim(self) -> int:
        # Stage-3 GAT input = bandpowers (4) + CNN (32).
        return int(self.samples[0].bandpowers.shape[-1] + 32)

    @property
    def eeg_len(self) -> int:
        return int(self.samples[0].eeg.shape[-1])

    @property
    def n_electrodes(self) -> int:
        return int(self.samples[0].eeg.shape[1])

    @property
    def subject_ids(self) -> list[str]:
        return sorted({sample.subject_id for sample in self.samples})

    def sample_keys(self) -> list[SampleKey]:
        return [
            SampleKey(sample.subject_id, sample.sentence_index)
            for sample in self.samples
        ]

    def filter_by_keys(self, keys: list[SampleKey]) -> MultiSubjectRawZuCoDataset:
        key_set = set(keys)
        filtered = [
            sample
            for sample in self.samples
            if SampleKey(sample.subject_id, sample.sentence_index) in key_set
        ]
        if not filtered:
            raise RuntimeError("Filtered raw dataset is empty.")
        return MultiSubjectRawZuCoDataset(
            cache_dir=self.cache_dir,
            samples=filtered,
            mat_paths=self.mat_paths,
            min_fixations=self.min_fixations,
            bandpower_stats=self.bandpower_stats,
            apply_zscore=self.apply_zscore,
        )

    def filter_by_subject(self, subject_id: str) -> MultiSubjectRawZuCoDataset:
        subject_id = subject_id.upper()
        filtered = [s for s in self.samples if s.subject_id == subject_id]
        if not filtered:
            raise RuntimeError(f"No raw samples for subject {subject_id}.")
        return MultiSubjectRawZuCoDataset(
            cache_dir=self.cache_dir,
            samples=filtered,
            mat_paths=self.mat_paths,
            min_fixations=self.min_fixations,
            bandpower_stats=self.bandpower_stats,
            apply_zscore=self.apply_zscore,
        )


def collate_raw_fixation_batch(samples: list[RawRetrievalSample]) -> RetrievalBatch:
    """Pad variable-length raw EEG / bandpower / adjacency sequences."""
    batch_size = len(samples)
    lengths = torch.tensor([sample.length for sample in samples], dtype=torch.long)
    t_max = int(lengths.max().item())
    n_electrodes = samples[0].eeg.shape[1]
    eeg_len = samples[0].eeg.shape[2]
    n_bands = samples[0].bandpowers.shape[2]

    eeg = torch.zeros(batch_size, t_max, n_electrodes, eeg_len, dtype=torch.float32)
    bandpowers = torch.zeros(batch_size, t_max, n_electrodes, n_bands, dtype=torch.float32)
    adjacency = torch.zeros(batch_size, t_max, n_electrodes, n_electrodes, dtype=torch.float32)
    # Placeholder node_features unused when CNN frontend is on; keep shape for API compat.
    node_features = torch.zeros(batch_size, t_max, n_electrodes, n_bands + 32, dtype=torch.float32)
    key_padding_mask = torch.ones(batch_size, t_max, dtype=torch.bool)

    for batch_idx, sample in enumerate(samples):
        seq_len = sample.length
        eeg[batch_idx, :seq_len] = torch.from_numpy(sample.eeg)
        bandpowers[batch_idx, :seq_len] = torch.from_numpy(sample.bandpowers)
        adjacency[batch_idx, :seq_len] = torch.from_numpy(sample.adjacency)
        key_padding_mask[batch_idx, :seq_len] = False

    return RetrievalBatch(
        node_features=node_features,
        adjacency=adjacency,
        lengths=lengths,
        texts=[sample.sentence_text for sample in samples],
        sentence_indices=[sample.sentence_index for sample in samples],
        subject_ids=[sample.subject_id for sample in samples],
        key_padding_mask=key_padding_mask,
        eeg=eeg,
        bandpowers=bandpowers,
    )


def sentence_to_row_indices(dataset: Dataset) -> dict[int, list[int]]:
    """Map sentence_index → dataset row indices (all subjects)."""
    mapping: dict[int, list[int]] = {}
    for row, sample in enumerate(dataset.samples):  # type: ignore[attr-defined]
        mapping.setdefault(int(sample.sentence_index), []).append(row)
    return mapping


class GroupedSentenceBatchSampler(Sampler[list[int]]):
    """Each batch: ``n_texts`` unique sentences × ``n_views`` recordings.

    Resamples random sentence groups so the number of CLIP steps per epoch
    stays close to ``n_recordings / (n_texts * n_views)``.
    """

    def __init__(
        self,
        sentence_to_indices: dict[int, list[int]],
        n_texts: int = 16,
        n_views: int = 2,
        seed: int = 42,
        batches_per_epoch: int | None = None,
    ):
        if n_texts < 2:
            raise ValueError("n_texts must be >= 2.")
        if n_views < 1:
            raise ValueError("n_views must be >= 1.")
        self.usable = {
            sent: idxs
            for sent, idxs in sentence_to_indices.items()
            if len(idxs) >= n_views
        }
        if len(self.usable) < n_texts:
            raise ValueError(
                f"Need at least {n_texts} sentences with {n_views} recordings; "
                f"found {len(self.usable)}."
            )
        self.n_texts = n_texts
        self.n_views = n_views
        self.rng = np.random.default_rng(seed)
        n_recordings = sum(len(idxs) for idxs in self.usable.values())
        self._len = batches_per_epoch or max(1, n_recordings // (n_texts * n_views))

    def __len__(self) -> int:
        return self._len

    def __iter__(self):
        keys = np.asarray(list(self.usable.keys()), dtype=np.int64)
        for _ in range(self._len):
            chosen = self.rng.choice(keys, size=self.n_texts, replace=False)
            batch: list[int] = []
            for sent in chosen.tolist():
                idxs = self.usable[int(sent)]
                views = self.rng.choice(idxs, size=self.n_views, replace=False)
                batch.extend(int(i) for i in views)
            yield batch


def build_train_val_raw_datasets(
    cache_dir: Path | str,
    mat_path: Path | str | None = None,
    mat_dir: Path | str | None = None,
    mat_paths: list[Path | str] | None = None,
    val_fraction: float = 0.2,
    test_fraction: float = 0.0,
    split: str = "within_subject",
    split_seed: int = 42,
    held_out_subject: str | None = None,
    min_fixations: int = 2,
    max_subjects: int | None = None,
    max_sentences: int | None = None,
    max_sentences_per_subject: int | None = None,
    subject_zscore: bool = True,
) -> tuple[
    MultiSubjectRawZuCoDataset,
    MultiSubjectRawZuCoDataset,
    MultiSubjectRawZuCoDataset | None,
]:
    """Build train/val/test raw datasets; fit bandpower z-score on train only."""
    if max_sentences_per_subject is None:
        max_sentences_per_subject = max_sentences

    full_dataset = MultiSubjectRawZuCoDataset(
        cache_dir=cache_dir,
        mat_paths=mat_paths,
        mat_dir=mat_dir,
        mat_path=mat_path,
        min_fixations=min_fixations,
        max_subjects=max_subjects,
        max_sentences_per_subject=max_sentences_per_subject,
        apply_zscore=False,
    )

    train_keys, val_keys, test_keys = split_sample_keys(
        full_dataset.sample_keys(),
        split=split,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=split_seed,
        held_out_subject=held_out_subject,
    )

    train_raw = full_dataset.filter_by_keys(train_keys)
    stats = fit_subject_bandpower_stats(train_raw.samples) if subject_zscore else None

    def _view(keys: list[SampleKey]) -> MultiSubjectRawZuCoDataset:
        return MultiSubjectRawZuCoDataset(
            cache_dir=cache_dir,
            samples=[
                s
                for s in full_dataset.samples
                if SampleKey(s.subject_id, s.sentence_index) in set(keys)
            ],
            mat_paths=full_dataset.mat_paths,
            min_fixations=min_fixations,
            bandpower_stats=stats,
            apply_zscore=subject_zscore and stats is not None,
        )

    train_dataset = _view(train_keys)
    val_dataset = _view(val_keys)
    test_dataset = _view(test_keys) if test_keys else None
    return train_dataset, val_dataset, test_dataset
