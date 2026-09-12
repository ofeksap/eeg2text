"""Node features for EEG fixation graphs: bandpowers + 1D-CNN embeddings."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import welch

N_ELECTRODES = 105
EEG_SAMPLE_RATE_HZ = 500

# Broad bands aligned with the project proposal (theta, alpha, beta, gamma).
EEG_BANDS_HZ: dict[str, tuple[float, float]] = {
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
BAND_NAMES = tuple(EEG_BANDS_HZ.keys())
N_BANDS = len(BAND_NAMES)


def prepare_eeg(eeg: np.ndarray) -> np.ndarray:
    """Ensure EEG is shaped (n_electrodes, n_samples). ZuCo stores (time, 105)."""
    eeg = np.asarray(eeg, dtype=np.float32)
    if eeg.ndim == 2 and eeg.shape[1] == N_ELECTRODES and eeg.shape[0] != N_ELECTRODES:
        eeg = eeg.T
    return eeg[:N_ELECTRODES]


@dataclass(frozen=True)
class NodeFeatureConfig:
    sample_rate_hz: int = EEG_SAMPLE_RATE_HZ
    n_electrodes: int = N_ELECTRODES
    cnn_embed_dim: int = 32
    min_samples: int = 16


def _welch_bandpower(
    signal: np.ndarray,
    sample_rate_hz: int,
    band: tuple[float, float],
) -> float:
    """Average Welch PSD inside one frequency band for a 1D signal."""
    n_samples = signal.shape[0]
    if n_samples < 4:
        return 0.0

    nperseg = min(256, n_samples)
    if nperseg % 2 == 1:
        nperseg -= 1
    nperseg = max(nperseg, 4)

    freqs, psd = welch(signal, fs=sample_rate_hz, nperseg=nperseg, axis=0)
    band_mask = (freqs >= band[0]) & (freqs < band[1])
    if not np.any(band_mask):
        return 0.0
    return float(np.trapezoid(psd[band_mask], freqs[band_mask]))


def extract_bandpowers(
    eeg: np.ndarray,
    config: NodeFeatureConfig | None = None,
) -> np.ndarray:
    """
    Compute per-electrode bandpower features.

    Args:
        eeg: Shape (n_electrodes, n_samples), microvolts.

    Returns:
        Array of shape (n_electrodes, n_bands) with log10 bandpower values.
    """
    config = config or NodeFeatureConfig()
    eeg = prepare_eeg(eeg)

    bandpowers = np.zeros((config.n_electrodes, N_BANDS), dtype=np.float32)
    for electrode_idx in range(min(config.n_electrodes, eeg.shape[0])):
        channel = eeg[electrode_idx]
        for band_idx, band_name in enumerate(BAND_NAMES):
            power = _welch_bandpower(channel, config.sample_rate_hz, EEG_BANDS_HZ[band_name])
            bandpowers[electrode_idx, band_idx] = np.log10(power + 1e-12)

    return bandpowers


class CNNNodeEncoder(nn.Module):
    """Shared 1D-CNN applied independently to each electrode time series."""

    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.embed_dim = embed_dim
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Linear(64, embed_dim)

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        """
        Args:
            eeg: (batch, n_electrodes, n_samples)

        Returns:
            (batch, n_electrodes, embed_dim)
        """
        if eeg.ndim != 3:
            raise ValueError(f"Expected EEG tensor with shape (B, N, T), got {tuple(eeg.shape)}")

        batch_size, n_electrodes, _ = eeg.shape
        x = eeg.reshape(batch_size * n_electrodes, 1, -1)
        x = self.conv(x).squeeze(-1)
        x = self.proj(x)
        return x.reshape(batch_size, n_electrodes, self.embed_dim)


class NodeFeatureExtractor:
    """Concatenate handcrafted bandpowers with learned 1D-CNN embeddings."""

    def __init__(
        self,
        config: NodeFeatureConfig | None = None,
        cnn_encoder: CNNNodeEncoder | None = None,
        device: torch.device | str = "cpu",
    ):
        self.config = config or NodeFeatureConfig()
        self.device = torch.device(device)
        self.cnn_encoder = cnn_encoder or CNNNodeEncoder(embed_dim=self.config.cnn_embed_dim)
        self.cnn_encoder.to(self.device)
        self.cnn_encoder.eval()

    @property
    def feature_dim(self) -> int:
        return N_BANDS + self.config.cnn_embed_dim

    def __call__(self, eeg: np.ndarray) -> np.ndarray:
        return self.extract(eeg)

    @torch.no_grad()
    def extract(self, eeg: np.ndarray) -> np.ndarray:
        """
        Build node feature matrix for one fixation graph.

        Returns:
            (n_electrodes, n_bands + cnn_embed_dim)
        """
        eeg = prepare_eeg(eeg)
        if eeg.shape[1] < self.config.min_samples:
            raise ValueError(
                f"Fixation window too short for feature extraction: "
                f"{eeg.shape[1]} samples (need >= {self.config.min_samples})."
            )

        bandpowers = extract_bandpowers(eeg, self.config)
        eeg_tensor = torch.from_numpy(eeg).unsqueeze(0).to(self.device)
        cnn_embeddings = self.cnn_encoder(eeg_tensor).squeeze(0).cpu().numpy()

        return np.concatenate([bandpowers, cnn_embeddings], axis=1).astype(np.float32)

    def extract_batch(self, eeg_batch: np.ndarray) -> np.ndarray:
        """
        Args:
            eeg_batch: (batch, n_electrodes, n_samples)

        Returns:
            (batch, n_electrodes, feature_dim)
        """
        band_batch = np.stack([extract_bandpowers(eeg, self.config) for eeg in eeg_batch], axis=0)
        eeg_tensor = torch.from_numpy(eeg_batch).to(self.device)
        with torch.no_grad():
            cnn_batch = self.cnn_encoder(eeg_tensor).cpu().numpy()
        return np.concatenate([band_batch, cnn_batch], axis=2).astype(np.float32)


def build_node_features(
    eeg: np.ndarray,
    extractor: NodeFeatureExtractor | None = None,
) -> np.ndarray:
    """Convenience wrapper used by the graph builder."""
    extractor = extractor or NodeFeatureExtractor()
    return extractor.extract(eeg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract node features (bandpowers + 1D-CNN) from ZuCo fixation EEG."
    )
    parser.add_argument("--mat-path", type=Path, required=True, help="Path to one subject .mat file")
    parser.add_argument("--sentence-index", type=int, default=283)
    parser.add_argument("--fixation-index", type=int, default=0, help="Graph index with EEG")
    parser.add_argument("--cnn-embed-dim", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    import h5py

    from import_dataset import build_fixation_graph_sequence

    args = parse_args()
    config = NodeFeatureConfig(cnn_embed_dim=args.cnn_embed_dim)
    extractor = NodeFeatureExtractor(config=config, device=args.device)

    with h5py.File(args.mat_path, "r") as mat_file:
        sequence = build_fixation_graph_sequence(mat_file["sentenceData"], args.sentence_index)

    if not sequence.graphs:
        raise RuntimeError(f"No graphs found for sentence {args.sentence_index}.")

    fixation_index = min(args.fixation_index, len(sequence.graphs) - 1)
    graph = sequence.graphs[fixation_index]
    node_features = extractor.extract(graph.eeg)

    print(f"Sentence {sequence.sentence_index}: {sequence.sentence_text[:100]}...")
    print(f"Fixation graph #{fixation_index}: word={graph.word_text!r}, EEG shape={graph.eeg.shape}")
    print(f"Node features shape: {node_features.shape}")
    print(f"  bandpower columns ({N_BANDS}): {', '.join(BAND_NAMES)}")
    print(f"  CNN embedding dim: {config.cnn_embed_dim}")
    print(f"  total feature dim per electrode: {extractor.feature_dim}")
    print()
    print("Sample electrode 0:")
    print(f"  bandpowers (log10 uV^2/Hz): {node_features[0, :N_BANDS]}")
    print(f"  CNN embedding:              {node_features[0, N_BANDS:]}")


if __name__ == "__main__":
    main()
