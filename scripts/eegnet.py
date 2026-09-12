"""EEGNet word encoder for word-locked (n_channels, n_samples) epochs.

Lawhern et al. 2018 compact CNN: temporal conv → depthwise spatial conv →
separable conv. One forward is one word epoch (105, 350); it does **not** sit
in the 32-d per-electrode CNN slot, and it does not use GAT.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from node_features import N_ELECTRODES
from word_locked_epochs import EEG_LEN

def per_trial_zscore(eeg: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Z-score each electrode over time for one word epoch.

    Args:
        eeg: (N, C, T) or (C, T)
    """
    single = eeg.dim() == 2
    if single:
        eeg = eeg.unsqueeze(0)
    mean = eeg.mean(dim=-1, keepdim=True)
    std = eeg.std(dim=-1, keepdim=True).clamp_min(eps)
    out = (eeg - mean) / std
    return out.squeeze(0) if single else out


class EEGNetWordEncoder(nn.Module):
    """
    Args:
        eeg: (N, n_channels, n_samples) e.g. (n_words, 105, 350)

    Returns:
        (N, embed_dim) L2-normalized if ``normalize`` else raw.
    """

    def __init__(
        self,
        n_channels: int = N_ELECTRODES,
        n_samples: int = EEG_LEN,
        f1: int = 8,
        d: int = 2,
        f2: int = 16,
        kernel_length: int = 64,
        pool_1: int = 4,
        pool_2: int = 8,
        dropout: float = 0.25,
        embed_dim: int = 128,
        normalize: bool = True,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.embed_dim = embed_dim
        self.normalize = normalize
        f1_d = f1 * d

        self.conv_temporal = nn.Conv2d(
            1, f1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False
        )
        self.bn_temporal = nn.BatchNorm2d(f1)
        self.conv_spatial = nn.Conv2d(
            f1, f1_d, (n_channels, 1), groups=f1, bias=False
        )
        self.bn_spatial = nn.BatchNorm2d(f1_d)
        self.pool1 = nn.AvgPool2d((1, pool_1))
        self.drop1 = nn.Dropout(dropout)

        self.conv_sep_depth = nn.Conv2d(
            f1_d, f1_d, (1, 16), padding=(0, 8), groups=f1_d, bias=False
        )
        self.conv_sep_point = nn.Conv2d(f1_d, f2, (1, 1), bias=False)
        self.bn_sep = nn.BatchNorm2d(f2)
        self.pool2 = nn.AvgPool2d((1, pool_2))
        self.drop2 = nn.Dropout(dropout)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            n_flat = self._features(dummy).shape[1]
        self.proj = nn.Linear(n_flat, embed_dim)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn_temporal(self.conv_temporal(x))
        if x.size(-1) > self.n_samples:
            x = x[..., : self.n_samples]
        x = F.elu(self.bn_spatial(self.conv_spatial(x)))
        x = self.drop1(self.pool1(x))
        x = F.elu(self.bn_sep(self.conv_sep_point(self.conv_sep_depth(x))))
        x = self.drop2(self.pool2(x))
        return torch.flatten(x, 1)

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        if eeg.ndim != 3:
            raise ValueError(f"Expected (N, C, T), got {tuple(eeg.shape)}")
        x = eeg.unsqueeze(1)
        h = self.proj(self._features(x))
        if self.normalize:
            h = F.normalize(h, dim=-1)
        return h


def pool_word_embeddings(
    word_emb: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """
    Args:
        word_emb: (B, T_max, D)
        lengths: (B,)
    Returns:
        (B, D) length-masked mean, L2-normalized.
    """
    t_max = word_emb.size(1)
    mask = torch.arange(t_max, device=word_emb.device).unsqueeze(0) < lengths.unsqueeze(1)
    masked = word_emb * mask.unsqueeze(-1).to(dtype=word_emb.dtype)
    denom = lengths.clamp(min=1).unsqueeze(1).to(dtype=word_emb.dtype)
    pooled = masked.sum(dim=1) / denom
    return F.normalize(pooled, dim=-1)


def encode_word_locked_batch(
    encoder: EEGNetWordEncoder,
    eeg: torch.Tensor,
    lengths: torch.Tensor,
    apply_per_trial_zscore: bool = False,
) -> torch.Tensor:
    """
    Args:
        eeg: (B, T_max, C, L)
        lengths: (B,)
        apply_per_trial_zscore: z-score each word epoch over time before EEGNet.
            Default False keeps existing 1.0 / 2.0 probe recipes unchanged.
    Returns:
        (B, embed_dim) sentence embeddings.
    """
    batch, t_max, n_ch, n_t = eeg.shape
    flat = eeg.reshape(batch * t_max, n_ch, n_t)
    if apply_per_trial_zscore:
        flat = per_trial_zscore(flat)
    word_emb = encoder(flat).reshape(batch, t_max, -1)
    return pool_word_embeddings(word_emb, lengths)


if __name__ == "__main__":
    model = EEGNetWordEncoder()
    words = torch.randn(6, N_ELECTRODES, EEG_LEN)
    out = model(words)
    assert out.shape == (6, 128), out.shape
    eeg = torch.randn(2, 5, N_ELECTRODES, EEG_LEN)
    lengths = torch.tensor([5, 3])
    sent = encode_word_locked_batch(model, eeg, lengths)
    assert sent.shape == (2, 128), sent.shape
    n = sum(p.numel() for p in model.parameters())
    print(f"EEGNetWordEncoder ok | params={n:,} | word {tuple(out.shape)} | sent {tuple(sent.shape)}")
