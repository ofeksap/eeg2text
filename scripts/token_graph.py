"""Token graph over word-locked EEGNet embeddings.

Nodes = first-landing word tokens (cache order = sentence ``word_index``).
Edges = bidirectional reading-order chain (left-to-right first pass) + self-loops.
This is not an electrode GAT: EEGNet already mixed the 105 channels.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from eegnet import EEGNetWordEncoder, pool_word_embeddings
from temporal_transformer import TemporalTransformer, TemporalTransformerConfig


def reading_order_edge_index(n_nodes: int, device: torch.device) -> torch.Tensor:
    """Bidirectional chain 0–1–…–(n-1) plus self-loops."""
    if n_nodes < 1:
        raise ValueError("Need at least one token node.")
    loops = torch.arange(n_nodes, device=device)
    if n_nodes == 1:
        return torch.stack([loops, loops], dim=0)
    src = torch.arange(n_nodes - 1, device=device)
    dst = src + 1
    chain = torch.stack(
        [torch.cat([src, dst], dim=0), torch.cat([dst, src], dim=0)],
        dim=0,
    )
    self_loops = torch.stack([loops, loops], dim=0)
    return torch.cat([chain, self_loops], dim=1)


def encode_word_tokens(
    eegnet: EEGNetWordEncoder,
    eeg: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """
    Args:
        eeg: (B, T_max, C, L)
        lengths: (B,)
    Returns:
        (B, T_max, D) word tokens; padded steps are zero.
    """
    batch, t_max, n_ch, n_t = eeg.shape
    flat = eeg.reshape(batch * t_max, n_ch, n_t)
    tokens = eegnet(flat).reshape(batch, t_max, -1)
    valid = torch.arange(t_max, device=eeg.device).unsqueeze(0) < lengths.unsqueeze(1)
    return tokens * valid.unsqueeze(-1).to(dtype=tokens.dtype)


class AttentionTokenReadout(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: (B, T, D)
            lengths: (B,)
        """
        t_max = tokens.size(1)
        pad = torch.arange(t_max, device=tokens.device).unsqueeze(0) >= lengths.unsqueeze(1)
        logits = self.score(tokens).squeeze(-1)
        logits = logits.masked_fill(pad, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=1)
        weights = weights.masked_fill(pad, 0.0)
        return (weights.unsqueeze(-1) * tokens).sum(dim=1)


class ReadingOrderTokenGAT(nn.Module):
    """GAT over a reading-order chain of EEGNet word tokens."""

    def __init__(
        self,
        dim: int = 128,
        heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} must be divisible by heads {heads}.")
        self.layers = nn.ModuleList()
        for layer_idx in range(num_layers):
            is_last = layer_idx == num_layers - 1
            self.layers.append(
                GATConv(
                    dim,
                    dim if is_last else dim // heads,
                    heads=heads,
                    concat=not is_last,
                    dropout=dropout,
                    add_self_loops=False,
                )
            )
        self.dropout = dropout

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: (B, T, D)
            lengths: (B,)
        Returns:
            (B, T, D) contextualized tokens (pads stay 0).
        """
        batch, t_max, dim = tokens.shape
        out = tokens.new_zeros(batch, t_max, dim)
        for b in range(batch):
            n = int(lengths[b].item())
            x = tokens[b, :n]
            edge_index = reading_order_edge_index(n, tokens.device)
            for layer in self.layers:
                x = F.elu(layer(x, edge_index))
                x = F.dropout(x, p=self.dropout, training=self.training)
            out[b, :n] = x
        return out


class TokenGraphSentenceEncoder(nn.Module):
    """EEGNet word tokens → reading-order mixer → sentence vector."""

    def __init__(
        self,
        eegnet: EEGNetWordEncoder,
        *,
        mixer: str = "gat",
        embed_dim: int = 128,
        gat_heads: int = 4,
        gat_layers: int = 2,
        transformer_layers: int = 2,
        transformer_heads: int = 4,
        dropout: float = 0.1,
        pool: str = "attention",
    ):
        super().__init__()
        self.eegnet = eegnet
        self.mixer_name = mixer.lower()
        self.pool_name = pool.lower()
        if self.mixer_name == "gat":
            self.mixer = ReadingOrderTokenGAT(
                dim=embed_dim,
                heads=gat_heads,
                num_layers=gat_layers,
                dropout=dropout,
            )
        elif self.mixer_name == "transformer":
            self.mixer = TemporalTransformer(
                TemporalTransformerConfig(
                    d_model=embed_dim,
                    num_layers=transformer_layers,
                    num_heads=transformer_heads,
                    ffn_dim=embed_dim * 4,
                    dropout=dropout,
                    max_seq_len=256,
                )
            )
        else:
            raise ValueError(f"Unknown mixer {mixer!r}. Use gat or transformer.")
        if self.pool_name == "attention":
            self.readout = AttentionTokenReadout(embed_dim)
        elif self.pool_name == "mean":
            self.readout = None
        else:
            raise ValueError(f"Unknown pool {pool!r}. Use attention or mean.")

    def freeze_eegnet(self) -> None:
        self.eegnet.eval()
        for parameter in self.eegnet.parameters():
            parameter.requires_grad = False
        for module in self.eegnet.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
                for parameter in module.parameters():
                    parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        eegnet_frozen = not any(p.requires_grad for p in self.eegnet.parameters())
        if eegnet_frozen:
            self.eegnet.eval()
        return self

    def forward(self, eeg: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        tokens = encode_word_tokens(self.eegnet, eeg, lengths)
        if self.mixer_name == "transformer":
            t_max = tokens.size(1)
            pad = torch.arange(t_max, device=eeg.device).unsqueeze(0) >= lengths.unsqueeze(1)
            tokens = self.mixer(tokens, key_padding_mask=pad)
        else:
            tokens = self.mixer(tokens, lengths)
        if self.readout is None:
            pooled = pool_word_embeddings(tokens, lengths)
            return pooled
        pooled = self.readout(tokens, lengths)
        return F.normalize(pooled, dim=-1)
