"""Bidirectional temporal Transformer over fixation-level graph embeddings."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_encoder import FixationGATEncoder, GATEncoderConfig
from import_dataset import FixationGraph, SentenceGraphSequence


@dataclass(frozen=True)
class TemporalTransformerConfig:
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 4
    ffn_dim: int = 512
    dropout: float = 0.1
    max_seq_len: int = 256


class TemporalTransformer(nn.Module):
    """
    Contextualize a fixation-ordered graph embedding sequence via bidirectional
    self-attention.

    Input/output shape: (T, d_model) for a single sequence, or (B, T, d_model)
    when batched with optional key_padding_mask.
    """

    def __init__(self, config: TemporalTransformerConfig | None = None):
        super().__init__()
        self.config = config or TemporalTransformerConfig()

        self.pos_embedding = nn.Embedding(self.config.max_seq_len, self.config.d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.d_model,
            nhead=self.config.num_heads,
            dim_feedforward=self.config.ffn_dim,
            dropout=self.config.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.config.num_layers)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (T, d_model) or (B, T, d_model) fixation graph embeddings.
            key_padding_mask: (B, T) with True for padded positions (ignored).

        Returns:
            Contextualized embeddings with the same shape as x.
        """
        batched = x.dim() == 3
        if not batched:
            x = x.unsqueeze(0)

        if x.size(1) > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {x.size(1)} exceeds max_seq_len={self.config.max_seq_len}."
            )

        positions = torch.arange(x.size(1), device=x.device)
        x = x + self.pos_embedding(positions)

        x = self.encoder(x, src_key_padding_mask=key_padding_mask)

        if not batched:
            x = x.squeeze(0)
        return x


def stack_fixation_tensors(
    graphs: list[FixationGraph],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack fixation graphs into (T, num_nodes, in_features) and (T, num_nodes, num_nodes)."""
    node_features = torch.stack(
        [torch.from_numpy(graph.node_features) for graph in graphs],
        dim=0,
    ).to(device)
    adjacency = torch.stack(
        [torch.from_numpy(graph.adjacency) for graph in graphs],
        dim=0,
    ).to(device)
    return node_features, adjacency


def encode_graph_sequence(
    sequence: SentenceGraphSequence,
    gat_encoder: FixationGATEncoder,
    device: torch.device,
) -> torch.Tensor:
    """
    Run the GAT encoder over all fixations in reading order.

    Returns:
        (T, D_g) graph embeddings.
    """
    node_features, adjacency = stack_fixation_tensors(sequence.graphs, device)
    return gat_encoder.encode_sequence(node_features, adjacency)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sanity-check TemporalTransformer on ZuCo graph sequences.",
    )
    parser.add_argument("--mat-path", type=Path, required=True)
    parser.add_argument("--sentence-index", type=int, default=283)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    import h5py

    from import_dataset import build_fixation_graph_sequence

    args = parse_args()
    device = torch.device(args.device)

    with h5py.File(args.mat_path, "r") as mat_file:
        sequence = build_fixation_graph_sequence(mat_file["sentenceData"], args.sentence_index)

    if len(sequence.graphs) < 2:
        raise RuntimeError(f"Need at least 2 graphs; found {len(sequence.graphs)}.")

    sample_graph = sequence.graphs[0]
    gat_config = GATEncoderConfig(in_features=sample_graph.node_features.shape[1])
    gat_encoder = FixationGATEncoder(gat_config).to(device)
    temporal_transformer = TemporalTransformer(
        TemporalTransformerConfig(d_model=gat_config.out_dim)
    ).to(device)
    gat_encoder.eval()
    temporal_transformer.eval()

    print(f"Sentence {args.sentence_index}: {len(sequence.graphs)} fixation graphs")
    print(
        f"TemporalTransformer: d_model={temporal_transformer.config.d_model}, "
        f"layers={temporal_transformer.config.num_layers}, "
        f"heads={temporal_transformer.config.num_heads}"
    )

    with torch.no_grad():
        h_seq = encode_graph_sequence(sequence, gat_encoder, device)
        h_ctx = temporal_transformer(h_seq)

    print(f"H  shape (GAT output):           {tuple(h_seq.shape)}")
    print(f"H' shape (contextualized output): {tuple(h_ctx.shape)}")

    delta_norm = torch.norm(h_ctx - h_seq, dim=-1)
    print(f"Per-position L2 ||H' - H||: mean={delta_norm.mean():.4f}, max={delta_norm.max():.4f}")

    cos_before = F.cosine_similarity(h_seq[0].unsqueeze(0), h_seq[1:5], dim=-1)
    cos_after = F.cosine_similarity(h_ctx[0].unsqueeze(0), h_ctx[1:5], dim=-1)
    print(f"Cosine sim pos 0 vs 1-4 (before transformer): {cos_before}")
    print(f"Cosine sim pos 0 vs 1-4 (after transformer):  {cos_after}")

    if torch.isnan(h_ctx).any():
        raise RuntimeError("Contextualized embeddings contain NaNs.")


if __name__ == "__main__":
    main()
