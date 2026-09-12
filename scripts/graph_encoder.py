"""Dynamic GAT encoder for fixation-level EEG graphs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from node_features import N_ELECTRODES


@dataclass(frozen=True)
class GraphSparsifierConfig:
    """Threshold + top-k sparsification for correlation adjacency."""

    threshold: float = 0.3
    top_k: int = 10
    include_self_loops: bool = True


@dataclass(frozen=True)
class GATEncoderConfig:
    in_features: int = 36
    hidden_dim: int = 64
    out_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1
    readout: str = "attention" 
    sparsifier: GraphSparsifierConfig = field(default_factory=GraphSparsifierConfig)
    # Optional random lead masking (train-time only; off by default)
    electrode_mask: bool = False
    electrode_mask_ratio: float = 0.15
    electrode_mask_prob: float = 1.0


def apply_electrode_mask(
    node_features: torch.Tensor,
    adjacency: torch.Tensor,
    mask_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Zero a random subset of electrodes across a fixation sequence.

    Uses the same electrode mask for every fixation t (missing-leads simulation).
    Masked nodes have features and incident adjacency entries set to zero.

    Args:
        node_features: (T, num_nodes, in_features)
        adjacency: (T, num_nodes, num_nodes)
        mask_ratio: fraction of electrodes to drop in [0, 1)

    Returns:
        Masked copies of (node_features, adjacency).
    """
    if mask_ratio <= 0.0:
        return node_features, adjacency

    num_nodes = node_features.size(1)
    n_mask = int(round(num_nodes * mask_ratio))
    n_mask = max(0, min(n_mask, num_nodes - 1))  # keep at least one electrode
    if n_mask == 0:
        return node_features, adjacency

    masked_indices = torch.randperm(num_nodes, device=node_features.device)[:n_mask]
    node_features = node_features.clone()
    adjacency = adjacency.clone()
    node_features[:, masked_indices, :] = 0.0
    adjacency[:, masked_indices, :] = 0.0
    adjacency[:, :, masked_indices] = 0.0
    return node_features, adjacency


def adjacency_to_edge_index(
    adjacency: np.ndarray | torch.Tensor,
    config: GraphSparsifierConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert dense correlation adjacency to sparse edges.

    Uses both |r| >= threshold and top-k strongest neighbors per node.
    Edge attributes keep the signed correlation values.
    """
    config = config or GraphSparsifierConfig()
    adj = np.asarray(adjacency, dtype=np.float32)
    n_nodes = adj.shape[0]

    edge_set: set[tuple[int, int]] = set()
    abs_adj = np.abs(adj)

    for node_idx in range(n_nodes):
        neighbors = np.where(abs_adj[node_idx] >= config.threshold)[0]
        neighbors = neighbors[neighbors != node_idx]

        if config.top_k is not None and neighbors.size > config.top_k:
            strengths = abs_adj[node_idx, neighbors]
            top_indices = np.argpartition(strengths, -config.top_k)[-config.top_k :]
            neighbors = neighbors[top_indices]

        for neighbor_idx in neighbors:
            edge_set.add((int(node_idx), int(neighbor_idx)))

    if config.include_self_loops:
        for node_idx in range(n_nodes):
            edge_set.add((node_idx, node_idx))

    if not edge_set:
        for node_idx in range(n_nodes):
            edge_set.add((node_idx, node_idx))

    edges = sorted(edge_set)
    edge_index = torch.tensor(edges, dtype=torch.long).T
    edge_attr = torch.tensor([adj[i, j] for i, j in edges], dtype=torch.float32)
    return edge_index, edge_attr


class AttentionGraphReadout(nn.Module):
    """Learnable attention pooling over node embeddings."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.score = nn.Linear(in_dim, 1)

    def forward(self, node_embeddings: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(node_embeddings).squeeze(-1), dim=0)
        return (weights.unsqueeze(-1) * node_embeddings).sum(dim=0)


class FixationGATEncoder(nn.Module):
    """Encode one fixation graph G_t into a graph-level embedding h_t."""

    def __init__(self, config: GATEncoderConfig | None = None):
        super().__init__()
        self.config = config or GATEncoderConfig()
        hidden_out = self.config.hidden_dim * self.config.num_heads

        self.input_proj = nn.Linear(self.config.in_features, self.config.hidden_dim)
        self.layers = nn.ModuleList()
        in_dim = self.config.hidden_dim
        for layer_idx in range(self.config.num_layers):
            is_last = layer_idx == self.config.num_layers - 1
            self.layers.append(
                GATConv(
                    in_dim,
                    self.config.hidden_dim,
                    heads=self.config.num_heads,
                    concat=not is_last,
                    dropout=self.config.dropout,
                    edge_dim=1,
                    add_self_loops=False,
                )
            )
            in_dim = hidden_out if not is_last else self.config.hidden_dim

        if self.config.readout == "attention":
            self.readout = AttentionGraphReadout(in_dim)
        else:
            self.readout = None

        self.output_proj = nn.Linear(in_dim, self.config.out_dim)

    def forward(
        self,
        node_features: torch.Tensor,
        adjacency: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            node_features: (num_nodes, in_features)
            adjacency: (num_nodes, num_nodes)
            edge_index, edge_attr: optional precomputed sparse edges

        Returns:
            Graph embedding h_t of shape (out_dim,)
        """
        if edge_index is None or edge_attr is None:
            edge_index, edge_attr = adjacency_to_edge_index(
                adjacency.detach().cpu().numpy(),
                self.config.sparsifier,
            )
            edge_index = edge_index.to(node_features.device)
            edge_attr = edge_attr.to(node_features.device)

        edge_attr = edge_attr.unsqueeze(-1)

        x = self.input_proj(node_features)
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr=edge_attr)
            x = F.elu(x)

        if self.readout is not None:
            graph_embedding = self.readout(x)
        else:
            graph_embedding = x.mean(dim=0)

        return self.output_proj(graph_embedding)

    def encode_sequence(
        self,
        node_features: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            node_features: (T, num_nodes, in_features)
            adjacency: (T, num_nodes, num_nodes)

        Returns:
            (T, out_dim) graph embeddings
        """
        if (
            self.training
            and self.config.electrode_mask
            and torch.rand((), device=node_features.device).item()
            < self.config.electrode_mask_prob
        ):
            node_features, adjacency = apply_electrode_mask(
                node_features,
                adjacency,
                self.config.electrode_mask_ratio,
            )

        embeddings = []
        for t in range(node_features.size(0)):
            embeddings.append(self.forward(node_features[t], adjacency[t]))
        return torch.stack(embeddings, dim=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sanity-check FixationGATEncoder on ZuCo graphs.")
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
    config = GATEncoderConfig(in_features=sample_graph.node_features.shape[1])
    encoder = FixationGATEncoder(config).to(device)
    encoder.eval()

    edge_index, edge_attr = adjacency_to_edge_index(sample_graph.adjacency, config.sparsifier)
    print(
        f"Sparsification: threshold={config.sparsifier.threshold}, "
        f"top_k={config.sparsifier.top_k} -> {edge_index.size(1)} edges"
    )
    print(f"Readout: {config.readout}")
    print(f"Graphs in sentence {args.sentence_index}: {len(sequence.graphs)}")

    embeddings = []
    with torch.no_grad():
        for graph in sequence.graphs[:10]:
            x = torch.from_numpy(graph.node_features).to(device)
            adj = torch.from_numpy(graph.adjacency).to(device)
            h_t = encoder(x, adj)
            embeddings.append(h_t.cpu())

    stacked = torch.stack(embeddings, dim=0)
    print(f"h_t shape: {stacked.shape}")
    print(f"Pairwise cosine similarity (first 5 graphs):\n{F.cosine_similarity(stacked[:1], stacked[1:5], dim=-1)}")

    diff_norm = torch.norm(stacked[0] - stacked[1]).item()
    print(f"L2 distance between first two fixation embeddings: {diff_norm:.4f}")


if __name__ == "__main__":
    main()
