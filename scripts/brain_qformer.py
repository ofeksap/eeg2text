"""Q-Former-style brain pooling over contextualized fixation graph sequences."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_encoder import FixationGATEncoder, GATEncoderConfig
from temporal_transformer import TemporalTransformer, TemporalTransformerConfig, encode_graph_sequence


@dataclass(frozen=True)
class BrainQFormerConfig:
    d_model: int = 128
    num_queries: int = 8
    num_layers: int = 2
    num_heads: int = 4
    ffn_dim: int = 512
    dropout: float = 0.1
    out_dim: int = 768
    pooling: str = "mean"


class FeedForward(nn.Module):
    """Pre-LN feed-forward block."""

    def __init__(self, d_model: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class QFormerLayer(nn.Module):
    """Cross-attend from learnable queries to brain sequence, then self-attend queries."""

    def __init__(self, config: BrainQFormerConfig):
        super().__init__()
        self.cross_attn_norm = nn.LayerNorm(config.d_model)
        self.self_attn_norm = nn.LayerNorm(config.d_model)
        self.cross_attn = nn.MultiheadAttention(
            config.d_model,
            config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.self_attn = nn.MultiheadAttention(
            config.d_model,
            config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.ffn = FeedForward(config.d_model, config.ffn_dim, config.dropout)

    def forward(
        self,
        queries: torch.Tensor,
        sequence: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            queries: (B, K, d_model)
            sequence: (B, T, d_model)
            key_padding_mask: (B, T) with True for padded positions.
        """
        cross_out, _ = self.cross_attn(
            self.cross_attn_norm(queries),
            sequence,
            sequence,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        queries = queries + cross_out

        self_out, _ = self.self_attn(
            self.self_attn_norm(queries),
            self.self_attn_norm(queries),
            self.self_attn_norm(queries),
            need_weights=False,
        )
        queries = queries + self_out
        return self.ffn(queries)


class BrainQFormer(nn.Module):
    """
    Pool a variable-length contextualized fixation sequence into a fixed-size
    brain embedding aligned with Sentence-BERT.
    """

    def __init__(self, config: BrainQFormerConfig | None = None):
        super().__init__()
        self.config = config or BrainQFormerConfig()
        if self.config.pooling != "mean":
            raise ValueError(f"Unsupported pooling mode: {self.config.pooling}")

        self.query_tokens = nn.Parameter(
            torch.randn(self.config.num_queries, self.config.d_model) * 0.02
        )
        self.layers = nn.ModuleList(
            QFormerLayer(self.config) for _ in range(self.config.num_layers)
        )
        self.output_proj = nn.Linear(self.config.d_model, self.config.out_dim)

    def forward(
        self,
        sequence: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        return_query_tokens: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            sequence: (T, d_model) or (B, T, d_model) contextualized embeddings.
            key_padding_mask: (B, T) with True for padded positions.
            return_query_tokens: if True, also return (K, d_model) query tokens.

        Returns:
            L2-normalized brain embedding (out_dim,) or (B, out_dim).
        """
        batched = sequence.dim() == 3
        if not batched:
            sequence = sequence.unsqueeze(0)

        batch_size = sequence.size(0)
        queries = self.query_tokens.unsqueeze(0).expand(batch_size, -1, -1)

        for layer in self.layers:
            queries = layer(queries, sequence, key_padding_mask=key_padding_mask)

        pooled = queries.mean(dim=1)
        brain_embedding = self.output_proj(pooled)
        brain_embedding = F.normalize(brain_embedding, p=2, dim=-1)

        if not batched:
            brain_embedding = brain_embedding.squeeze(0)

        if return_query_tokens:
            query_tokens = queries.squeeze(0) if not batched else queries
            return brain_embedding, query_tokens
        return brain_embedding


class FrozenSentenceEncoder(nn.Module):
    """Frozen Sentence-BERT encoder for retrieval-aligned text embeddings."""

    MODEL_NAME = "all-mpnet-base-v2"

    def __init__(self, device: torch.device | str = "cpu"):
        super().__init__()
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(self.MODEL_NAME, device=str(device))
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.model.eval()

    @property
    def out_dim(self) -> int:
        if hasattr(self.model, "get_embedding_dimension"):
            return self.model.get_embedding_dimension()
        return self.model.get_sentence_embedding_dimension()

    @torch.no_grad()
    def encode(self, sentences: str | list[str]) -> torch.Tensor:
        """
        Args:
            sentences: one string or a list of strings.

        Returns:
            L2-normalized embeddings of shape (out_dim,) or (B, out_dim).
        """
        single = isinstance(sentences, str)
        texts = [sentences] if single else sentences
        embeddings = self.model.encode(
            texts,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if single:
            return embeddings.squeeze(0)
        return embeddings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sanity-check BrainQFormer on ZuCo graph sequences.",
    )
    parser.add_argument("--mat-path", type=Path, required=True)
    parser.add_argument("--sentence-index", type=int, default=283)
    parser.add_argument("--wrong-sentence-index", type=int, default=300)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--skip-sbert", action="store_true")
    return parser.parse_args()


def main() -> None:
    import h5py

    from import_dataset import build_fixation_graph_sequence, load_sentence_text

    args = parse_args()
    device = torch.device(args.device)

    with h5py.File(args.mat_path, "r") as mat_file:
        sentence_data = mat_file["sentenceData"]
        sequence = build_fixation_graph_sequence(sentence_data, args.sentence_index)
        wrong_text = load_sentence_text(sentence_data, args.wrong_sentence_index)

    if len(sequence.graphs) < 2:
        raise RuntimeError(f"Need at least 2 graphs; found {len(sequence.graphs)}.")

    sample_graph = sequence.graphs[0]
    gat_config = GATEncoderConfig(in_features=sample_graph.node_features.shape[1])
    gat_encoder = FixationGATEncoder(gat_config).to(device)
    temporal_transformer = TemporalTransformer(
        TemporalTransformerConfig(d_model=gat_config.out_dim)
    ).to(device)
    brain_qformer = BrainQFormer(
        BrainQFormerConfig(d_model=gat_config.out_dim)
    ).to(device)
    gat_encoder.eval()
    temporal_transformer.eval()
    brain_qformer.eval()

    print(f"Sentence {args.sentence_index}: {len(sequence.graphs)} fixation graphs")
    print(
        f"BrainQFormer: queries={brain_qformer.config.num_queries}, "
        f"layers={brain_qformer.config.num_layers}, "
        f"out_dim={brain_qformer.config.out_dim}"
    )

    with torch.no_grad():
        h_seq = encode_graph_sequence(sequence, gat_encoder, device)
        h_ctx = temporal_transformer(h_seq)
        brain_embedding = brain_qformer(h_ctx)

    print(f"H' shape (contextualized): {tuple(h_ctx.shape)}")
    print(f"b shape (brain embedding): {tuple(brain_embedding.shape)}")
    print(f"||b||: {torch.norm(brain_embedding).item():.4f}")

    if torch.isnan(brain_embedding).any():
        raise RuntimeError("Brain embedding contains NaNs.")

    if args.skip_sbert:
        return

    text_encoder = FrozenSentenceEncoder(device=device)
    print(f"SBERT model: {FrozenSentenceEncoder.MODEL_NAME} (dim={text_encoder.out_dim})")

    with torch.no_grad():
        true_text_embedding = text_encoder.encode(sequence.sentence_text)
        wrong_text_embedding = text_encoder.encode(wrong_text)

    true_similarity = F.cosine_similarity(
        brain_embedding.unsqueeze(0),
        true_text_embedding.unsqueeze(0),
        dim=-1,
    ).item()
    wrong_similarity = F.cosine_similarity(
        brain_embedding.unsqueeze(0),
        wrong_text_embedding.unsqueeze(0),
        dim=-1,
    ).item()

    print(f"Cosine sim(b, true sentence text):  {true_similarity:.4f}")
    print(f"Cosine sim(b, wrong sentence text): {wrong_similarity:.4f}")
    print(f"Wrong sentence index: {args.wrong_sentence_index}")


if __name__ == "__main__":
    main()
