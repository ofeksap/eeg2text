"""End-to-end brain retrieval encoder: GAT → Temporal Transformer → Q-Former.

EEGNet path (word-locked CLIP): EEGNet → (optional subject-norm) → Temporal
Transformer → Q-Former. Optional ``mean_pool_mlp`` skips TT+Q-Former and
projects the length-masked mean of word tokens with a small MLP. GAT is unused
on the EEGNet path and is not constructed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from brain_qformer import BrainQFormer, BrainQFormerConfig
from eegnet import EEGNetWordEncoder, per_trial_zscore
from graph_encoder import FixationGATEncoder, GATEncoderConfig
from node_features import CNNNodeEncoder, N_BANDS
from temporal_transformer import TemporalTransformer, TemporalTransformerConfig


@dataclass(frozen=True)
class BrainRetrievalConfig:
    gat: GATEncoderConfig = field(default_factory=GATEncoderConfig)
    temporal: TemporalTransformerConfig = field(default_factory=TemporalTransformerConfig)
    qformer: BrainQFormerConfig = field(default_factory=BrainQFormerConfig)
    logit_scale_init: float = 0.07
    # Stage-3: trainable CNN front-end (concat bandpowers + CNN -> gat.in_features)
    use_cnn_frontend: bool = False
    cnn_embed_dim: int = 32
    # Word-locked EEGNet front-end (replaces CNN+GAT; graph stack omitted)
    use_eegnet: bool = False
    eegnet_embed_dim: int = 128
    eegnet_dropout: float = 0.25
    per_trial_norm: bool = True
    eegnet_subject_zscore: bool = True
    # Skip Temporal Transformer + Q-Former: mean-pool word tokens → MLP → 768.
    mean_pool_mlp: bool = False
    mlp_hidden_dim: int = 256
    mlp_dropout: float = 0.1


class BrainRetrievalModel(nn.Module):
    """Trainable EEG branch for CLIP-style sentence retrieval.

    Performance note (V2): GAT ``forward`` encodes each batch item with a Python
    loop over variable-length sequences. EEGNet path is batched over words.
    """

    LOGIT_SCALE_MAX = 100.0

    def __init__(self, config: BrainRetrievalConfig | None = None):
        super().__init__()
        self.config = config or BrainRetrievalConfig()

        gat_config = self.config.gat
        temporal_config = self.config.temporal
        qformer_config = self.config.qformer

        if self.config.use_eegnet and self.config.use_cnn_frontend:
            raise ValueError("use_eegnet and use_cnn_frontend are mutually exclusive.")
        if self.config.mean_pool_mlp and not self.config.use_eegnet:
            raise ValueError("mean_pool_mlp requires use_eegnet.")

        token_dim = gat_config.out_dim
        if self.config.use_eegnet:
            token_dim = self.config.eegnet_embed_dim
        elif self.config.use_cnn_frontend:
            expected = N_BANDS + self.config.cnn_embed_dim
            if gat_config.in_features != expected:
                gat_config = GATEncoderConfig(
                    in_features=expected,
                    hidden_dim=gat_config.hidden_dim,
                    out_dim=gat_config.out_dim,
                    num_heads=gat_config.num_heads,
                    num_layers=gat_config.num_layers,
                    dropout=gat_config.dropout,
                    readout=gat_config.readout,
                    sparsifier=gat_config.sparsifier,
                    electrode_mask=gat_config.electrode_mask,
                    electrode_mask_ratio=gat_config.electrode_mask_ratio,
                    electrode_mask_prob=gat_config.electrode_mask_prob,
                )
            token_dim = gat_config.out_dim

        if temporal_config.d_model != token_dim:
            temporal_config = TemporalTransformerConfig(
                d_model=token_dim,
                num_layers=temporal_config.num_layers,
                num_heads=temporal_config.num_heads,
                ffn_dim=temporal_config.ffn_dim,
                dropout=temporal_config.dropout,
                max_seq_len=temporal_config.max_seq_len,
            )
        if qformer_config.d_model != token_dim:
            qformer_config = BrainQFormerConfig(
                d_model=token_dim,
                num_queries=qformer_config.num_queries,
                num_layers=qformer_config.num_layers,
                num_heads=qformer_config.num_heads,
                ffn_dim=qformer_config.ffn_dim,
                dropout=qformer_config.dropout,
                out_dim=qformer_config.out_dim,
                pooling=qformer_config.pooling,
            )

        self.config = BrainRetrievalConfig(
            gat=gat_config,
            temporal=temporal_config,
            qformer=qformer_config,
            logit_scale_init=self.config.logit_scale_init,
            use_cnn_frontend=self.config.use_cnn_frontend,
            cnn_embed_dim=self.config.cnn_embed_dim,
            use_eegnet=self.config.use_eegnet,
            eegnet_embed_dim=self.config.eegnet_embed_dim,
            eegnet_dropout=self.config.eegnet_dropout,
            per_trial_norm=self.config.per_trial_norm,
            eegnet_subject_zscore=self.config.eegnet_subject_zscore,
            mean_pool_mlp=self.config.mean_pool_mlp,
            mlp_hidden_dim=self.config.mlp_hidden_dim,
            mlp_dropout=self.config.mlp_dropout,
        )

        self.cnn_encoder: CNNNodeEncoder | None = None
        self.eegnet_encoder: EEGNetWordEncoder | None = None
        self.gat_encoder: FixationGATEncoder | None = None
        self.temporal_transformer: TemporalTransformer | None = None
        self.brain_qformer: BrainQFormer | None = None
        self.mean_pool_mlp_proj: nn.Sequential | None = None
        self._eegnet_subject_ids: list[str] = []
        self._eegnet_frozen: bool = False
        self._eegnet_bn_frozen: bool = False

        if self.config.use_cnn_frontend:
            self.cnn_encoder = CNNNodeEncoder(embed_dim=self.config.cnn_embed_dim)

        if self.config.use_eegnet:
            self.eegnet_encoder = EEGNetWordEncoder(
                embed_dim=self.config.eegnet_embed_dim,
                dropout=self.config.eegnet_dropout,
                normalize=False,
            )
            dim = self.config.eegnet_embed_dim
            self.register_buffer(
                "eegnet_subject_mean", torch.zeros(1, dim), persistent=True
            )
            self.register_buffer(
                "eegnet_subject_std", torch.ones(1, dim), persistent=True
            )
        else:
            self.gat_encoder = FixationGATEncoder(gat_config)

        if self.config.mean_pool_mlp:
            hidden = self.config.mlp_hidden_dim
            in_dim = self.config.eegnet_embed_dim
            out_dim = qformer_config.out_dim
            self.mean_pool_mlp_proj = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(self.config.mlp_dropout),
                nn.Linear(hidden, out_dim),
            )
        else:
            self.temporal_transformer = TemporalTransformer(temporal_config)
            self.brain_qformer = BrainQFormer(qformer_config)
        self.logit_scale = nn.Parameter(
            torch.tensor(np.log(1.0 / self.config.logit_scale_init), dtype=torch.float32)
        )

    @property
    def temperature(self) -> torch.Tensor:
        return self.logit_scale.exp().clamp(max=self.LOGIT_SCALE_MAX)

    def load_eegnet_probe(self, checkpoint_path: str | Path) -> None:
        if self.eegnet_encoder is None:
            raise RuntimeError("EEGNet frontend is disabled.")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = payload["encoder"] if isinstance(payload, dict) and "encoder" in payload else payload
        self.eegnet_encoder.load_state_dict(state)

    def freeze_eegnet(self) -> None:
        if self.eegnet_encoder is None:
            return
        for parameter in self.eegnet_encoder.parameters():
            parameter.requires_grad = False
        self._eegnet_frozen = True
        self.eegnet_encoder.eval()

    def freeze_eegnet_batchnorm(self) -> None:
        """Keep probe BN running stats; still train conv/proj when EEGNet is unfrozen."""
        if self.eegnet_encoder is None:
            return
        self._eegnet_bn_frozen = True
        for module in self.eegnet_encoder.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
                for parameter in module.parameters():
                    parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.eegnet_encoder is None:
            return self
        if self._eegnet_frozen:
            self.eegnet_encoder.eval()
        elif self._eegnet_bn_frozen:
            for module in self.eegnet_encoder.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def set_eegnet_subject_stats(
        self,
        stats: dict[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        if not stats:
            raise ValueError("Empty EEGNet subject stats.")
        dim = self.config.eegnet_embed_dim
        norm = {sid.upper(): value for sid, value in stats.items()}
        ids = sorted(norm)
        mean = torch.stack([norm[s][0].flatten()[:dim] for s in ids], dim=0)
        std = torch.stack([norm[s][1].flatten()[:dim] for s in ids], dim=0)
        device = self.eegnet_subject_mean.device
        dtype = self.eegnet_subject_mean.dtype
        self._eegnet_subject_ids = ids
        self.register_buffer(
            "eegnet_subject_mean", mean.to(device=device, dtype=dtype), persistent=True
        )
        self.register_buffer(
            "eegnet_subject_std",
            std.clamp_min(1e-6).to(device=device, dtype=dtype),
            persistent=True,
        )

    def _apply_eegnet_subject_zscore(
        self,
        word_emb: torch.Tensor,
        subject_ids: list[str],
    ) -> torch.Tensor:
        if not self.config.eegnet_subject_zscore or not self._eegnet_subject_ids:
            return word_emb
        id_to_row = {sid: i for i, sid in enumerate(self._eegnet_subject_ids)}
        rows = []
        mean = self.eegnet_subject_mean
        std = self.eegnet_subject_std
        for sid in subject_ids:
            idx = id_to_row.get(sid.upper())
            if idx is None:
                rows.append(
                    (
                        torch.zeros(mean.size(-1), device=word_emb.device, dtype=word_emb.dtype),
                        torch.ones(mean.size(-1), device=word_emb.device, dtype=word_emb.dtype),
                    )
                )
            else:
                rows.append((mean[idx], std[idx]))
        subj_mean = torch.stack([r[0] for r in rows], dim=0).to(word_emb)
        subj_std = torch.stack([r[1] for r in rows], dim=0).to(word_emb)
        return (word_emb - subj_mean.unsqueeze(1)) / subj_std.unsqueeze(1)

    def encode_eegnet_words(
        self,
        eeg: torch.Tensor,
        lengths: torch.Tensor,
        subject_ids: list[str],
        apply_subject_zscore: bool | None = None,
    ) -> torch.Tensor:
        """
        Args:
            eeg: (B, T_max, C, L)
            lengths: (B,)
        Returns:
            (B, T_max, D) word tokens (padding rows are zero).
        """
        if self.eegnet_encoder is None:
            raise RuntimeError("EEGNet frontend is disabled.")
        batch, t_max, n_ch, n_t = eeg.shape
        flat = eeg.reshape(batch * t_max, n_ch, n_t)
        if self.config.per_trial_norm:
            flat = per_trial_zscore(flat)
        word_emb = self.eegnet_encoder(flat).reshape(batch, t_max, -1)
        if apply_subject_zscore is None:
            apply_subject_zscore = self.config.eegnet_subject_zscore
        if apply_subject_zscore:
            word_emb = self._apply_eegnet_subject_zscore(word_emb, subject_ids)
        mask = torch.arange(t_max, device=eeg.device).unsqueeze(0) < lengths.unsqueeze(1)
        return word_emb * mask.unsqueeze(-1).to(dtype=word_emb.dtype)

    def _mean_pool_tokens(self, word_emb: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Length-masked mean over words. Does not L2-normalize (CLIP MLP does)."""
        t_max = word_emb.size(1)
        mask = torch.arange(t_max, device=word_emb.device).unsqueeze(0) < lengths.unsqueeze(1)
        denom = lengths.clamp(min=1).unsqueeze(1).to(dtype=word_emb.dtype)
        return (word_emb * mask.unsqueeze(-1).to(dtype=word_emb.dtype)).sum(dim=1) / denom

    def _encode_mean_pool_mlp(self, word_emb: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if self.mean_pool_mlp_proj is None:
            raise RuntimeError("mean_pool_mlp projector is not constructed.")
        pooled = self._mean_pool_tokens(word_emb, lengths)
        return F.normalize(self.mean_pool_mlp_proj(pooled), p=2, dim=-1)

    @torch.no_grad()
    def fit_eegnet_subject_stats(
        self,
        dataset,
        *,
        batch_size: int = 8,
        device: torch.device | None = None,
    ) -> None:
        """Train-only mean/std of 128-d EEGNet word tokens, per subject."""
        if self.eegnet_encoder is None:
            raise RuntimeError("EEGNet frontend is disabled.")
        from torch.utils.data import DataLoader

        from dataset import collate_raw_fixation_batch

        device = device or next(self.parameters()).device
        self.eegnet_encoder.eval()
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_raw_fixation_batch,
        )
        sums: dict[str, torch.Tensor] = {}
        sqs: dict[str, torch.Tensor] = {}
        counts: dict[str, int] = {}
        for batch in loader:
            eeg = batch.eeg.to(device)
            lengths = batch.lengths.to(device)
            word_emb = self.encode_eegnet_words(
                eeg, lengths, batch.subject_ids, apply_subject_zscore=False
            )
            for row, subject_id in enumerate(batch.subject_ids):
                n = int(lengths[row].item())
                if n <= 0:
                    continue
                tokens = word_emb[row, :n].reshape(-1, word_emb.size(-1))
                sid = subject_id.upper()
                if sid not in sums:
                    sums[sid] = tokens.sum(dim=0)
                    sqs[sid] = tokens.square().sum(dim=0)
                    counts[sid] = int(tokens.size(0))
                else:
                    sums[sid] = sums[sid] + tokens.sum(dim=0)
                    sqs[sid] = sqs[sid] + tokens.square().sum(dim=0)
                    counts[sid] += int(tokens.size(0))
        stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for sid, total in sums.items():
            n = max(counts[sid], 1)
            mean = total / n
            var = (sqs[sid] / n) - mean.square()
            std = var.clamp_min(0).sqrt().clamp_min(1e-6)
            stats[sid] = (mean.cpu(), std.cpu())
        self.set_eegnet_subject_stats(stats)

    def build_node_features(
        self,
        eeg: torch.Tensor,
        bandpowers: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            eeg: (T, num_nodes, L) or (num_nodes, L)
            bandpowers: (T, num_nodes, 4) or (num_nodes, 4)

        Returns:
            (T, num_nodes, 4+cnn_dim) or (num_nodes, 4+cnn_dim)
        """
        if self.cnn_encoder is None:
            raise RuntimeError("CNN frontend is disabled.")

        single = eeg.dim() == 2
        if single:
            eeg = eeg.unsqueeze(0)
            bandpowers = bandpowers.unsqueeze(0)

        cnn_feat = self.cnn_encoder(eeg)
        nodes = torch.cat([bandpowers, cnn_feat], dim=-1)

        if single:
            nodes = nodes.squeeze(0)
        return nodes

    def encode_sample(
        self,
        node_features: torch.Tensor | None,
        adjacency: torch.Tensor,
        eeg: torch.Tensor | None = None,
        bandpowers: torch.Tensor | None = None,
        subject_id: str | None = None,
    ) -> torch.Tensor:
        """Encode one sentence sequence (GAT path or single-item EEGNet)."""
        if self.config.use_eegnet:
            if eeg is None:
                raise ValueError("EEGNet frontend requires eeg.")
            if eeg.dim() == 3:
                eeg_b = eeg.unsqueeze(0)
            else:
                eeg_b = eeg
            lengths = torch.tensor([eeg_b.size(1)], device=eeg_b.device)
            words = self.encode_eegnet_words(
                eeg_b, lengths, [subject_id or ""]
            )
            if self.config.mean_pool_mlp:
                return self._encode_mean_pool_mlp(words, lengths).squeeze(0)
            if self.temporal_transformer is None or self.brain_qformer is None:
                raise RuntimeError("Temporal Transformer / Q-Former are not constructed.")
            h_ctx = self.temporal_transformer(words)
            return self.brain_qformer(h_ctx).squeeze(0)

        if self.config.use_cnn_frontend:
            if eeg is None or bandpowers is None:
                raise ValueError("CNN frontend requires eeg and bandpowers tensors.")
            node_features = self.build_node_features(eeg, bandpowers)
        elif node_features is None:
            raise ValueError("node_features required when CNN frontend is disabled.")
        if self.gat_encoder is None:
            raise RuntimeError("GAT encoder is not constructed on the EEGNet path.")

        h_seq = self.gat_encoder.encode_sequence(node_features, adjacency)
        h_ctx = self.temporal_transformer(h_seq)
        return self.brain_qformer(h_ctx)

    def forward(
        self,
        node_features: torch.Tensor | None,
        adjacency: torch.Tensor,
        lengths: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        eeg: torch.Tensor | None = None,
        bandpowers: torch.Tensor | None = None,
        subject_ids: list[str] | None = None,
    ) -> torch.Tensor:
        """
        Returns:
            L2-normalized brain embeddings of shape (B, out_dim).
        """
        if self.config.use_eegnet:
            if eeg is None:
                raise ValueError("EEGNet frontend requires eeg.")
            if subject_ids is None:
                subject_ids = [""] * int(eeg.size(0))
            words = self.encode_eegnet_words(eeg, lengths, subject_ids)
            if self.config.mean_pool_mlp:
                return self._encode_mean_pool_mlp(words, lengths)
            if self.temporal_transformer is None or self.brain_qformer is None:
                raise RuntimeError("Temporal Transformer / Q-Former are not constructed.")
            if key_padding_mask is None:
                t_max = eeg.size(1)
                key_padding_mask = torch.arange(t_max, device=eeg.device).unsqueeze(0) >= lengths.unsqueeze(1)
            h_ctx = self.temporal_transformer(words, key_padding_mask=key_padding_mask)
            return self.brain_qformer(h_ctx, key_padding_mask=key_padding_mask)

        batch_size = adjacency.size(0)
        embeddings: list[torch.Tensor] = []

        for batch_idx in range(batch_size):
            seq_len = int(lengths[batch_idx].item())
            sample_adj = adjacency[batch_idx, :seq_len]
            if self.config.use_cnn_frontend:
                assert eeg is not None and bandpowers is not None
                embeddings.append(
                    self.encode_sample(
                        None,
                        sample_adj,
                        eeg=eeg[batch_idx, :seq_len],
                        bandpowers=bandpowers[batch_idx, :seq_len],
                    )
                )
            else:
                assert node_features is not None
                embeddings.append(
                    self.encode_sample(node_features[batch_idx, :seq_len], sample_adj)
                )

        return torch.stack(embeddings, dim=0)
