"""Sequence-only axis-block model with a portable, sparse computation path.

The encoder is a project-specific bidirectional selective diagonal SSM, not
official Mamba. Candidate discovery belongs to the retrieval/routing modules;
this module never forms a length-by-length pair tensor.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .ssm import BidirectionalSSMBlock


class _MaskedPairLayer(nn.Module):

    def __init__(self, hidden: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.mix = nn.Conv1d(hidden, hidden, kernel_size=3, padding=dilation, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        # Mask after normalization as well as after every biased mixing layer.
        z = self.norm(x) * mask
        z = self.mix(z.transpose(1, 2)).transpose(1, 2)
        return (x + self.dropout(F.silu(z))) * mask


class AxisBlockModel(nn.Module):
    """Four-layer bidirectional sequence encoder and masked pair CNN."""

    def __init__(self, cfg):
        super().__init__()
        self.hidden_dim = int(cfg["hidden_dim"])
        self.num_layers = int(cfg["num_layers"])
        self.retrieval_dim = int(cfg["retrieval_dim"])
        self.region_width = 5
        self.vocab_size = int(cfg["vocab_size"])
        dropout = float(cfg.get("dropout", 0.1))
        fine_hidden = int(cfg.get("fine_hidden", 96))
        fine_layers = int(cfg.get("fine_layers", 3))
        if fine_hidden < 1 or fine_layers < 0:
            raise ValueError("fine_hidden must be positive and fine_layers nonnegative")

        self.embedding = nn.Embedding(self.vocab_size, self.hidden_dim)
        self.encoder = nn.ModuleList(
            BidirectionalSSMBlock(
                self.hidden_dim,
                state_dim=int(cfg.get("state_dim", 8)),
                local_kernel=int(cfg.get("local_kernel", 3)),
                dropout=dropout,
            ) for _ in range(self.num_layers))
        self.encoder_norm = nn.LayerNorm(self.hidden_dim)
        self.left_arm = nn.Conv1d(self.hidden_dim, self.retrieval_dim, kernel_size=self.region_width)
        self.right_arm = nn.Conv1d(self.hidden_dim, self.retrieval_dim, kernel_size=self.region_width)
        pair_input_dim = 4 * self.hidden_dim + 4 + 1
        self.pair_projection = nn.Linear(pair_input_dim, fine_hidden)
        self.pair_layers = nn.ModuleList(
            _MaskedPairLayer(fine_hidden, dilation=2**min(layer, 3), dropout=dropout)
            for layer in range(fine_layers))
        self.pair_head = nn.Linear(fine_hidden, 1)

    def _region_arm_features(self, h: Tensor, conv: nn.Conv1d, reverse: bool) -> Tensor:
        if reverse:
            h = h.flip(0)
        x = F.pad(h.transpose(0, 1).unsqueeze(0), (0, self.region_width - 1))
        x = conv(x).squeeze(0).transpose(0, 1)
        return x.flip(0) if reverse else x

    def encode(self, tokens: Tensor) -> dict[str, Tensor]:
        """Encode ``Long[L]`` into h and normalized regional descriptors q/k.

        q/k have shape [L, retrieval_dim]. q_i reads h[i:i+5]; k_j reads
        h[j],h[j-1],...,h[j-4], with zero padding at sequence boundaries.
        q_i dot k_j ranks whether the legal W5(i,j) contains any true pair.
        This regional score does not label the individual pair (i,j) positive.
        No nucleotide identity or minimum-span pairing mask is applied.
        """
        if tokens.ndim != 1 or tokens.dtype != torch.long:
            raise ValueError("tokens must be a one-dimensional torch.long tensor")
        if tokens.numel() and bool(((tokens < 0) | (tokens >= self.vocab_size)).any()):
            raise ValueError("token id is outside the configured vocabulary")
        h = self.embedding(tokens)
        for layer in self.encoder:
            h = layer(h)
        h = self.encoder_norm(h)
        if tokens.numel():
            q = self._region_arm_features(h, self.left_arm, False)
            k = self._region_arm_features(h, self.right_arm, True)
            q, k = F.normalize(q, dim=-1, eps=1e-8), F.normalize(k, dim=-1, eps=1e-8)
        else:
            shape = (0, self.retrieval_dim)
            q, k = h.new_empty(shape) + h.sum() * 0, h.new_empty(shape) + h.sum() * 0
        return {
            "h": h,
            "q": q,
            "k": k,
        }

    def fine_raw(self, encoded: dict[str, Tensor], pairs: Tensor, valid: Tensor) -> Tensor:
        """Score valid candidate pairs with the dilated CNN."""
        h = encoded["h"]
        if pairs.ndim != 3 or pairs.shape[-1] != 2 or valid.shape != pairs.shape[:2]:
            raise ValueError("pairs and valid must have shapes [N,B,2] and [N,B]")
        pairs = pairs.to(device=h.device, dtype=torch.long)
        valid = valid.to(device=h.device, dtype=torch.bool)
        length = h.shape[0]
        if not _trusted(pairs, valid, length):
            edge_pairs = pairs[valid]
            if edge_pairs.numel() and bool(((edge_pairs < 0) | (edge_pairs >= length)).any()):
                raise ValueError("a valid pair index is outside the sequence")
        if pairs.shape[0] == 0 or pairs.shape[1] == 0 or length == 0:
            empty = h.new_full(valid.shape, -1e4) + h.sum() * 0 + self.pair_head.weight.sum() * 0
            return empty
        safe_pairs = pairs.clamp(0, length - 1)
        i, j = safe_pairs[..., 0], safe_pairs[..., 1]
        left, right = h[i], h[j]
        span = (j - i).abs().to(h.dtype)
        denom = max(length - 1, 1)
        geometry = torch.stack((span / denom, torch.log1p(span) / math.log1p(max(length, 1)),
                                i.to(h.dtype) / denom, j.to(h.dtype) / denom),
                               dim=-1)
        # One auxiliary regional score. The endpoint features still resolve
        # the specific pair using the original pair-level fine supervision.
        region_compatibility = (encoded["q"][i] * encoded["k"][j]).sum(-1, keepdim=True)
        pair_features = torch.cat(
            (left, right, left * right, (left - right).abs(), geometry, region_compatibility), dim=-1)
        mask = valid.unsqueeze(-1).to(h.dtype)
        z = F.silu(self.pair_projection(pair_features)) * mask
        for layer in self.pair_layers:
            z = layer(z, mask)
        return self.pair_head(z).squeeze(-1).masked_fill(~valid, -1e4)


def _trusted(pairs, valid, length):
    try:
        return getattr(pairs, '_verified_cpu_geometry',
                       None) == (length, id(valid), pairs._version, valid._version)
    except RuntimeError:
        return False
