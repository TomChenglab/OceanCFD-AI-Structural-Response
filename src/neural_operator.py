from __future__ import annotations

import torch
from torch import nn


class CrossAttentionNeuralOperatorBlock(nn.Module):
    """Map CFD field tokens to structural response query tokens."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_1 = nn.LayerNorm(hidden_dim)
        self.norm_2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )

    def forward(
        self,
        query_tokens: torch.Tensor,
        field_tokens: torch.Tensor,
        cfd_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, steps, num_query, hidden = query_tokens.shape
        num_cfd = field_tokens.shape[2]
        q = query_tokens.reshape(bsz * steps, num_query, hidden)
        kv = field_tokens.reshape(bsz * steps, num_cfd, hidden)
        key_padding_mask = None
        if cfd_mask is not None:
            key_padding_mask = (~cfd_mask.bool())[:, None, :].expand(bsz, steps, num_cfd).reshape(bsz * steps, num_cfd)

        attended, attention = self.cross_attention(
            q,
            kv,
            kv,
            key_padding_mask=key_padding_mask,
            need_weights=return_attention,
            average_attn_weights=True,
        )
        out = self.norm_1(q + attended)
        out = self.norm_2(out + self.ffn(out))
        out = out.reshape(bsz, steps, num_query, hidden)
        if attention is not None:
            attention = attention.reshape(bsz, steps, num_query, num_cfd)
        return out, attention
