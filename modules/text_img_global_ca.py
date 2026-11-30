"""Shared projection and cross-attention blocks for progressive Text-CA."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextProjection(nn.Module):
    """Project a text vector to the visual channel dimension."""

    def __init__(self, text_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(text_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(self.net(x))


class GlobalTextToImageCALayer(nn.Module):
    """Cross-attend one text query to flattened visual tokens."""

    LOGIT_CAP = 30.0

    def __init__(self, dim: int, num_heads: int = 8, ffn_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_mult, dim),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, visual_tokens: torch.Tensor) -> torch.Tensor:
        output_dtype = query.dtype
        query_norm = self.q_norm(query).float()
        visual_norm = self.kv_norm(visual_tokens).float()

        batch_size, query_length, channels = query_norm.shape
        visual_length = visual_norm.shape[1]
        heads, head_dim = self.num_heads, self.head_dim

        q = self.q_proj(query_norm).view(batch_size, query_length, heads, head_dim).transpose(1, 2)
        k = self.k_proj(visual_norm).view(batch_size, visual_length, heads, head_dim).transpose(1, 2)
        v = self.v_proj(visual_norm).view(batch_size, visual_length, heads, head_dim).transpose(1, 2)

        logits = ((q @ k.transpose(-2, -1)) * self.scale).clamp(
            -self.LOGIT_CAP,
            self.LOGIT_CAP,
        )
        weights = self.attn_drop(F.softmax(logits, dim=-1))
        attended = (weights @ v).transpose(1, 2).reshape(
            batch_size,
            query_length,
            channels,
        )
        query = query + self.out_proj(attended).to(dtype=output_dtype)
        return query + self.ffn(self.ffn_norm(query))
