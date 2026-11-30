"""Coarse-Grained Ingredient Reasoning Module (CGIRM)."""

from __future__ import annotations

from typing import Optional, Tuple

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


def reliability_weighted_pool(
    vecs: torch.Tensor,
    pad_mask: torch.Tensor,
    reliability_logits: torch.Tensor,
    tau: float = 1.0,
) -> torch.Tensor:
    """
    Reliability-weighted pooling over ingredient tokens.

    Args:
        vecs: [B, N, D]
        pad_mask: [B, N] bool, True means PAD/ignore
        reliability_logits: [B, N], larger means more trusted
        tau: softmax temperature

    Returns:
        [B, D] pooled ingredient representation
    """
    if vecs.ndim != 3:
        raise ValueError(f"vecs must be [B, N, D], got shape={tuple(vecs.shape)}")
    if pad_mask.ndim != 2:
        raise ValueError(f"pad_mask must be [B, N], got shape={tuple(pad_mask.shape)}")
    if reliability_logits.ndim != 2:
        raise ValueError(
            f"reliability_logits must be [B, N], got shape={tuple(reliability_logits.shape)}"
        )
    if vecs.shape[:2] != pad_mask.shape or vecs.shape[:2] != reliability_logits.shape:
        raise ValueError(
            "vecs, pad_mask, and reliability_logits must agree on batch/token dimensions"
        )
    if tau <= 0:
        raise ValueError(f"tau must be > 0, got {tau}")

    valid = ~pad_mask
    valid_f = valid.to(vecs.dtype)
    # Guard against rows where ALL tokens are padded: softmax(all -inf) = NaN.
    all_padded = pad_mask.all(dim=1)  # [B]
    masked_logits = reliability_logits.masked_fill(~valid, float("-inf"))
    # For all-padded rows, replace -inf with 0 so softmax gives uniform (safe);
    # these weights will be zeroed out by valid_f anyway.
    if all_padded.any():
        masked_logits = masked_logits.masked_fill(all_padded.unsqueeze(1), 0.0)
    weights = torch.softmax(masked_logits / tau, dim=1)
    weights = weights * valid_f
    denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    weights = weights / denom
    return torch.sum(vecs * weights.unsqueeze(-1), dim=1)


class IngredientReliabilityMLP(nn.Module):
    """
    Reliability scorer with three explicit signals:
    - text coherence
    - visual support
    - task relevance
    """

    def __init__(
        self,
        in_dim: int,
        visual_dim: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.0,
        num_tasks: int = 5,
    ):
        super().__init__()
        hidden = hidden_dim or in_dim
        vdim = visual_dim or in_dim
        self.visual_proj = nn.Sequential(
            nn.Linear(vdim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, in_dim),
        )
        self.text_score = nn.Sequential(
            nn.Linear(in_dim * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.visual_score = nn.Sequential(
            nn.Linear(in_dim * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.task_head = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_tasks),
        )
        self.final_head = nn.Sequential(
            nn.Linear(num_tasks + 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    @staticmethod
    def _masked_mean(x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        valid = (~pad_mask).unsqueeze(-1).to(x.dtype)
        count = valid.sum(dim=1).clamp(min=1.0)
        return (x * valid).sum(dim=1) / count

    def forward(
        self,
        x: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
        visual_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, N, D]
            pad_mask: [B, N] bool
            visual_context: [B, C]
        Returns:
            [B, N] reliability logits
        """
        if x.ndim != 3:
            raise ValueError(f"x must be [B, N, D], got shape={tuple(x.shape)}")

        b, n, _ = x.shape
        if pad_mask is None:
            pad_mask = torch.zeros(b, n, dtype=torch.bool, device=x.device)
        if pad_mask.shape != x.shape[:2]:
            raise ValueError(f"pad_mask must be [B, N], got shape={tuple(pad_mask.shape)}")

        text_context = self._masked_mean(x, pad_mask).unsqueeze(1).expand(-1, n, -1)
        text_score = self.text_score(torch.cat([x, text_context], dim=-1)).squeeze(-1)

        if visual_context is None:
            visual_context = self._masked_mean(x, pad_mask)
        if visual_context.ndim != 2 or visual_context.shape[0] != b:
            raise ValueError(
                f"visual_context must be [B, C], got shape={tuple(visual_context.shape)}"
            )
        visual_context = self.visual_proj(visual_context).unsqueeze(1).expand(-1, n, -1)
        visual_score = self.visual_score(torch.cat([x, visual_context], dim=-1)).squeeze(-1)

        task_relevance = self.task_head(x)
        final_in = torch.cat(
            [text_score.unsqueeze(-1), visual_score.unsqueeze(-1), task_relevance], dim=-1
        )
        logits = self.final_head(final_in).squeeze(-1)
        logits = logits.masked_fill(pad_mask, float("-inf"))
        return logits


class ScaleTextAdapter(nn.Module):
    """Scale-specific transform in text space before projection to query space."""

    def __init__(self, text_dim: int):
        super().__init__()
        self.linear = nn.Linear(text_dim, text_dim)
        self.norm = nn.LayerNorm(text_dim)

    def forward(self, anchor: torch.Tensor) -> torch.Tensor:
        return self.norm(self.linear(anchor))


class VisualSummaryProjector(nn.Module):
    """Project the updated image feature back to text space for anchor update."""

    def __init__(self, img_channels: int, text_dim: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Linear(img_channels, text_dim),
            nn.GELU(),
            nn.Linear(text_dim, text_dim),
        )
        self.norm = nn.LayerNorm(text_dim)

    def forward(self, img_feat: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(img_feat).flatten(1)
        return self.norm(self.proj(pooled))


class AnchorUpdateGate(nn.Module):
    """Predict a per-dimension update gate for the progressive text anchor."""

    def __init__(self, text_dim: int):
        super().__init__()
        self.net = nn.Linear(text_dim * 2, text_dim)

    def forward(self, prev_anchor: torch.Tensor, visual_summary: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(torch.cat([prev_anchor, visual_summary], dim=-1)))


class ProgressiveSingleScaleGlobalTextCA(nn.Module):
    """
    One scale of the progressive text CA.

    It keeps the original single-query image cross-attention, then extracts a
    visual summary from the updated feature map to refresh the global text
    anchor for the next scale.
    """

    def __init__(
        self,
        text_dim: int,
        img_channels: int,
        num_heads: int = 8,
        num_layers: int = 2,
        ffn_mult: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.adapter = ScaleTextAdapter(text_dim)
        self.proj = TextProjection(text_dim, img_channels)
        self.layers = nn.ModuleList(
            [
                GlobalTextToImageCALayer(
                    dim=img_channels,
                    num_heads=num_heads,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.visual_to_text = VisualSummaryProjector(img_channels, text_dim)
        self.anchor_gate = AnchorUpdateGate(text_dim)
        self.anchor_norm = nn.LayerNorm(text_dim)

    def forward(
        self,
        img_feat: torch.Tensor,
        prev_anchor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, _, _ = img_feat.shape

        adapted_anchor = self.adapter(prev_anchor)
        q = self.proj(adapted_anchor).unsqueeze(1).to(dtype=img_feat.dtype)
        kv = img_feat.flatten(2).transpose(1, 2)

        for layer in self.layers:
            q = layer(q, kv)

        residual = q.transpose(1, 2).reshape(b, c, 1, 1)
        img_out = img_feat + residual

        visual_summary = self.visual_to_text(img_out).to(dtype=prev_anchor.dtype)
        gate = self.anchor_gate(prev_anchor, visual_summary).to(dtype=prev_anchor.dtype)
        next_anchor = self.anchor_norm((1.0 - gate) * prev_anchor + gate * visual_summary)

        return img_out, next_anchor


class FourScaleProgressiveReliabilityTextCA(nn.Module):
    """
    Reliability-aware four-scale text CA with:
      1. scale-specific adapter before TextProjection
      2. progressive anchor update from o4 -> o3 -> o2 -> o1

    The external forward signature accepts four visual scales and ingredient reliability.
    """

    def __init__(
        self,
        text_dim: int,
        c1: int,
        c2: int,
        c3: int,
        c4: int,
        num_heads: int = 8,
        num_layers: int = 2,
        ffn_mult: int = 4,
        dropout: float = 0.0,
        reliability_tau: float = 1.0,
    ):
        super().__init__()
        self.ca1 = ProgressiveSingleScaleGlobalTextCA(
            text_dim, c1, num_heads, num_layers, ffn_mult, dropout
        )
        self.ca2 = ProgressiveSingleScaleGlobalTextCA(
            text_dim, c2, num_heads, num_layers, ffn_mult, dropout
        )
        self.ca3 = ProgressiveSingleScaleGlobalTextCA(
            text_dim, c3, num_heads, num_layers, ffn_mult, dropout
        )
        self.ca4 = ProgressiveSingleScaleGlobalTextCA(
            text_dim, c4, num_heads, num_layers, ffn_mult, dropout
        )
        self.reliability_tau = float(reliability_tau)

    @staticmethod
    def mean_pool(vecs: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        valid = ~pad_mask
        count = valid.sum(dim=1, keepdim=True).clamp(min=1)
        vecs_masked = vecs * valid.unsqueeze(-1).to(vecs.dtype)
        return vecs_masked.sum(dim=1) / count.to(vecs.dtype)

    def pool_ingredients(
        self,
        ingredient_vecs: torch.Tensor,
        ingredient_pad_mask: torch.Tensor,
        reliability_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if reliability_logits is None:
            return self.mean_pool(ingredient_vecs, ingredient_pad_mask)
        return reliability_weighted_pool(
            ingredient_vecs,
            ingredient_pad_mask,
            reliability_logits,
            tau=self.reliability_tau,
        )

    def forward(
        self,
        o1: torch.Tensor,
        o2: torch.Tensor,
        o3: torch.Tensor,
        o4: torch.Tensor,
        ingredient_vecs: torch.Tensor,
        ingredient_pad_mask: torch.Tensor,
        reliability_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        anchor = self.pool_ingredients(
            ingredient_vecs=ingredient_vecs,
            ingredient_pad_mask=ingredient_pad_mask,
            reliability_logits=reliability_logits,
        ).to(dtype=o1.dtype)

        o4, anchor = self.ca4(o4, anchor)
        o3, anchor = self.ca3(o3, anchor)
        o2, anchor = self.ca2(o2, anchor)
        o1, anchor = self.ca1(o1, anchor)
        return o1, o2, o3, o4
