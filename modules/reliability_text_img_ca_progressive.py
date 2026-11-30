"""
Progressive reliability-aware text-to-image CA.

At each scale, a text query attends to image tokens and is broadcast back to
the visual features. A scale-specific adapter prepares the query, and the
updated visual features refine the text anchor from coarse to fine (o4 to o1).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from modules.reliability_text_img_ca import reliability_weighted_pool
from modules.text_img_global_ca import GlobalTextToImageCALayer, TextProjection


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
        return_debug: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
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

        if not return_debug:
            return img_out, next_anchor

        return img_out, next_anchor, {
            "adapted_anchor": adapted_anchor,
            "visual_summary": visual_summary,
            "gate": gate,
        }


class FourScaleProgressiveReliabilityTextCA(nn.Module):
    """
    Reliability-aware four-scale text CA with:
      1. scale-specific adapter before TextProjection
      2. progressive anchor update from o4 -> o3 -> o2 -> o1

    The external forward signature accepts four visual scales and ingredient reliability.
    """

    SCALE_ORDER = ("o4", "o3", "o2", "o1")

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
        return_debug: bool = False,
    ):
        anchor = self.pool_ingredients(
            ingredient_vecs=ingredient_vecs,
            ingredient_pad_mask=ingredient_pad_mask,
            reliability_logits=reliability_logits,
        ).to(dtype=o1.dtype)

        anchor_states = [anchor]
        per_scale_debug: Dict[str, Dict[str, torch.Tensor]] = {}

        if return_debug:
            o4, anchor, dbg = self.ca4(o4, anchor, return_debug=True)
            per_scale_debug["o4"] = dbg
            anchor_states.append(anchor)
            o3, anchor, dbg = self.ca3(o3, anchor, return_debug=True)
            per_scale_debug["o3"] = dbg
            anchor_states.append(anchor)
            o2, anchor, dbg = self.ca2(o2, anchor, return_debug=True)
            per_scale_debug["o2"] = dbg
            anchor_states.append(anchor)
            o1, anchor, dbg = self.ca1(o1, anchor, return_debug=True)
            per_scale_debug["o1"] = dbg
            anchor_states.append(anchor)
            return o1, o2, o3, o4, {
                "scale_order": self.SCALE_ORDER,
                "anchor_states": anchor_states,
                "per_scale": per_scale_debug,
            }

        o4, anchor = self.ca4(o4, anchor)
        o3, anchor = self.ca3(o3, anchor)
        o2, anchor = self.ca2(o2, anchor)
        o1, anchor = self.ca1(o1, anchor)
        return o1, o2, o3, o4
