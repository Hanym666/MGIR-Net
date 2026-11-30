from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_mean(x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
    valid = (~pad_mask).unsqueeze(-1).to(x.dtype)
    denom = valid.sum(dim=1).clamp_min(1.0)
    return (x * valid).sum(dim=1) / denom


def _masked_scalar_stats(
    x: torch.Tensor,
    pad_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid = (~pad_mask).to(x.dtype)
    count = valid.sum(dim=1).clamp_min(1.0)
    mean = (x * valid).sum(dim=1) / count
    var = (((x - mean.unsqueeze(1)) * valid) ** 2).sum(dim=1) / count
    std = torch.sqrt(var + 1e-8)
    x_min = x.masked_fill(pad_mask, float("inf")).amin(dim=1)
    x_max = x.masked_fill(pad_mask, float("-inf")).amax(dim=1)
    x_min = torch.where(torch.isfinite(x_min), x_min, torch.zeros_like(x_min))
    x_max = torch.where(torch.isfinite(x_max), x_max, torch.zeros_like(x_max))
    return mean.mean(), std.mean(), torch.stack([x_min.mean(), x_max.mean()])


class DishResidualCorrectionHead(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 5),
        )
        last = self.net[-1]
        if isinstance(last, nn.Linear):
            nn.init.normal_(last.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(last.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VisibleHiddenCorrectionBranch(nn.Module):
    """
    Ingredient-conditioned visible/hidden evidence branch without shared fixed slots.

    Forward signature is kept compatible with existing training scripts:
    delta, aux = branch(o4, ingredient_vecs, ingredient_pad_mask)
    """

    def __init__(
        self,
        text_dim: int = 512,
        img_dim: int = 1536,
        slot_dim: int = 512,
        num_visible_slots: int = 8,  # kept for constructor compatibility
        num_hidden_slots: int = 4,  # kept for constructor compatibility
        num_heads: int = 8,  # kept for constructor compatibility
        hidden_dim: int = 512,
        dropout: float = 0.1,
        slot_temperature: float = 0.7,
        gate_temperature: float = 0.7,
        gate_std_target: float = 0.10,
    ):
        super().__init__()
        self.slot_temperature = float(max(slot_temperature, 1e-4))
        self.gate_temperature = float(max(gate_temperature, 1e-4))
        self.gate_std_target = float(max(gate_std_target, 0.0))

        self.img_token_proj = nn.Sequential(
            nn.Linear(img_dim, slot_dim),
            nn.GELU(),
            nn.LayerNorm(slot_dim),
        )
        self.ing_query_proj = nn.Sequential(
            nn.Linear(text_dim, slot_dim),
            nn.GELU(),
            nn.LayerNorm(slot_dim),
        )

        self.text_global_proj = nn.Sequential(
            nn.Linear(text_dim, slot_dim),
            nn.GELU(),
            nn.LayerNorm(slot_dim),
        )
        self.dish_global_proj = nn.Sequential(
            nn.Linear(img_dim, slot_dim),
            nn.GELU(),
            nn.LayerNorm(slot_dim),
        )

        self.hidden_builder = nn.Sequential(
            nn.Linear(text_dim + slot_dim + slot_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, slot_dim),
            nn.LayerNorm(slot_dim),
        )

        self.gate_net = nn.Sequential(
            nn.Linear(text_dim + slot_dim + slot_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

        self.correction_head = DishResidualCorrectionHead(
            feature_dim=slot_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(
        self,
        o4: torch.Tensor,
        ingredient_vecs: torch.Tensor,
        ingredient_pad_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_tokens = o4.flatten(2).transpose(1, 2)
        img_tokens = self.img_token_proj(img_tokens)

        text_global_raw = _masked_mean(ingredient_vecs, ingredient_pad_mask)
        dish_global_raw = o4.flatten(2).mean(dim=-1)
        text_global = self.text_global_proj(text_global_raw)
        dish_global = self.dish_global_proj(dish_global_raw)

        ing_query = self.ing_query_proj(ingredient_vecs)
        attn_logits = torch.einsum("bnd,bmd->bnm", ing_query, img_tokens) / math.sqrt(max(img_tokens.size(-1), 1))
        vis_assign = torch.softmax(attn_logits / self.slot_temperature, dim=-1)
        vis_feat = torch.einsum("bnm,bmd->bnd", vis_assign, img_tokens)

        n = ingredient_vecs.size(1)
        text_expand = text_global.unsqueeze(1).expand(-1, n, -1)
        dish_expand = dish_global.unsqueeze(1).expand(-1, n, -1)
        hid_feat = self.hidden_builder(torch.cat([ingredient_vecs, text_expand, dish_expand], dim=-1))

        gate_logits = self.gate_net(torch.cat([ingredient_vecs, vis_feat, hid_feat], dim=-1))
        gate_probs = torch.softmax(gate_logits / self.gate_temperature, dim=-1)
        gate = gate_probs[..., :1]

        ingredient_features = gate_probs[..., :1] * vis_feat + gate_probs[..., 1:] * hid_feat
        ingredient_features = ingredient_features.masked_fill(ingredient_pad_mask.unsqueeze(-1), 0.0)

        vh_global = _masked_mean(ingredient_features, ingredient_pad_mask)
        delta = self.correction_head(vh_global)

        gate_values = gate.squeeze(-1)
        gate_mean, gate_std, gate_minmax = _masked_scalar_stats(gate_values, ingredient_pad_mask)
        gate_dispersion_loss = F.relu(gate_values.new_tensor(self.gate_std_target) - gate_std).pow(2)

        valid = (~ingredient_pad_mask).to(vis_assign.dtype)
        valid_count = valid.sum().clamp_min(1.0)

        vis_entropy = -(vis_assign.clamp_min(1e-8).log() * vis_assign).sum(dim=-1)
        vis_entropy = (vis_entropy * valid).sum() / valid_count

        gate_entropy = -(gate_probs.clamp_min(1e-8).log() * gate_probs).sum(dim=-1)
        gate_entropy = (gate_entropy * valid).sum() / valid_count

        visible_usage = (vis_assign * valid.unsqueeze(-1)).sum(dim=(0, 1)) / valid_count
        hidden_usage = gate_probs[..., 1]
        hidden_usage = (hidden_usage * valid).sum().unsqueeze(0) / valid_count

        hidden_assign = gate_probs[..., 1:].contiguous()

        aux = {
            "ingredient_features": ingredient_features,
            "vh_global": vh_global,
            "visible_slots": img_tokens,
            "hidden_slots": dish_global.unsqueeze(1),
            "visible_assign": vis_assign,
            "hidden_assign": hidden_assign,
            "visible_slot_usage": visible_usage / visible_usage.sum().clamp_min(1e-8),
            "hidden_slot_usage": hidden_usage / hidden_usage.sum().clamp_min(1e-8),
            "visible_entropy": vis_entropy,
            "hidden_entropy": gate_entropy,
            "slot_entropy_loss": vis_entropy + gate_entropy,
            "gate": gate,
            "gate_probs": gate_probs,
            "gate_logits": gate_logits,
            "gate_dispersion_loss": gate_dispersion_loss,
            "slot_diversity_loss": ingredient_features.new_zeros(()),
            "slot_inter_loss": ingredient_features.new_zeros(()),
            "delta_l2_loss": delta.pow(2).mean(),
            "gate_mean": gate_mean,
            "gate_std": gate_std,
            "gate_min": gate_minmax[0],
            "gate_max": gate_minmax[1],
            "gate_logits_mean": gate_logits.mean(),
            "delta_abs_mean": delta.abs().mean(),
        }
        return delta, aux
