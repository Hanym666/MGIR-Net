"""Ingredient reliability scoring and weighted pooling."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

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
        return_components: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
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

        if return_components:
            return logits, {
                "text_score": text_score.masked_fill(pad_mask, 0.0),
                "visual_score": visual_score.masked_fill(pad_mask, 0.0),
                "task_relevance": task_relevance.masked_fill(pad_mask.unsqueeze(-1), 0.0),
            }
        return logits
