"""Compact logging helpers for the training entry point."""

from __future__ import annotations

import argparse
from typing import Mapping, Sequence


def add_logging_arguments(parser: argparse.ArgumentParser) -> None:
    """Register optional diagnostics; noisy outputs stay off by default."""
    group = parser.add_argument_group("logging and diagnostics")
    group.add_argument(
        "--show_progress",
        action="store_true",
        help="show per-batch tqdm progress bars",
    )
    group.add_argument(
        "--verbose_metrics",
        action="store_true",
        help="print detailed reliability, uncertainty, and branch metrics per epoch",
    )
    group.add_argument(
        "--save_ca_vis_every",
        type=int,
        default=0,
        help="save CA visualizations every N epochs (0 disables)",
    )
    group.add_argument(
        "--log_grads_every",
        type=int,
        default=0,
        help="log gradient norms every N epochs (0 disables)",
    )
    group.add_argument(
        "--topk_test_every",
        type=int,
        default=0,
        help="log worst test dishes every N epochs (0 disables)",
    )
    group.add_argument(
        "--topk_test_k",
        type=int,
        default=20,
        help="number of worst test dishes to log when enabled",
    )


def format_epoch_summary(
    *,
    epoch: int,
    total_epochs: int,
    train_metrics: Mapping[str, float],
    test_metrics: Mapping[str, float],
    best_pmae: float,
) -> Sequence[str]:
    """Report aggregate and per-target PMAE for a completed epoch."""
    overview = (
        f"Epoch {epoch + 1}/{total_epochs} | "
        f"train_pmae={train_metrics['pmae_total'] * 100:.2f}% | "
        f"test_pmae={test_metrics['pmae_total'] * 100:.2f}% | "
        f"best_pmae={best_pmae * 100:.2f}%"
    )
    targets = (
        "Targets | "
        f"cal={test_metrics['pmae_calories'] * 100:.2f}% | "
        f"mass={test_metrics['pmae_mass'] * 100:.2f}% | "
        f"fat={test_metrics['pmae_fat'] * 100:.2f}% | "
        f"carb={test_metrics['pmae_carb'] * 100:.2f}% | "
        f"protein={test_metrics['pmae_protein'] * 100:.2f}%"
    )
    return overview, targets
