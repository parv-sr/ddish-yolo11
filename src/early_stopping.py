"""Epoch-level early stopping on held-out validation loss.

An improved score must decrease by more than min_delta. Patience
counts consecutive epochs without such an improvement. Patience zero
disables stopping while retaining best-checkpoint selection.

The scalar state is saved in the training checkpoint for safe resume.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class EarlyStopping:
    patience: int = 0
    min_delta: float = 0.0
    best: float = float("inf")
    bad_epochs: int = 0

    def __post_init__(self) -> None:
        if self.patience < 0:
            raise ValueError("Early stopping patience must be nonnegative")
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("Early stopping min_delta must be finite and nonnegative")
        if self.bad_epochs < 0:
            raise ValueError("Bad-epoch counter must be nonnegative")

    def step(self, val_loss: float) -> tuple[bool, bool]:
        """Return (improved, should_stop)."""
        if not math.isfinite(val_loss):
            raise ValueError("Validation loss must be finite")
        improved = val_loss < self.best - self.min_delta
        if improved:
            self.best = val_loss
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved, bool(self.patience and self.bad_epochs >= self.patience)
