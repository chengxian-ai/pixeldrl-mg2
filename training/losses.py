"""Auxiliary losses (currently just soft Dice).

Not used in the paper's default training, but available as an additional
warm-up loss for the optimisation extension where we mix supervised + RL.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def auxiliary_dice_loss(probs: torch.Tensor, gt: torch.Tensor,
                        eps: float = 1e-6) -> torch.Tensor:
    """probs: [B, 1, H, W] in [0,1]; gt: [B, 1, H, W] binary."""
    num = 2 * (probs * gt).sum(dim=(1, 2, 3)) + eps
    den = probs.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3)) + eps
    return 1 - (num / den).mean()
