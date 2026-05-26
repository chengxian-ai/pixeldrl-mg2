"""Reward functions for PixelDRL-MG.

Paper (Eq. 12):
    r^(t) = ||f^(t-1) - G||^2 - ||f^(t) - G||^2

That is, the *improvement* in squared error from one step to the next is
distributed back to each pixel as a positive reward (negative if it got worse).
This is a per-pixel signal because the squared error is taken element-wise.

We additionally provide a *composite* reward that goes beyond the paper:
    r = w_l2  * (delta squared error)            # paper term
      + w_dc  * (delta Dice gain)                # global structural feedback
      + w_b   * (boundary-aware delta)           # rewards getting boundaries right
      - cost                                     # small per-step cost for efficiency
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F


# ---- low-level differentiable building blocks ------------------------------

def _per_image_dice(pred: torch.Tensor, gt: torch.Tensor,
                    eps: float = 1e-6) -> torch.Tensor:
    """Per-image Dice in [0, 1]. Inputs are [B, 1, H, W] in {0,1} or [0,1]."""
    dims = (1, 2, 3)
    num = 2.0 * (pred * gt).sum(dim=dims) + eps
    den = pred.sum(dim=dims) + gt.sum(dim=dims) + eps
    return num / den


def _boundary_map(mask: torch.Tensor) -> torch.Tensor:
    """Cheap differentiable boundary extraction via |mask - avgpool(mask)|."""
    pooled = F.avg_pool2d(mask, kernel_size=3, stride=1, padding=1)
    return (mask - pooled).abs()


# ---- reward configuration --------------------------------------------------


@dataclass
class RewardConfig:
    type: str = "composite"           # 'paper_l2' | 'composite'
    l2_weight: float = 1.0
    dice_weight: float = 0.5
    boundary_weight: float = 0.5
    step_cost: float = 0.001
    normalize: bool = True


# ---- reward callable -------------------------------------------------------


class _RewardFn:
    """Returns a per-pixel reward map [B, 1, H, W]."""

    def __init__(self, cfg: RewardConfig):
        self.cfg = cfg

    def __call__(self, prev_mask: torch.Tensor, new_mask: torch.Tensor,
                 gt: torch.Tensor) -> torch.Tensor:
        # ---- paper term: improvement in per-pixel squared error ----
        prev_err = (prev_mask - gt) ** 2
        new_err = (new_mask - gt) ** 2
        r_l2 = prev_err - new_err  # positive when error decreased

        if self.cfg.type == "paper_l2":
            r = self.cfg.l2_weight * r_l2
            if self.cfg.normalize:
                r = self._normalize(r)
            return r

        # ---- composite ----
        # Per-image Dice gain, broadcast back to each pixel (small uniform bonus
        # if we improved Dice from t-1 to t).
        dice_prev = _per_image_dice(prev_mask, gt)
        dice_new = _per_image_dice(new_mask, gt)
        dice_gain = (dice_new - dice_prev).view(-1, 1, 1, 1)
        r_dc = dice_gain.expand_as(r_l2)

        # Boundary-aware term: bigger weight on boundary pixels of the GT.
        gt_boundary = _boundary_map(gt)
        # Normalise so the average boundary weight is ~1.
        bnd_w = gt_boundary / (gt_boundary.mean(dim=(2, 3), keepdim=True) + 1e-6)
        r_bnd = bnd_w * r_l2

        # Per-step efficiency cost (broadcast to all pixels).
        cost = torch.full_like(r_l2, self.cfg.step_cost)

        r = (self.cfg.l2_weight * r_l2
             + self.cfg.dice_weight * r_dc
             + self.cfg.boundary_weight * r_bnd
             - cost)

        if self.cfg.normalize:
            r = self._normalize(r)
        return r

    @staticmethod
    def _normalize(r: torch.Tensor) -> torch.Tensor:
        # Per-image standardisation. Stops a few extreme pixels from dominating
        # the policy gradient. Crucial in mixed precision.
        mean = r.mean(dim=(1, 2, 3), keepdim=True)
        std = r.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
        return (r - mean) / std


def build_reward_fn(cfg: RewardConfig) -> Callable:
    return _RewardFn(cfg)
