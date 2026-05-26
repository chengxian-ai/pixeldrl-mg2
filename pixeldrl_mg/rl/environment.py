"""Pixel-level segmentation environment.

State:  current segmentation mask (one channel per image).
Action: per-pixel, in {0 = set_zero (background), 1 = do_nothing (keep)}.
        After the first step, the "kept" pixel keeps whatever value the model
        wrote into it. To produce a binary mask from the initial step, we
        bootstrap by initialising the mask with the policy's positive-class
        probabilities (so "do_nothing" preserves a meaningful value).

The semantics from the paper:
- action 0  -> pixel value set to 0 (declared background)
- action 1  -> "do nothing": preserve the current value (i.e., keep the model
               output for that pixel as the segmented object)

We represent the mask as float in [0, 1] (0 background, 1 object).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class EnvOutput:
    new_mask: torch.Tensor    # [B, 1, H, W] — next state
    reward: torch.Tensor      # [B, 1, H, W] — per-pixel reward
    done: bool                # whether the episode terminated


class PixelSegEnv:
    """Holds (image, gt) and the running segmentation mask.

    The environment is intentionally GPU-resident and fully vectorised — every
    operation is just elementwise tensor math.
    """

    def __init__(self, image: torch.Tensor, gt: torch.Tensor,
                 episode_length: int = 10):
        """
        Args:
            image: [B, C, H, W]
            gt: [B, 1, H, W] binary
            episode_length: t_max in the paper.
        """
        if image.shape[-2:] != gt.shape[-2:]:
            raise ValueError("image and gt must have same spatial size")
        self.image = image
        self.gt = gt.float()
        self.t_max = episode_length
        self.t = 0
        # Initial mask: all foreground (1.0). The paper initialises with the
        # input image, but the action set ({zero, keep}) means starting from
        # all-ones lets the policy quickly suppress background pixels (which is
        # what we observe in the paper's action visualisations).
        self.mask = torch.ones_like(self.gt)
        self.prev_mask = self.mask.clone()

    def reset(self) -> torch.Tensor:
        self.t = 0
        self.mask = torch.ones_like(self.gt)
        self.prev_mask = self.mask.clone()
        return self.mask.clone()

    def step(self, action: torch.Tensor, reward_fn) -> EnvOutput:
        """Apply per-pixel action and compute reward.

        action: [B, 1, H, W] long in {0, 1}
        """
        if action.dtype != torch.long:
            action = action.long()
        self.prev_mask = self.mask
        # action == 0 -> background (set to 0); action == 1 -> keep current value.
        self.mask = self.mask * action.float()
        self.t += 1
        reward = reward_fn(self.prev_mask, self.mask, self.gt)
        done = self.t >= self.t_max
        return EnvOutput(new_mask=self.mask.clone(), reward=reward, done=done)
