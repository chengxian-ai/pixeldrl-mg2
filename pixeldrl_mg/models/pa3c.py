"""Pixel-level Asynchronous Advantage Actor-Critic (PA3C) heads, plus the full
PixelDRL-MG model that wires them up.

Outputs:
- PolicyNetwork: per-pixel action logits, shape [B, A, H, W] (A=2 in paper).
- ValueNetwork:  per-pixel state value, shape [B, 1, H, W].
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import SelfAttentionModule
from .dilated_conv import DilatedConvBlock
from .feature_extractor import HalfVGG16FeatureExtractor


def _resize_to(x: torch.Tensor, hw: Tuple[int, int]) -> torch.Tensor:
    if x.shape[-2:] == hw:
        return x
    return F.interpolate(x, size=hw, mode="bilinear", align_corners=False)


class _Head(nn.Module):
    """Shared head pattern: 2x dilated conv blocks + 1x1 to output channels."""

    def __init__(self, in_channels: int, out_channels: int,
                 hidden: int = 64, dilation: int = 2):
        super().__init__()
        self.body = nn.Sequential(
            DilatedConvBlock(in_channels, hidden, dilation=dilation),
            DilatedConvBlock(hidden, hidden, dilation=dilation),
        )
        self.out = nn.Conv2d(hidden, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.body(x))


class PolicyNetwork(nn.Module):
    """Pi(a|s) — per-pixel categorical over `num_actions` actions."""

    def __init__(self, in_channels: int, num_actions: int = 2,
                 hidden: int = 64, dilation: int = 2):
        super().__init__()
        self.head = _Head(in_channels, num_actions, hidden=hidden,
                          dilation=dilation)
        self.num_actions = num_actions

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        return self.head(fused)  # logits


class ValueNetwork(nn.Module):
    """V(s) — per-pixel scalar value."""

    def __init__(self, in_channels: int, hidden: int = 64, dilation: int = 2):
        super().__init__()
        self.head = _Head(in_channels, 1, hidden=hidden, dilation=dilation)

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        return self.head(fused)  # [B, 1, H, W]


class PixelDRLMG(nn.Module):
    """End-to-end PixelDRL-MG model.

    Forward:
        image: [B, in_channels, H, W]
        current_mask: [B, 1, H, W] in {0, 1} — the current segmentation state s^(t)

    Returns:
        policy_logits: [B, A, H, W]
        value:         [B, 1, H, W]
    """

    def __init__(self, in_channels: int = 1, num_actions: int = 2,
                 channels_div: int = 2, sam_enabled: bool = True,
                 dc_dilation: int = 2, head_hidden: int = 64):
        super().__init__()
        # Input is the original image concatenated with the current mask state.
        feat_in = in_channels + 1
        self.backbone = HalfVGG16FeatureExtractor(
            in_channels=feat_in, channels_div=channels_div, dilation=1)
        # Sum of source channels (we upsample srcs to a common spatial size).
        self.src_channels = self.backbone.source_out_channels  # [c1, c2, c3]
        fused_c = sum(self.src_channels)

        self.sam = SelfAttentionModule(fused_c) if sam_enabled else nn.Identity()

        self.policy = PolicyNetwork(fused_c, num_actions=num_actions,
                                    hidden=head_hidden, dilation=dc_dilation)
        self.value = ValueNetwork(fused_c, hidden=head_hidden,
                                  dilation=dc_dilation)

        self.num_actions = num_actions

    def _fuse(self, feats) -> torch.Tensor:
        target_hw = feats["src1"].shape[-2:]
        s1 = feats["src1"]
        s2 = _resize_to(feats["src2"], target_hw)
        s3 = _resize_to(feats["src3"], target_hw)
        return torch.cat([s1, s2, s3], dim=1)

    def forward(self, image: torch.Tensor,
                current_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute per-pixel policy logits and value at full input resolution."""
        target_hw = image.shape[-2:]
        x = torch.cat([image, current_mask], dim=1)
        feats = self.backbone(x)
        fused = self._fuse(feats)
        fused = self.sam(fused)
        logits = self.policy(fused)
        value = self.value(fused)
        logits = _resize_to(logits, target_hw)
        value = _resize_to(value, target_hw)
        return logits, value
