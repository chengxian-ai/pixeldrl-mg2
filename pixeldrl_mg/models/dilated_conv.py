"""Dilated convolution block used inside the policy and value networks.

Per the paper (Section 3.1.3): each layer of both networks uses a 3x3
dilated convolution so that an agent can also see the state of its neighbours.
This is what implements the omega_{i-j} weights in Eq. (8).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DilatedConvBlock(nn.Module):
    """Conv (dilated) -> ReLU -> Conv (dilated) -> ReLU. Channel-preserving."""

    def __init__(self, in_channels: int, out_channels: int,
                 dilation: int = 2, norm: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3,
                      padding=dilation, dilation=dilation, bias=not norm),
        ]
        if norm:
            layers.append(nn.GroupNorm(num_groups=min(8, out_channels),
                                       num_channels=out_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(
            nn.Conv2d(out_channels, out_channels, kernel_size=3,
                      padding=dilation, dilation=dilation, bias=not norm),
        )
        if norm:
            layers.append(nn.GroupNorm(num_groups=min(8, out_channels),
                                       num_channels=out_channels))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)
