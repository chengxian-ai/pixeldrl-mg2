"""Self-Attention Module (SAM) — captures long-range global dependencies.

Per the paper (Eq. 1):
    M_att = Softmax(W ⊗ f_att + f_att)

We implement a lightweight non-local-style attention: 1x1 conv to compute a
key map, add residual, softmax across spatial dims, and apply to the input as
a gating attention map.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionModule(nn.Module):
    """Plug-and-play SAM block.

    The paper describes a simple form: a 1x1 conv followed by a residual add
    and a softmax to produce an attention map. We additionally project the
    output back so the channel count is preserved (drop-in module).
    """

    def __init__(self, in_channels: int, reduction: int = 4):
        super().__init__()
        mid = max(1, in_channels // reduction)
        self.q = nn.Conv2d(in_channels, mid, kernel_size=1, bias=False)
        self.k = nn.Conv2d(in_channels, mid, kernel_size=1, bias=False)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))  # learned residual scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q = self.q(x).view(b, -1, h * w).permute(0, 2, 1)   # [B, HW, C']
        k = self.k(x).view(b, -1, h * w)                    # [B, C', HW]
        attn = torch.softmax(q @ k / (k.shape[1] ** 0.5), dim=-1)  # [B, HW, HW]
        v = self.v(x).view(b, c, h * w)                     # [B, C, HW]
        out = (v @ attn.transpose(1, 2)).view(b, c, h, w)
        out = self.proj(out)
        return self.gamma * out + x
