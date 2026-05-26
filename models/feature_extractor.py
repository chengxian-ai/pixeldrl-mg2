"""Half-channel VGG16 feature extractor with dilated convolutions.

Per the paper (Section 3.1.1):
- First 23 layers of VGG16 (conv1-1 .. conv4-3) are used.
- Channel count is halved.
- 3x3 dilated convs replace standard 3x3 convs.
- Three source layers (conv1-2, conv2-2, conv3-3) are concatenated downstream
  (multi-scale features), so we expose them in the output.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class _Cfg:
    """A spec for a sequence of (out_channels) values; 'M' means MaxPool."""
    # Standard VGG16 features layout (conv blocks 1..5). We use up to conv4-3
    # (23 layers including ReLUs and pools = first 4 blocks + 3 convs of block 5
    #  in VGG-16 PyTorch naming). Paper says "conv1-1 to conv4-3", so we stop
    # right before the pool after conv4-3.
    spec_full: Tuple = (64, 64, "M", 128, 128, "M", 256, 256, 256, "M",
                        512, 512, 512)
    # Indices (in spec_full) corresponding to conv1-2, conv2-2, conv3-3
    # (1-based block-conv numbering -> python indices into the conv list).
    source_layers: Tuple = (1, 3, 6)  # conv1-2, conv2-2, conv3-3


class HalfVGG16FeatureExtractor(nn.Module):
    """Backbone that returns three multi-scale feature maps."""

    def __init__(self, in_channels: int = 1, channels_div: int = 2,
                 dilation: int = 1):
        """
        Args:
            in_channels: number of channels in the input image (1 for MRI/CT).
            channels_div: divisor applied to every channel count (paper uses 2).
            dilation: dilation rate for the 3x3 convs (paper mentions dilation
                convs are used in the first 23 layers; we expose this).
        """
        super().__init__()
        self.cfg = _Cfg()
        cur_c = in_channels
        layers: List[nn.Module] = []
        conv_idx = 0
        self._conv_to_layer_idx: List[int] = []  # maps conv index -> layer index

        for v in self.cfg.spec_full:
            if v == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                out_c = max(1, int(v) // channels_div)
                conv = nn.Conv2d(cur_c, out_c, kernel_size=3,
                                 padding=dilation, dilation=dilation)
                layers.append(conv)
                layers.append(nn.ReLU(inplace=True))
                # Record where this *conv* sits in the layers list.
                self._conv_to_layer_idx.append(len(layers) - 2)
                cur_c = out_c
                conv_idx += 1

        self.features = nn.Sequential(*layers)
        # Out channels for each source layer (post-ReLU).
        self._src_layer_positions: List[int] = [
            self._conv_to_layer_idx[i] + 1 for i in self.cfg.source_layers
        ]
        self._src_out_channels: List[int] = []
        cur = in_channels
        idx_into_specs = 0
        for spec in self.cfg.spec_full:
            if spec == "M":
                continue
            out_c = max(1, int(spec) // channels_div)
            if idx_into_specs in self.cfg.source_layers:
                self._src_out_channels.append(out_c)
            cur = out_c
            idx_into_specs += 1

    @property
    def source_out_channels(self) -> List[int]:
        return list(self._src_out_channels)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return a dict with the three source features, plus 'last'."""
        srcs: List[torch.Tensor] = []
        target_positions = set(self._src_layer_positions)
        out = x
        for i, layer in enumerate(self.features):
            out = layer(out)
            if i in target_positions:
                srcs.append(out)
        return {
            "src1": srcs[0],  # conv1-2 (1/1 spatially in our cfg before pool)
            "src2": srcs[1],  # conv2-2
            "src3": srcs[2],  # conv3-3
            "last": out,
        }
