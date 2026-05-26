"""Synthetic shape dataset for smoke tests.

Generates random images with one bright blob (the "lesion") on a noisy
background. The mask is the blob region. No external data required.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch.utils.data import Dataset


class SyntheticShapesDataset(Dataset):
    def __init__(self, n_samples: int = 200, image_size: int = 128,
                 in_channels: int = 1, seed: int = 0,
                 transform: Optional[object] = None):
        self.n = n_samples
        self.s = image_size
        self.c = in_channels
        self.transform = transform
        self._g = torch.Generator().manual_seed(seed)
        # Pre-generate sample specs so dataset is deterministic.
        self._specs = []
        for _ in range(self.n):
            cx = torch.randint(self.s // 4, 3 * self.s // 4, (1,), generator=self._g).item()
            cy = torch.randint(self.s // 4, 3 * self.s // 4, (1,), generator=self._g).item()
            rx = torch.randint(self.s // 10, self.s // 5, (1,), generator=self._g).item()
            ry = torch.randint(self.s // 10, self.s // 5, (1,), generator=self._g).item()
            theta = torch.rand((1,), generator=self._g).item() * math.pi
            self._specs.append((cx, cy, rx, ry, theta))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        cx, cy, rx, ry, theta = self._specs[idx]
        ys, xs = torch.meshgrid(
            torch.arange(self.s, dtype=torch.float32),
            torch.arange(self.s, dtype=torch.float32),
            indexing="ij",
        )
        x_centered = xs - cx
        y_centered = ys - cy
        # Rotated ellipse.
        x_rot = x_centered * math.cos(theta) + y_centered * math.sin(theta)
        y_rot = -x_centered * math.sin(theta) + y_centered * math.cos(theta)
        mask = ((x_rot / rx) ** 2 + (y_rot / ry) ** 2 <= 1.0).float()

        # Image: bright blob on noisy bg.
        noise = torch.randn(self.s, self.s) * 0.1
        img = 0.2 + noise + mask * 0.6
        img = img.clamp(0, 1).unsqueeze(0)
        if self.c == 3:
            img = img.repeat(3, 1, 1)
        mask = mask.unsqueeze(0)

        if self.transform is not None:
            img, mask = self.transform(img, mask)
        return img, mask
