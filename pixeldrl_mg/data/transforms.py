"""Minimal medical-image augmentations. We avoid heavy deps so the package can
be installed without albumentations / nibabel for the smoke test.
"""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F


def random_flip(image: torch.Tensor, mask: torch.Tensor):
    if random.random() < 0.5:
        image = torch.flip(image, dims=[-1])
        mask = torch.flip(mask, dims=[-1])
    if random.random() < 0.5:
        image = torch.flip(image, dims=[-2])
        mask = torch.flip(mask, dims=[-2])
    return image, mask


def random_rot90(image: torch.Tensor, mask: torch.Tensor):
    k = random.choice([0, 1, 2, 3])
    if k:
        image = torch.rot90(image, k=k, dims=(-2, -1))
        mask = torch.rot90(mask, k=k, dims=(-2, -1))
    return image, mask


def resize(image: torch.Tensor, mask: torch.Tensor, size: int):
    image = F.interpolate(image.unsqueeze(0), size=(size, size),
                          mode="bilinear", align_corners=False).squeeze(0)
    mask = F.interpolate(mask.unsqueeze(0), size=(size, size),
                         mode="nearest").squeeze(0)
    return image, mask


def normalize_image(x: torch.Tensor) -> torch.Tensor:
    """Zero-mean / unit-var per image (typical for MRI)."""
    mean = x.mean()
    std = x.std().clamp_min(1e-6)
    return (x - mean) / std


class TrainTransform:
    def __init__(self, size: int = 256):
        self.size = size

    def __call__(self, image: torch.Tensor, mask: torch.Tensor):
        image, mask = resize(image, mask, self.size)
        image, mask = random_flip(image, mask)
        image, mask = random_rot90(image, mask)
        image = normalize_image(image)
        return image, mask


class EvalTransform:
    def __init__(self, size: int = 256):
        self.size = size

    def __call__(self, image: torch.Tensor, mask: torch.Tensor):
        image, mask = resize(image, mask, self.size)
        image = normalize_image(image)
        return image, mask
