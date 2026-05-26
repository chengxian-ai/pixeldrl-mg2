"""Segmentation evaluation metrics: DICE, IoU, BIoU, HD95, PPV, SEN.

Implementations are pure-torch where possible (so we can use them on-GPU during
training too). HD95 falls back to scipy because it's a non-differentiable
distance-transform-based metric.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F


_EPS = 1e-4


# ---- pixel-level metrics ---------------------------------------------------

def _flatten_per_sample(pred: torch.Tensor, gt: torch.Tensor):
    # Inputs: [B, 1, H, W] -> per-sample tp/fp/fn/tn counts.
    pred = pred.bool()
    gt = gt.bool()
    tp = (pred & gt).flatten(1).sum(dim=1).float()
    fp = (pred & ~gt).flatten(1).sum(dim=1).float()
    fn = (~pred & gt).flatten(1).sum(dim=1).float()
    return tp, fp, fn


def dice_coef(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    tp, fp, fn = _flatten_per_sample(pred, gt)
    return (2 * tp + _EPS) / (2 * tp + fp + fn + _EPS)


def iou(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    tp, fp, fn = _flatten_per_sample(pred, gt)
    return (tp + _EPS) / (tp + fp + fn + _EPS)


def ppv(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    tp, fp, _ = _flatten_per_sample(pred, gt)
    return (tp + _EPS) / (tp + fp + _EPS)


def sen(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    tp, _, fn = _flatten_per_sample(pred, gt)
    return (tp + _EPS) / (tp + fn + _EPS)


# ---- boundary IoU (BIoU) ---------------------------------------------------

def _boundary_mask(mask: torch.Tensor, ratio: float = 0.02) -> torch.Tensor:
    """Boundary as the set of pixels closer than `d` to the mask boundary.

    Following Cheng et al., 2021 ("Boundary IoU"), d is taken as ratio * diag(img).
    We approximate it with a morphological erosion: boundary = mask - erode(mask).
    """
    b, c, h, w = mask.shape
    diag = (h * h + w * w) ** 0.5
    d = max(1, int(round(ratio * diag)))
    # Use a (2d+1)x(2d+1) min-pool as erosion (since mask is binary in {0,1}).
    k = 2 * d + 1
    eroded = -F.max_pool2d(-mask, kernel_size=k, stride=1, padding=d)
    return (mask - eroded).clamp_min(0)


def biou(pred: torch.Tensor, gt: torch.Tensor, ratio: float = 0.02) -> torch.Tensor:
    pb = _boundary_mask(pred.float(), ratio)
    gb = _boundary_mask(gt.float(), ratio)
    pb = pb.bool()
    gb = gb.bool()
    inter = (pb & gb).flatten(1).sum(dim=1).float()
    union = (pb | gb).flatten(1).sum(dim=1).float()
    return (inter + _EPS) / (union + _EPS)


# ---- 95% Hausdorff distance ------------------------------------------------

def hd95(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """95% Hausdorff distance. CPU-only (uses scipy distance transform)."""
    try:
        from scipy.ndimage import distance_transform_edt
        import numpy as np
    except ImportError:
        return torch.full((pred.shape[0],), float("nan"))

    pred_np = pred.detach().cpu().numpy().astype(bool)
    gt_np = gt.detach().cpu().numpy().astype(bool)
    out: List[float] = []
    for p, g in zip(pred_np, gt_np):
        p = p[0]
        g = g[0]
        if not p.any() and not g.any():
            out.append(0.0)
            continue
        if not p.any() or not g.any():
            out.append(float(max(p.shape)))
            continue
        # Distance from each p-surface point to closest g-surface point.
        dt_g = distance_transform_edt(~g)
        dt_p = distance_transform_edt(~p)
        # surface points
        from scipy.ndimage import binary_erosion
        p_surf = p & ~binary_erosion(p)
        g_surf = g & ~binary_erosion(g)
        if not p_surf.any() or not g_surf.any():
            out.append(0.0)
            continue
        d_pg = dt_g[p_surf]
        d_gp = dt_p[g_surf]
        all_d = np.concatenate([d_pg, d_gp])
        out.append(float(np.percentile(all_d, 95)))
    return torch.tensor(out, dtype=torch.float32)


# ---- aggregator ------------------------------------------------------------


@dataclass
class _Running:
    sum: float = 0.0
    n: int = 0

    def add(self, v: torch.Tensor):
        v = v.detach()
        self.sum += float(v.sum().item())
        self.n += int(v.numel())

    @property
    def mean(self) -> float:
        return self.sum / max(1, self.n)


class SegmentationMetrics:
    """Accumulates per-batch metrics across a whole dataset."""

    def __init__(self):
        self._m: Dict[str, _Running] = {
            "dice": _Running(), "ppv": _Running(), "sen": _Running(),
            "iou": _Running(), "biou": _Running(), "hd95": _Running(),
        }

    def update(self, pred: torch.Tensor, gt: torch.Tensor):
        self._m["dice"].add(dice_coef(pred, gt))
        self._m["ppv"].add(ppv(pred, gt))
        self._m["sen"].add(sen(pred, gt))
        self._m["iou"].add(iou(pred, gt))
        self._m["biou"].add(biou(pred, gt))
        v = hd95(pred, gt)
        if not torch.isnan(v).all():
            self._m["hd95"].add(v[~torch.isnan(v)])

    def summary(self) -> Dict[str, float]:
        return {k: v.mean for k, v in self._m.items()}
