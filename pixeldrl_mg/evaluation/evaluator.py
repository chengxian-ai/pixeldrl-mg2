"""Evaluation loop. Greedy rollout, full metric set."""
from __future__ import annotations

from typing import Dict

import torch
from torch.utils.data import DataLoader

from .metrics import SegmentationMetrics


@torch.no_grad()
def evaluate(agent, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    agent.eval()
    meters = SegmentationMetrics()
    for img, gt in loader:
        img = img.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        pred = agent.predict_mask(img)
        meters.update(pred, gt)
    agent.train()
    return meters.summary()
