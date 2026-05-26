"""Rollout buffer for the pixel-level RL.

Each "step" stores tensors with shape compatible with [B, *, H, W].
We keep the trajectory in lists and stack on demand.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import torch


@dataclass
class RolloutBuffer:
    # All tensors below are stacked along dim=0 -> [T, B, *, H, W]
    states: List[torch.Tensor] = field(default_factory=list)
    actions: List[torch.Tensor] = field(default_factory=list)
    log_probs: List[torch.Tensor] = field(default_factory=list)
    values: List[torch.Tensor] = field(default_factory=list)
    rewards: List[torch.Tensor] = field(default_factory=list)
    entropies: List[torch.Tensor] = field(default_factory=list)

    def add(self, state, action, log_prob, value, reward, entropy):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.rewards.append(reward)
        self.entropies.append(entropy)

    def stack(self):
        return {
            "states": torch.stack(self.states, dim=0),
            "actions": torch.stack(self.actions, dim=0),
            "log_probs": torch.stack(self.log_probs, dim=0),
            "values": torch.stack(self.values, dim=0),
            "rewards": torch.stack(self.rewards, dim=0),
            "entropies": torch.stack(self.entropies, dim=0),
        }

    def __len__(self) -> int:
        return len(self.states)

    def clear(self) -> None:
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.entropies.clear()
