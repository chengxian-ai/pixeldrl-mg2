"""PixelDRL-MG agent.

This module owns the policy/value model and implements:
- act():        sample a per-pixel action under the current policy
- rollout():    run a full episode in the environment, populate a buffer
- compute_returns_and_advantages(): one-step (paper) OR GAE (ours)
- update():     A3C-style loss (paper) OR PPO-clipped loss (ours)

Conventions
-----------
- Mask values are floats in [0, 1].
- Action 0 = set background, 1 = keep current value.
- Per-pixel value V has channel=1; per-pixel logits have channel=A (=2).
- For PPO, we reuse the same on-policy rollout for K mini-epochs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .environment import PixelSegEnv
from .reward import RewardConfig, build_reward_fn
from .rollout import RolloutBuffer


@dataclass
class RLConfig:
    episode_length: int = 10
    gamma: float = 0.95
    advantage_type: str = "gae"          # "one_step" | "gae"
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    update_mode: str = "a3c"              # "a3c" | "ppo"
    ppo_clip: float = 0.2
    ppo_epochs: int = 2
    reward_cfg: RewardConfig = None


def _sample_action(logits: torch.Tensor):
    """Sample per-pixel action from logits [B, A, H, W].

    Returns action [B, 1, H, W] (long), log_prob [B, 1, H, W], entropy [B, 1, H, W].
    """
    # Make the categorical distribution over the action dimension.
    b, a, h, w = logits.shape
    flat = logits.permute(0, 2, 3, 1).reshape(-1, a)
    dist = Categorical(logits=flat)
    act = dist.sample()
    logp = dist.log_prob(act)
    ent = dist.entropy()
    act = act.view(b, h, w, 1).permute(0, 3, 1, 2)
    logp = logp.view(b, h, w, 1).permute(0, 3, 1, 2)
    ent = ent.view(b, h, w, 1).permute(0, 3, 1, 2)
    return act, logp, ent


def _log_prob_of(logits: torch.Tensor, action: torch.Tensor):
    """Recompute log prob & entropy for *given* per-pixel actions."""
    b, a, h, w = logits.shape
    flat = logits.permute(0, 2, 3, 1).reshape(-1, a)
    dist = Categorical(logits=flat)
    act = action.permute(0, 2, 3, 1).reshape(-1)
    logp = dist.log_prob(act).view(b, h, w, 1).permute(0, 3, 1, 2)
    ent = dist.entropy().view(b, h, w, 1).permute(0, 3, 1, 2)
    return logp, ent


class PixelDRLAgent(nn.Module):
    """Wraps the PixelDRL-MG model with RL training routines."""

    def __init__(self, model: nn.Module, cfg: RLConfig):
        super().__init__()
        self.model = model
        self.cfg = cfg
        self.reward_fn = build_reward_fn(cfg.reward_cfg)

    @torch.no_grad()
    def predict_mask(self, image: torch.Tensor) -> torch.Tensor:
        """Greedy rollout for inference. Returns final binary mask."""
        device = image.device
        # Dummy GT just for the env scaffolding; reward not used here.
        dummy_gt = torch.zeros(image.shape[0], 1, *image.shape[-2:], device=device)
        env = PixelSegEnv(image, dummy_gt, episode_length=self.cfg.episode_length)
        mask = env.reset()
        for _ in range(self.cfg.episode_length):
            logits, _ = self.model(image, mask)
            action = logits.argmax(dim=1, keepdim=True)  # greedy
            mask = mask * action.float()
        return (mask > 0.5).float()

    # -- training-time rollout ------------------------------------------------

    def rollout(self, image: torch.Tensor, gt: torch.Tensor) -> RolloutBuffer:
        """Run a full episode and return a populated buffer. No grad on env."""
        env = PixelSegEnv(image, gt, episode_length=self.cfg.episode_length)
        state = env.reset()
        buf = RolloutBuffer()
        for _ in range(self.cfg.episode_length):
            logits, value = self.model(image, state)
            action, logp, ent = _sample_action(logits)
            out = env.step(action, self.reward_fn)
            buf.add(state=state.detach(),
                    action=action.detach(),
                    log_prob=logp,           # keep graph for A3C update
                    value=value,             # keep graph
                    reward=out.reward.detach(),
                    entropy=ent)
            state = out.new_mask
            if out.done:
                break
        # store the final-step value for bootstrap (V(s_T))
        with torch.no_grad():
            _, vT = self.model(image, state)
        buf._final_value = vT.detach()  # type: ignore[attr-defined]
        return buf

    # -- returns / advantages --------------------------------------------------

    def compute_returns_and_advantages(self, batch: Dict[str, torch.Tensor],
                                       final_value: torch.Tensor):
        rewards = batch["rewards"]   # [T, B, 1, H, W]
        values = batch["values"].detach()
        T = rewards.shape[0]
        gamma = self.cfg.gamma

        if self.cfg.advantage_type == "one_step":
            # Paper's R_i^(t) = r_i^(t) + gamma * V(s_{t+1}).
            returns = torch.empty_like(rewards)
            next_v = final_value
            for t in reversed(range(T)):
                returns[t] = rewards[t] + gamma * next_v
                next_v = values[t]
            advantages = returns - values
            return returns, advantages

        # GAE (ours)
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros_like(final_value)
        next_v = final_value
        lam = self.cfg.gae_lambda
        for t in reversed(range(T)):
            delta = rewards[t] + gamma * next_v - values[t]
            gae = delta + gamma * lam * gae
            advantages[t] = gae
            next_v = values[t]
        returns = advantages + values
        return returns, advantages

    # -- losses ---------------------------------------------------------------

    def compute_loss(self, image: torch.Tensor, gt: torch.Tensor):
        """Run rollout + compute loss in a single call.

        Returns a dict with 'loss' (scalar) and diagnostics.
        """
        buf = self.rollout(image, gt)
        batch = buf.stack()
        final_value = buf._final_value  # type: ignore[attr-defined]
        returns, advantages = self.compute_returns_and_advantages(batch, final_value)

        # Normalise advantages across pixels to stabilise gradients.
        adv_norm = advantages - advantages.mean()
        adv_norm = adv_norm / (advantages.std().clamp_min(1e-6))

        if self.cfg.update_mode == "a3c":
            # Paper's per-pixel A3C losses, averaged over all (T, B, H, W).
            policy_loss = -(batch["log_probs"] * adv_norm.detach()).mean()
            value_loss = F.mse_loss(batch["values"], returns.detach())
            entropy = batch["entropies"].mean()
            loss = (policy_loss
                    + self.cfg.value_coef * value_loss
                    - self.cfg.entropy_coef * entropy)
        elif self.cfg.update_mode == "ppo":
            # On-policy PPO with K epochs on the same rollout.
            # NOTE: we need to recompute log probs / values under the *updated*
            # model on each inner epoch. We do this for the first epoch using
            # the cached graph and then re-forward for subsequent epochs.
            loss = self._ppo_loss(image, batch, returns, adv_norm)
            policy_loss = loss.detach()
            value_loss = torch.tensor(0.0, device=image.device)
            entropy = batch["entropies"].mean()
        else:
            raise ValueError(self.cfg.update_mode)

        return {
            "loss": loss,
            "policy_loss": policy_loss.detach(),
            "value_loss": value_loss.detach(),
            "entropy": entropy.detach(),
            "reward_sum": batch["rewards"].sum().detach(),
            "return_mean": returns.mean().detach(),
        }

    def _ppo_loss(self, image, batch, returns, adv_norm):
        """Single-pass PPO loss.

        Note: real PPO does K epochs of (loss + backward + step) on the same
        rollout. To keep the agent stateless wrt the optimiser, we expose
        `ppo_epochs` only as a hint — the canonical way to get multi-epoch
        PPO with our trainer is to issue K calls of `compute_loss` *with the
        same image batch but re-stored old_logp*. The single-pass form below
        is what gets returned. Treat `ppo_epochs > 1` as a future hook.
        """
        old_logp = batch["log_probs"].detach()
        T = batch["actions"].shape[0]
        policy_losses, value_losses, entropies = [], [], []
        for t in range(T):
            state_t = batch["states"][t]
            logits, value = self.model(image, state_t)
            logp, ent = _log_prob_of(logits, batch["actions"][t])
            ratio = (logp - old_logp[t]).exp()
            surr1 = ratio * adv_norm[t].detach()
            surr2 = torch.clamp(ratio, 1 - self.cfg.ppo_clip,
                                1 + self.cfg.ppo_clip) * adv_norm[t].detach()
            policy_losses.append(-torch.min(surr1, surr2).mean())
            value_losses.append(F.mse_loss(value, returns[t].detach()))
            entropies.append(ent.mean())
        pl = torch.stack(policy_losses).mean()
        vl = torch.stack(value_losses).mean()
        ent = torch.stack(entropies).mean()
        return (pl
                + self.cfg.value_coef * vl
                - self.cfg.entropy_coef * ent)
