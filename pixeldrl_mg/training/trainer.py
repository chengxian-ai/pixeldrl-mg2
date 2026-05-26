"""Trainer for PixelDRL-MG.

Features:
- Mixed precision (AMP)
- Gradient clipping
- Optional torch.compile
- DistributedDataParallel-ready (use torchrun)
- Channels-last memory format (opt-in)
- Lightweight checkpointing
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from evaluation import evaluate
from rl import PixelDRLAgent
from utils import get_logger, save_checkpoint
from utils.distributed import (get_world_size, is_dist_available_and_initialized,
                               is_main_process)


class Trainer:
    def __init__(self, agent: PixelDRLAgent, train_loader: DataLoader,
                 val_loader: DataLoader, cfg: Dict[str, Any],
                 device: torch.device, output_dir: str | Path,
                 distributed: bool = False):
        self.cfg = cfg
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log = get_logger("trainer",
                              log_file=str(self.output_dir / "train.log"))
        self.distributed = distributed

        self.agent = agent.to(device)
        self.model = self.agent.model  # short alias

        if cfg["train"].get("channels_last") and device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)

        if cfg["train"].get("compile"):
            try:
                self.agent.model = torch.compile(self.agent.model)  # type: ignore
                self.log.info("torch.compile enabled")
            except Exception as e:  # pragma: no cover
                self.log.warning(f"torch.compile failed: {e}")

        if distributed:
            self.agent.model = DDP(self.agent.model, device_ids=[device.index]
                                   if device.type == "cuda" else None,
                                   find_unused_parameters=False)

        self.train_loader = train_loader
        self.val_loader = val_loader

        # Optimiser
        lr = cfg["optim"]["lr"]
        wd = cfg["optim"]["weight_decay"]
        self.optimizer = torch.optim.Adam(
            self.agent.model.parameters(), lr=lr, weight_decay=wd)
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=cfg["optim"]["lr_decay_every"],
            gamma=cfg["optim"]["lr_decay_factor"],
        )

        self.amp = bool(cfg["train"].get("amp", False)) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.accumulation = max(1, int(cfg["train"].get("accumulation_steps", 1)))
        self.grad_clip = float(cfg["optim"].get("grad_clip", 0.0))

        self.global_step = 0
        self.best_val_dice = -1.0
        self.no_improve_epochs = 0

    # ----- training loop -------------------------------------------------

    def fit(self) -> Dict[str, Any]:
        epochs = self.cfg["train"]["max_epochs"]
        log_every = self.cfg["experiment"]["log_every"]
        eval_every = self.cfg["experiment"]["eval_every"]
        save_every = self.cfg["experiment"]["save_every"]

        for epoch in range(epochs):
            t0 = time.time()
            if (self.distributed
                    and hasattr(self.train_loader.sampler, "set_epoch")):
                self.train_loader.sampler.set_epoch(epoch)

            train_stats = self._train_one_epoch(epoch, log_every)
            self.scheduler.step()
            epoch_time = time.time() - t0

            if is_main_process():
                msg = (f"epoch {epoch + 1}/{epochs} "
                       f"loss={train_stats['loss']:.4f} "
                       f"R={train_stats['reward_sum']:.2f} "
                       f"H={train_stats['entropy']:.3f} "
                       f"lr={self.optimizer.param_groups[0]['lr']:.2e} "
                       f"({epoch_time:.1f}s)")
                self.log.info(msg)

            if (epoch + 1) % eval_every == 0 and is_main_process():
                metrics = evaluate(self.agent, self.val_loader, self.device)
                self.log.info(
                    "val: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
                dice = metrics.get("dice", 0.0)
                if dice > self.best_val_dice:
                    self.best_val_dice = dice
                    self.no_improve_epochs = 0
                    self._save("best.pt", epoch, metrics)
                else:
                    self.no_improve_epochs += 1

            if (epoch + 1) % save_every == 0 and is_main_process():
                self._save(f"epoch_{epoch + 1}.pt", epoch, train_stats)

            if self.no_improve_epochs >= self.cfg["train"].get(
                    "early_stop_patience", 1_000_000):
                if is_main_process():
                    self.log.info("Early stopping.")
                break

        return {"best_val_dice": self.best_val_dice}

    def _train_one_epoch(self, epoch: int, log_every: int) -> Dict[str, float]:
        self.agent.train()
        running: Dict[str, float] = {
            "loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0,
            "entropy": 0.0, "reward_sum": 0.0, "return_mean": 0.0,
        }
        n = 0
        self.optimizer.zero_grad(set_to_none=True)
        for i, (img, gt) in enumerate(self.train_loader):
            img = img.to(self.device, non_blocking=True)
            gt = gt.to(self.device, non_blocking=True)
            if self.cfg["train"].get("channels_last") and self.device.type == "cuda":
                img = img.to(memory_format=torch.channels_last)

            with torch.amp.autocast(device_type="cuda" if self.amp else "cpu",
                                    enabled=self.amp):
                out = self.agent.compute_loss(img, gt)
                loss = out["loss"] / self.accumulation

            if self.amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            for k in running:
                running[k] += float(out[k].detach().item()) if torch.is_tensor(out[k]) else float(out[k])
            n += 1

            do_step = ((i + 1) % self.accumulation == 0) or ((i + 1) == len(self.train_loader))
            if do_step:
                if self.grad_clip > 0:
                    if self.amp:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.agent.model.parameters(), self.grad_clip)
                if self.amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

            if is_main_process() and (i + 1) % log_every == 0:
                avg = {k: v / max(1, n) for k, v in running.items()}
                self.log.info(
                    f"  [epoch {epoch + 1} step {i + 1}/{len(self.train_loader)}] "
                    f"loss={avg['loss']:.4f} R={avg['reward_sum']:.2f} "
                    f"H={avg['entropy']:.3f}")

        return {k: v / max(1, n) for k, v in running.items()}

    def _save(self, fname: str, epoch: int, extra: Dict[str, Any]) -> None:
        state = {
            "model": (self.agent.model.module.state_dict()
                      if isinstance(self.agent.model, DDP)
                      else self.agent.model.state_dict()),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "epoch": epoch,
            "global_step": self.global_step,
            "best_val_dice": self.best_val_dice,
            "config": self.cfg,
            "extra": {k: (v if not torch.is_tensor(v) else v.item())
                      for k, v in extra.items()},
        }
        save_checkpoint(state, self.output_dir / fname)
