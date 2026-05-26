"""Train PixelDRL-MG.

Usage
-----
Single-GPU / CPU:
    python -m scripts.train --config configs/default.yaml --data-root /path/to/data

Multi-GPU (DDP):
    torchrun --nproc_per_node=4 -m scripts.train --config configs/default.yaml \
        --data-root /path/to/data
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml

# Add project root to path so module imports work when run as script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import build_dataloaders
from models import PixelDRLMG
from rl import PixelDRLAgent
from rl.agent import RLConfig
from rl.reward import RewardConfig
from training import Trainer
from utils import set_seed, get_logger
from utils.distributed import (cleanup_distributed, is_main_process,
                               maybe_init_distributed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--data-root", type=str, default=None,
                   help="Override data.root in the config.")
    p.add_argument("--output-dir", type=str, default=None,
                   help="Override experiment.output_dir.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", type=str, default="auto",
                   help="auto | cpu | cuda | cuda:0 | ...")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.data_root is not None:
        cfg["data"]["root"] = args.data_root
    if args.output_dir is not None:
        cfg["experiment"]["output_dir"] = args.output_dir
    if args.epochs is not None:
        cfg["train"]["max_epochs"] = args.epochs

    # Distributed init (no-op if not launched via torchrun).
    local_rank = maybe_init_distributed()
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ

    # Device choice.
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    set_seed(cfg["experiment"]["seed"] + local_rank, deterministic=False)

    output_dir = Path(cfg["experiment"]["output_dir"]) / cfg["experiment"]["name"]
    logger = get_logger("train", log_file=str(output_dir / "main.log"),
                        rank=local_rank)
    if is_main_process():
        logger.info(f"Device: {device}, distributed={distributed}")
        logger.info(f"Config: {cfg}")

    # Data.
    train_loader, val_loader, _ = build_dataloaders(cfg, distributed=distributed)
    if is_main_process():
        logger.info(f"train batches: {len(train_loader)}, "
                    f"val batches: {len(val_loader)}")

    # Model + agent.
    model = PixelDRLMG(
        in_channels=cfg["data"]["in_channels"],
        num_actions=cfg["model"]["policy_actions"],
        channels_div=cfg["model"]["feature_channels_div"],
        sam_enabled=cfg["model"]["sam_enabled"],
        dc_dilation=cfg["model"]["dc_dilation"],
    )
    rcfg = cfg["rl"]
    reward_cfg = RewardConfig(
        type=rcfg["reward"]["type"],
        l2_weight=rcfg["reward"]["l2_weight"],
        dice_weight=rcfg["reward"]["dice_weight"],
        boundary_weight=rcfg["reward"]["boundary_weight"],
        step_cost=rcfg["reward"]["step_cost"],
        normalize=rcfg.get("reward_normalize", True),
    )
    rl_cfg = RLConfig(
        episode_length=rcfg["episode_length"],
        gamma=rcfg["gamma"],
        advantage_type=rcfg["advantage"]["type"],
        gae_lambda=rcfg["advantage"]["gae_lambda"],
        entropy_coef=rcfg["entropy_coef"],
        value_coef=rcfg["value_coef"],
        update_mode=rcfg["update_mode"],
        ppo_clip=rcfg["ppo"]["clip_eps"],
        ppo_epochs=rcfg["ppo"]["epochs"],
        reward_cfg=reward_cfg,
    )
    agent = PixelDRLAgent(model, rl_cfg)

    trainer = Trainer(agent, train_loader, val_loader, cfg, device,
                      output_dir, distributed=distributed)
    summary = trainer.fit()
    if is_main_process():
        logger.info(f"Best validation Dice: {summary['best_val_dice']:.4f}")

    cleanup_distributed()


if __name__ == "__main__":
    main()
