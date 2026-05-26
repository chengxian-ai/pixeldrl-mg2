"""Evaluate a trained PixelDRL-MG checkpoint."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import build_dataloaders
from evaluation import evaluate
from models import PixelDRLMG
from rl import PixelDRLAgent
from rl.agent import RLConfig
from rl.reward import RewardConfig
from utils import set_seed, get_logger


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    set_seed(cfg["experiment"]["seed"])

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))

    _, _, test_loader = build_dataloaders(cfg)
    model = PixelDRLMG(
        in_channels=cfg["data"]["in_channels"],
        num_actions=cfg["model"]["policy_actions"],
        channels_div=cfg["model"]["feature_channels_div"],
        sam_enabled=cfg["model"]["sam_enabled"],
        dc_dilation=cfg["model"]["dc_dilation"],
    )
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])

    rcfg = cfg["rl"]
    reward_cfg = RewardConfig(**{
        "type": rcfg["reward"]["type"],
        "l2_weight": rcfg["reward"]["l2_weight"],
        "dice_weight": rcfg["reward"]["dice_weight"],
        "boundary_weight": rcfg["reward"]["boundary_weight"],
        "step_cost": rcfg["reward"]["step_cost"],
        "normalize": rcfg.get("reward_normalize", True),
    })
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
    agent = PixelDRLAgent(model, rl_cfg).to(device)

    log = get_logger("evaluate")
    metrics = evaluate(agent, test_loader, device)
    log.info("test: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
