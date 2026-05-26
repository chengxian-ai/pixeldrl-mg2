"""End-to-end smoke test for PixelDRL-MG.

Verifies, in <1 min on CPU:
- imports & module wiring
- forward / backward of the full model
- a complete rollout in the environment
- both A3C and GAE return computations
- the trainer can run 2 epochs without error
- evaluation produces sensible metrics

If torch is not installed in this environment, it automatically falls back to
the numpy-only math validation in `scripts/numpy_validate.py`.

Exit code is 0 on success, 1 on any failure.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

# Late-import torch so we can fall back gracefully.
try:
    import torch  # noqa: F401
    import yaml  # noqa: F401
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"


def _ok(msg: str) -> None:
    print(f"{GREEN}[OK]{RESET} {msg}")


def _fail(msg: str, exc: BaseException) -> None:
    print(f"{RED}[FAIL]{RESET} {msg}")
    traceback.print_exc()


def main() -> int:
    print("=" * 60)
    print("PixelDRL-MG smoke test")
    print("=" * 60)

    if not _HAS_TORCH:
        print("PyTorch not installed in this environment.")
        print("Falling back to numpy-only math validation...\n")
        # Defer to the numpy validator script.
        import subprocess
        here = Path(__file__).resolve().parent
        ret = subprocess.run(
            [sys.executable, str(here / "numpy_validate.py")],
            check=False,
        )
        return ret.returncode

    # Real torch path -- continue below.
    import torch
    import yaml

    from data import build_dataloaders
    from evaluation import evaluate
    from evaluation.metrics import biou, dice_coef, iou
    from models import PixelDRLMG
    from rl import PixelDRLAgent
    from rl.agent import RLConfig
    from rl.reward import RewardConfig
    from training import Trainer
    from utils import set_seed

    failures = 0
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["experiment"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- 1. Model forward / backward ----
    try:
        model = PixelDRLMG(
            in_channels=cfg["data"]["in_channels"],
            num_actions=cfg["model"]["policy_actions"],
            channels_div=cfg["model"]["feature_channels_div"],
            sam_enabled=cfg["model"]["sam_enabled"],
            dc_dilation=cfg["model"]["dc_dilation"],
        ).to(device)
        B, C, H, W = 2, cfg["data"]["in_channels"], 64, 64
        img = torch.randn(B, C, H, W, device=device)
        mask = torch.zeros(B, 1, H, W, device=device)
        logits, value = model(img, mask)
        assert logits.shape == (B, 2, H, W), f"bad logits shape: {logits.shape}"
        assert value.shape == (B, 1, H, W), f"bad value shape: {value.shape}"
        loss = logits.sum() + value.sum()
        loss.backward()
        n_params = sum(p.numel() for p in model.parameters())
        _ok(f"model forward/backward — params={n_params:,}, "
            f"logits={tuple(logits.shape)}, value={tuple(value.shape)}")
    except Exception as e:
        _fail("model forward/backward", e)
        failures += 1

    # ---- 2. Environment rollout ----
    try:
        from rl.environment import PixelSegEnv
        from rl.reward import build_reward_fn
        rfn = build_reward_fn(RewardConfig(type="paper_l2"))
        gt = (torch.rand(2, 1, 64, 64, device=device) > 0.5).float()
        env = PixelSegEnv(torch.randn(2, 1, 64, 64, device=device), gt, 3)
        s = env.reset()
        action = (torch.rand_like(s) > 0.5).long()
        out = env.step(action, rfn)
        assert out.new_mask.shape == s.shape
        _ok(f"environment step — reward range "
            f"[{out.reward.min():.3f}, {out.reward.max():.3f}]")
    except Exception as e:
        _fail("environment step", e)
        failures += 1

    # ---- 3. Reward function modes ----
    try:
        from rl.reward import build_reward_fn
        prev = torch.zeros(2, 1, 32, 32, device=device)
        new = torch.rand(2, 1, 32, 32, device=device)
        gt = (torch.rand(2, 1, 32, 32, device=device) > 0.5).float()
        for mode in ("paper_l2", "composite"):
            r = build_reward_fn(RewardConfig(type=mode))(prev, new, gt)
            assert r.shape == prev.shape, f"reward shape: {r.shape}"
        _ok("reward modes (paper_l2, composite)")
    except Exception as e:
        _fail("reward modes", e)
        failures += 1

    # ---- 4. Agent loss (A3C / GAE) ----
    try:
        reward_cfg = RewardConfig(type="composite")
        for adv in ("one_step", "gae"):
            for mode in ("a3c", "ppo"):
                rl_cfg = RLConfig(
                    episode_length=2, gamma=0.95, advantage_type=adv,
                    update_mode=mode, ppo_epochs=1, reward_cfg=reward_cfg)
                agent = PixelDRLAgent(model, rl_cfg).to(device)
                gt = (torch.rand(2, 1, 64, 64, device=device) > 0.5).float()
                out = agent.compute_loss(img, gt)
                assert torch.isfinite(out["loss"]).item(), \
                    f"non-finite loss for adv={adv} mode={mode}"
        _ok("agent loss across {one_step, gae} x {a3c, ppo}")
    except Exception as e:
        _fail("agent loss", e)
        failures += 1

    # ---- 5. Metrics on a known case ----
    try:
        gt = torch.zeros(2, 1, 16, 16); gt[:, :, 4:12, 4:12] = 1
        pred = gt.clone()
        d = dice_coef(pred, gt).mean().item()
        i = iou(pred, gt).mean().item()
        b = biou(pred, gt).mean().item()
        assert abs(d - 1.0) < 1e-2 and abs(i - 1.0) < 1e-2 and abs(b - 1.0) < 1e-2, \
            f"perfect prediction not detected: dice={d}, iou={i}, biou={b}"
        _ok(f"metrics on perfect pred — dice={d:.3f} iou={i:.3f} biou={b:.3f}")
    except Exception as e:
        _fail("metrics", e)
        failures += 1

    # ---- 6. End-to-end Trainer.fit() ----
    try:
        train_loader, val_loader, _ = build_dataloaders(cfg)
        print(f"  Synthetic data — train={len(train_loader)} batches, "
              f"val={len(val_loader)} batches")
        reward_cfg = RewardConfig(
            type=cfg["rl"]["reward"]["type"],
            l2_weight=cfg["rl"]["reward"]["l2_weight"],
            dice_weight=cfg["rl"]["reward"]["dice_weight"],
            boundary_weight=cfg["rl"]["reward"]["boundary_weight"],
            step_cost=cfg["rl"]["reward"]["step_cost"],
        )
        rl_cfg = RLConfig(
            episode_length=cfg["rl"]["episode_length"],
            gamma=cfg["rl"]["gamma"],
            advantage_type=cfg["rl"]["advantage"]["type"],
            gae_lambda=cfg["rl"]["advantage"]["gae_lambda"],
            entropy_coef=cfg["rl"]["entropy_coef"],
            value_coef=cfg["rl"]["value_coef"],
            update_mode=cfg["rl"]["update_mode"],
            reward_cfg=reward_cfg,
        )
        fresh_model = PixelDRLMG(
            in_channels=cfg["data"]["in_channels"],
            num_actions=cfg["model"]["policy_actions"],
            channels_div=cfg["model"]["feature_channels_div"],
            sam_enabled=cfg["model"]["sam_enabled"],
            dc_dilation=cfg["model"]["dc_dilation"],
        )
        agent = PixelDRLAgent(fresh_model, rl_cfg)
        out_dir = Path(cfg["experiment"]["output_dir"]) / cfg["experiment"]["name"]
        trainer = Trainer(agent, train_loader, val_loader, cfg, device, out_dir)
        summary = trainer.fit()
        _ok(f"trainer.fit ran {cfg['train']['max_epochs']} epochs "
            f"— best val dice={summary['best_val_dice']:.3f}")
    except Exception as e:
        _fail("trainer.fit", e)
        failures += 1

    # ---- 7. Evaluation pipeline ----
    try:
        metrics = evaluate(agent, val_loader, device)
        for k, v in metrics.items():
            assert isinstance(v, float), f"metric {k} not float"
        _ok("evaluate() — " + " ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
    except Exception as e:
        _fail("evaluate()", e)
        failures += 1

    print("=" * 60)
    if failures:
        print(f"{RED}{failures} smoke test(s) failed.{RESET}")
        return 1
    print(f"{GREEN}All smoke tests passed.{RESET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
