"""Quick unit tests. Run with: python -m pytest tests/ -q"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import (DilatedConvBlock, HalfVGG16FeatureExtractor, PixelDRLMG,
                    PolicyNetwork, SelfAttentionModule, ValueNetwork)
from rl import PixelDRLAgent
from rl.agent import RLConfig
from rl.environment import PixelSegEnv
from rl.reward import RewardConfig, build_reward_fn


def test_feature_extractor_shapes():
    fe = HalfVGG16FeatureExtractor(in_channels=2, channels_div=2)
    x = torch.randn(1, 2, 64, 64)
    out = fe(x)
    for k in ("src1", "src2", "src3", "last"):
        assert k in out
    assert out["src1"].shape[1] == fe.source_out_channels[0]


def test_sam_preserves_shape():
    sam = SelfAttentionModule(in_channels=8)
    x = torch.randn(1, 8, 16, 16)
    y = sam(x)
    assert y.shape == x.shape


def test_dilated_conv_block():
    dc = DilatedConvBlock(4, 8, dilation=2)
    x = torch.randn(1, 4, 16, 16)
    y = dc(x)
    assert y.shape == (1, 8, 16, 16)


def test_policy_value_shapes():
    p = PolicyNetwork(8, num_actions=2)
    v = ValueNetwork(8)
    x = torch.randn(1, 8, 16, 16)
    assert p(x).shape == (1, 2, 16, 16)
    assert v(x).shape == (1, 1, 16, 16)


def test_pixeldrl_mg_forward_backward():
    m = PixelDRLMG(in_channels=1, num_actions=2, channels_div=4)
    img = torch.randn(2, 1, 32, 32)
    mask = torch.zeros(2, 1, 32, 32)
    logits, value = m(img, mask)
    assert logits.shape == (2, 2, 32, 32)
    assert value.shape == (2, 1, 32, 32)
    (logits.sum() + value.sum()).backward()


def test_reward_paper_l2_improves_on_better_pred():
    rfn = build_reward_fn(RewardConfig(type="paper_l2", normalize=False))
    gt = torch.zeros(1, 1, 8, 8); gt[:, :, 2:6, 2:6] = 1
    prev = torch.zeros_like(gt)
    new = gt.clone()
    r = rfn(prev, new, gt)
    # New is perfect; prev is empty. Improvement = (gt - 0)^2 - 0 = positive.
    assert r.mean() > 0


def test_environment_action_semantics():
    img = torch.randn(1, 1, 4, 4)
    gt = torch.ones(1, 1, 4, 4)
    env = PixelSegEnv(img, gt, episode_length=2)
    s = env.reset()  # all ones
    # Action all zeros -> should set mask to zero.
    rfn = build_reward_fn(RewardConfig(type="paper_l2", normalize=False))
    a = torch.zeros_like(s).long()
    out = env.step(a, rfn)
    assert (out.new_mask == 0).all()


def test_agent_loss_finite_for_all_modes():
    m = PixelDRLMG(in_channels=1, num_actions=2, channels_div=4)
    for adv in ("one_step", "gae"):
        for mode in ("a3c", "ppo"):
            cfg = RLConfig(episode_length=2, advantage_type=adv,
                           update_mode=mode, ppo_epochs=1,
                           reward_cfg=RewardConfig(type="composite"))
            agent = PixelDRLAgent(m, cfg)
            img = torch.randn(2, 1, 32, 32)
            gt = (torch.rand(2, 1, 32, 32) > 0.5).float()
            out = agent.compute_loss(img, gt)
            assert torch.isfinite(out["loss"]).item()


def test_predict_mask_returns_binary():
    m = PixelDRLMG(in_channels=1, num_actions=2, channels_div=4)
    cfg = RLConfig(episode_length=2, reward_cfg=RewardConfig())
    agent = PixelDRLAgent(m, cfg)
    img = torch.randn(2, 1, 32, 32)
    pred = agent.predict_mask(img)
    uniques = set(torch.unique(pred).tolist())
    assert uniques.issubset({0.0, 1.0})
