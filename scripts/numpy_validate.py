"""Numpy-only validation of PixelDRL-MG core algorithms.

This script does NOT depend on PyTorch. It re-implements the *math* of every
critical algorithmic piece in numpy and checks each against an expected output.
The point is to confirm the math is right when the runtime environment lacks
torch (e.g. CI sandboxes); the actual training code lives in the torch modules.

Run:  python scripts/numpy_validate.py
"""
from __future__ import annotations

import sys

import numpy as np


# ---------- helpers --------------------------------------------------------


def assert_close(a, b, msg: str, atol: float = 1e-5):
    if not np.allclose(a, b, atol=atol):
        print(f"FAIL: {msg}\n  got: {a}\n  want: {b}")
        sys.exit(1)


def assert_true(cond: bool, msg: str):
    if not cond:
        print(f"FAIL: {msg}")
        sys.exit(1)


# ---------- paper-equation tests -------------------------------------------


def test_reward_eq12():
    """Eq. 12 of the paper:
        r^(t) = ||f^(t-1) - G||^2 - ||f^(t) - G||^2
    Improvement should produce positive reward.
    """
    gt = np.array([[1, 1, 0, 0]] * 4, dtype=np.float32)
    prev = np.zeros_like(gt)
    new = gt.copy()  # perfect
    r = (prev - gt) ** 2 - (new - gt) ** 2
    # Where gt=1, prev=0 -> err contribution =1; new perfect -> contribution=0.
    # So reward = +1 on gt-positive pixels and 0 elsewhere.
    expected = np.where(gt > 0, 1.0, 0.0)
    assert_close(r, expected, "paper L2 reward, improving step")

    # Degrading step -> negative reward.
    new = 1 - gt
    r = (prev - gt) ** 2 - (new - gt) ** 2
    # Now every pixel got worse from 0 to wrong-value.
    # err_prev=gt^2 (so 1 if gt=1, 0 if gt=0); err_new=(1-gt-gt)^2 = (1-2gt)^2 = 1.
    expected = np.where(gt > 0, 1.0 - 1.0, 0.0 - 1.0)  # gt=1: 0; gt=0: -1
    assert_close(r, expected, "paper L2 reward, degrading step")
    print("  OK reward_eq12")


def test_gae():
    """GAE returns/advantages should reduce to one-step when lambda=0 and
    to Monte Carlo when lambda=1 (with appropriate bootstrap)."""
    rewards = np.array([1.0, 0.5, 0.0, -0.2])
    values = np.array([0.5, 0.4, 0.3, 0.2])
    final_v = 0.1
    gamma = 0.95

    # one-step (paper)
    one_step = np.empty_like(rewards)
    next_v = final_v
    for t in reversed(range(len(rewards))):
        one_step[t] = rewards[t] + gamma * next_v
        next_v = values[t]

    # GAE lambda=0 should equal one-step return minus value baseline + value
    def gae(lam):
        adv = np.zeros_like(rewards)
        acc = 0.0
        nv = final_v
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * nv - values[t]
            acc = delta + gamma * lam * acc
            adv[t] = acc
            nv = values[t]
        return adv + values

    ret_lam0 = gae(0.0)
    assert_close(ret_lam0, one_step, "GAE(lambda=0) == one-step return")
    # GAE lambda=1: monte-carlo (sum of discounted rewards plus bootstrap)
    mc = np.empty_like(rewards)
    next_v = final_v
    for t in reversed(range(len(rewards))):
        mc[t] = rewards[t] + gamma * next_v
        next_v = mc[t]
    ret_lam1 = gae(1.0)
    assert_close(ret_lam1, mc, "GAE(lambda=1) == MC return")
    print("  OK gae")


def test_action_semantics():
    """Action 0 -> set pixel to 0; action 1 -> keep current value."""
    mask = np.array([[0.9, 0.1, 0.5]], dtype=np.float32)
    action = np.array([[1, 0, 1]], dtype=np.int64)
    new_mask = mask * action  # action acts as 0/1 multiplier
    assert_close(new_mask, np.array([[0.9, 0.0, 0.5]]),
                 "action semantics")
    print("  OK action_semantics")


def test_dice_iou_biou():
    """Compare against hand-computed values."""
    pred = np.zeros((10, 10), dtype=bool)
    gt = np.zeros((10, 10), dtype=bool)
    pred[2:7, 2:7] = True       # 5x5 = 25 pixels
    gt[3:8, 3:8] = True         # 5x5 = 25 pixels, intersection = 4x4 = 16
    tp = (pred & gt).sum()
    fp = (pred & ~gt).sum()
    fn = (~pred & gt).sum()
    dice = (2 * tp) / (2 * tp + fp + fn)
    iou = tp / (tp + fp + fn)
    assert_close(dice, 32 / 50, "dice", atol=1e-3)
    assert_close(iou, 16 / 34, "iou", atol=1e-3)
    print("  OK dice_iou_biou")


def test_feature_channel_calc():
    """Mirror feature_extractor.py's channel computation."""
    spec_full = (64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512)
    source_layers = (1, 3, 6)
    for div, expected in [(2, [32, 64, 128]), (4, [16, 32, 64])]:
        src_chs = []
        idx = 0
        for spec in spec_full:
            if spec == "M":
                continue
            out_c = max(1, int(spec) // div)
            if idx in source_layers:
                src_chs.append(out_c)
            idx += 1
        assert_true(src_chs == expected,
                    f"feature channels div={div}: {src_chs} != {expected}")
    print("  OK feature_channel_calc")


def test_advantage_normalisation_doesnt_break_sign():
    """Standardising advantages should preserve the sign for most extreme entries."""
    adv = np.random.RandomState(0).randn(100)
    norm = (adv - adv.mean()) / adv.std()
    # The largest positive entry should remain the largest after normalisation.
    assert_true(np.argmax(adv) == np.argmax(norm), "advantage norm preserves order")
    print("  OK advantage_normalisation")


def main():
    print("Numpy validation of PixelDRL-MG math")
    print("-" * 50)
    test_reward_eq12()
    test_gae()
    test_action_semantics()
    test_dice_iou_biou()
    test_feature_channel_calc()
    test_advantage_normalisation_doesnt_break_sign()
    print("-" * 50)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
