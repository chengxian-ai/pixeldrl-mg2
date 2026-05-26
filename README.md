# PixelDRL-MG: Pixel-level Deep Reinforcement Learning for Medical Image Segmentation

PyTorch implementation of **"Pixel level deep reinforcement learning for accurate and robust medical image segmentation"** (Liu et al., Scientific Reports 15:8213, 2025) — with significant **RL-side optimizations** that go beyond the paper.

## Project layout

```
pixeldrl_mg/
├── configs/                # YAML configs for experiments
│   ├── default.yaml
│   └── smoke.yaml
├── data/                   # Dataset + transforms
│   ├── dataset.py          # MedicalSegDataset (generic)
│   ├── synthetic.py        # Synthetic data generator for smoke tests
│   └── transforms.py       # Augmentation
├── models/                 # NN architectures
│   ├── feature_extractor.py  # Half-channel VGG16 + dilated convs
│   ├── attention.py          # SAM (Self-Attention Module)
│   ├── dilated_conv.py       # DC blocks
│   └── pa3c.py               # Policy / Value networks (PA3C heads)
├── rl/                     # RL machinery
│   ├── environment.py      # Pixel-level segmentation environment
│   ├── reward.py           # Reward functions (paper + improvements)
│   ├── agent.py            # PixelDRL-MG agent (acts + learns)
│   └── rollout.py          # Vectorized rollout buffer
├── training/
│   ├── trainer.py          # Main training loop with AMP, DDP-ready
│   └── losses.py           # Auxiliary losses (Dice, boundary, entropy)
├── evaluation/
│   ├── metrics.py          # DICE, IoU, BIoU, HD95, PPV, SEN
│   └── evaluator.py
├── utils/
│   ├── logger.py
│   ├── checkpoint.py
│   ├── seed.py
│   └── distributed.py
├── scripts/
│   ├── train.py            # CLI training entry point
│   ├── evaluate.py
│   └── smoke_test.py       # End-to-end smoke test
└── tests/                  # Unit tests
```

## Quick start

```bash
# Smoke test (no real data needed — uses synthetic shapes)
python -m scripts.smoke_test

# Train on real data (NIFTI / PNG masks)
python -m scripts.train --config configs/default.yaml --data-root /path/to/data

# Multi-GPU
torchrun --nproc_per_node=4 -m scripts.train --config configs/default.yaml
```

## RL Optimizations (beyond the paper)

1. **Generalized Advantage Estimation (GAE)** replaces 1-step return — lower variance, better credit assignment over the 10-step episode.
2. **Multi-component reward**: paper's L2 diff + Dice gain + boundary-aware term + per-step efficiency cost.
3. **Entropy regularization** on the policy — combats premature deterministic collapse early in training (paper does not mention this; PixelRL family typically benefits).
4. **PPO-style clipped objective** as an alternative head (`agent.update_mode = "ppo"`), useful when reusing rollouts for multiple epochs.
5. **Curriculum reward shaping**: episode-length and difficulty annealing for low-data regimes (matches paper's 50/100-shot setting).
6. **Mixed precision (AMP) + gradient accumulation**, channels-last memory format, `torch.compile` opt-in.

See `docs/optimizations.md` (or the section at the bottom of this README) for a full list.
