# 01 · Training an ACT policy on Kaggle

**Goal:** build and test the full training pipeline for an imitation learning policy before recording my own dataset: install LeRobot on a free cloud GPU, train ACT on real robot demonstrations, and measure how long a full training run will take.

**Date:** December 2026 · **Notebook:** [`act_training_kaggle.ipynb`](act_training_kaggle.ipynb)

## Setup

| | |
|---|---|
| Policy | ACT (Action Chunking with Transformers), 52M parameters, ResNet-18 vision backbone |
| Data | 50 teleoperated demonstrations of an SO-101 arm picking up a cube, recorded by a teammate at RoboTUM. 21,222 frames at 30 fps, one wrist camera (640×480), 6 joint values per frame |
| Framework | Hugging Face LeRobot 0.7.0, Python 3.12 in its own `uv` environment |
| Hardware | Kaggle notebook, NVIDIA Tesla T4 (free tier) |
| Training | 2,000 steps, batch size 8, AdamW, constant learning rate 1e-5 (LeRobot's ACT defaults) |

## Results

![Training loss](media/loss_curve.png)

| Metric | Value |
|---|---|
| Time per training step | 0.30 s (data loading only 0.001 s, so the GPU is the bottleneck) |
| 2,000 steps | 10 minutes |
| Estimated full run (30,000 steps) | about 2.5 GPU hours, which fits in one Kaggle session |
| Loss | 9.9 → 1.27 (still decreasing, as expected after a short run) |
| GPU memory | 2.1 GB of 15 GB |
| Checkpoints | saved at steps 1,000 and 2,000 |

### Reading the loss

ACT is trained as a conditional VAE, so its loss has two parts: **total = L1 + 10 × KL**.

- **L1 action error** (0.76 → 0.33) measures how far the predicted joint targets are from what the human operator actually did. This is the part that reflects imitation quality.
- **KL term** keeps the latent "style" code of each demonstration well-behaved. Weighted ×10, it dominates the total loss early on, and most of the big initial drop comes from it, not from better action prediction.

So the headline number (9.9 → 1.27) overstates how much the policy improved. The L1 term is the one to watch.

### Action chunking

With `chunk_size = 100`, ACT predicts the next 100 actions (about 3.3 s at 30 fps) from a single observation, instead of one action at a time. Predicting coherent chunks reduces the compounding of small errors that affects step-by-step imitation.

## Problems I ran into and how I fixed them

| Problem | Cause | Fix |
|---|---|---|
| `ImportError: 'av' is required` | `pip install lerobot` installs only the core, not video decoding | Install the extras: `lerobot[dataset,training]` |
| `AttributeError: ... 'Qwen3VLMoTVisionConfig' has no attribute 'optional'` | Kaggle's preinstalled `transformers` version clashes with LeRobot | Install LeRobot in a separate, clean Python 3.12 environment with `uv` |
| Install cell hangs forever | `uv venv` asks "replace existing environment? [y/n]" and a notebook cell cannot answer | `uv venv ... --allow-existing` |
| `ConnectionError ... name resolution` | Temporary network glitch on Kaggle | Restart the session and rerun |
| `FileExistsError: Output directory ... already exists` | LeRobot refuses to overwrite a training folder (protects real runs) | Delete leftovers of failed attempts before training; use `--resume=true` to continue a real run |

## What's next

Record my own dataset on the SO-101 (50–100 episodes), train ACT on it for ~30,000 steps with this pipeline, and evaluate it on the real arm over 10 attempts.
