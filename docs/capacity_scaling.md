# Experiment 07: YOLO11 capacity sweep (original dataset)

## Goal
Measure marginal returns from scaling YOLO11n/s/m/l/x while keeping the original data, architecture, and training settings unchanged. Previous Exp05 (n) and Exp06 (s) are the smaller-model baselines.

## Controls
- Only 900 original patches in slides 503610SL-SNG, 503674SL-SNG and 503763SL-SNG. Do **not** add the incoming dataset to data/raw yet.
- Seed 42; random 720 train / 180 validation split, matching Exp05/06.
- Classifier-transfer backbone/heads, P2 detection, original nucleus segmentation.
- 50 epochs, AdamW, cosine learning rate, LR=1e-4, batch size=8, geometric augmentation.
- Train YOLO11m/l/x sequentially with corresponding pretrained Ultralytics weights.
- Evaluate best and last checkpoints with batch-size=1, conf=0.001, fixed-conf=0.25, NMS-IoU=0.70, max-det=300.
- Evaluate nucleus-wise and patch-wise counting on best checkpoints.

## Run commands
From the repository root using the existing environment:

```bash
uv run --no-sync python -m unittest discover -s tests -v
uv run --no-sync python -m scripts.run_capacity_sweep --smoke-only
uv run --no-sync python -m scripts.run_capacity_sweep
```

This will smoke-test, train and evaluate m, l, x in sequence. Outputs go to runs/capacity_sweep/yolo11{m,l,x}/, leaving earlier experiments unchanged.

To print commands without running:
```bash
uv run --no-sync python -m scripts.run_capacity_sweep --dry-run
```

To resume from checkpoints after interruption (provided the original data and protocol have not changed):
```bash
uv run --no-sync python -m scripts.run_capacity_sweep --resume
```

To run one variant: add `--sizes m` or `--sizes l`.
To test architectures only: `--smoke-only`.

## Caveats
- **VRAM:** full batch size 8 on l/x can OOM. The runner will stop rather than quietly change protocol. Record the failure and, if needed, define a separately controlled batch/gradient accumulation study. The smoke test runs a smaller batch and cannot guarantee full-batch feasibility.
- **Results:** compare Fusion AP50/AP50-95, signal macro AP, nucleus mask AP, per-nucleus and patch-level counting MAE, training duration, parameter counts and memory costs.
- **Validation leakage:** random patch splits can share source fields; this is an internal scaling study rather than independent specimen-level validation.
