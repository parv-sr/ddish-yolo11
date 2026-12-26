# Experiment 13 — P4-only attention

YOLO11l with one added C2PSA at neck P4/16 (layer 19), preserving pretrained P5 SPPF/C2PSA. P2 and P3 features are not directly refined. Fresh initialization from official YOLO11 weights.

**Protocol:** original 900 patches, random 720/180 seed 42, geometric augmentation, batch 2, AdamW 1e-4, cosine schedule, max 200 epochs, early stopping 30 epochs / min delta 0.001. Same evaluation thresholds as Experiments 09, 11 and 12.

Windows CMD, from repo root:

```cmd
git pull --ff-only
uv run --no-sync python -m unittest tests.test_p4_attention -v
uv run --no-sync python -m scripts.run_p4_attention --smoke-only
uv run --no-sync python -m scripts.run_p4_attention
```

Outputs: `runs/experiment_13_p4_attention/yolo11l/p4_attention/` including `best.pt`, `history.csv`, and `evaluation_best_bs1/metrics.json`. Use `--resume` only if `last.pt` exists.
