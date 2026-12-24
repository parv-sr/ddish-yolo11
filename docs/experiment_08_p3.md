# Experiment 08: P5 SPPF+C2PSA relocation to P3 (A4500)

## Purpose
Check whether the spatially finer P3 neck representation helps classify overlapping/close D-DISH signals, without changing target definitions, data or output heads. At 256x256 resolution: P5=8x8, P3=32x32, P2=64x64. **No global attention at P2** on the 20 GB RTX A4500.

## Architecture
- Original YOLO11 SPPF at shared layer 9 and C2PSA at layer 10 (P5) are replaced with routing-preserving identity operations.
- Fresh SPPF(k=5) followed by C2PSA(n=1) is executed after shared P3 neck layer 16 **inside the backbone/neck forward pass**, before P4 and P5 bottom-up construction. Its output is also the P3 feature used to fuse the P2 signal branch.
- Nucleus head P3/P4/P5; signal head P2/P3/P4/P5; prediction classes unchanged.
- This is a *relocation*, not simply an extra C2PSA attached after the neck. The removed P5 modules will not receive pretrained weights, and newly introduced P3 modules start randomly initialized.
- Only YOLO11s and YOLO11l used here; both get the corresponding original-size classifier-transfer model's **best.pt**.
- Transfer is strict for every matching tensor. Only old P5 SPPF/C2PSA checkpoint parameters may be discarded, and only new P3 modules may be newly initialized.

## Fair paired design
For each model size, train two arms from the **same old best.pt**:
1. `control`: original classifier-transfer model, 15 extra fine-tuning epochs.
2. `p3_relocated`: P5→P3 relocation model, same 15 fine-tuning epochs.

Both reset AdamW/cosine schedule, use same augmentation RNG seed, same learning rate (5e-5), batch size 2, original 900-image dataset and original seed-42 random 720/180 split. This avoids attributing gains from *additional training* to P3 relocation. Compare paired arms, not only against the historical 50-epoch original score.

Baseline weights expected in:
- `runs/experiment_06_yolo11s/best.pt`
- `runs/capacity_sweep/yolo11l/best.pt`

The runner verifies checkpoint model configurations, splits and original data before launching. **Do not add incoming images to data/raw.**

## Commands from repo root
```bash
git switch main && git pull --ff-only
uv run --no-sync python -m unittest discover -s tests -v
uv run --no-sync python -m scripts.run_p3_relocation --smoke-only
set -o pipefail
uv run --no-sync python -m scripts.run_p3_relocation 2>&1 | tee experiment_08_p3.log
```

By default four sequential jobs run: `s/control`, `s/p3_relocated`, `l/control`, `l/p3_relocated`; each evaluates `best.pt` with batch-size 1, conf 0.001, fixed-conf 0.25, NMS IoU 0.7, max-det 300. Output under `runs/experiment_08_p3/yolo11{size}/{arm}/`.

To run s first and l later:
```bash
uv run --no-sync python -m scripts.run_p3_relocation --sizes s
uv run --no-sync python -m scripts.run_p3_relocation --sizes l
```

To preview without model downloads: `--dry-run`. After interruption: `--resume`. If your best checkpoints live elsewhere, override `--s-best` or `--l-best`.

## Reporting
- Primary: Fusion AP50/AP50-95 and F1 at fixed confidence 0.25.
- Secondary: macro signal AP50, Chr17/HER2 AP, nucleus mask AP50-95, training time/VRAM.
- Do not use old counting MAE to claim success under the *new* pathologist exclusion rules. Counting pipeline remains deliberately unchanged in this PR; rule semantics need pathologist agreement and explicit evaluation masks first.
- This experimental split is **not leakage-safe independent test data**; it supports an internal ablation only.
- If P3 attention runs out of VRAM at batch=2, stop the experiment, report the OOM and redesign attention/windowing. Do not silently change just one arm's batch size. Baselines at original batch=8 are not a fair continued-training comparator when new paired runs use batch=2.
- Because relocation also removes pretrained P5 blocks, a negative result cannot distinguish losing useful deep features from insufficient P3 training. Future follow-ups should compare add-only P3 blocks and independent SPPF vs C2PSA ablations.
