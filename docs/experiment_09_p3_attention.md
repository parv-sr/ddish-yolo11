# Experiment 09 — Add C2PSA at P3, retain original P5 SPPF + C2PSA

## Question
Does **adding** high-resolution attention at YOLO11 P3 improve Fusion detection?
Experiment 08 *relocated* both SPPF and C2PSA away from pretrained P5 and was negative; this experiment leaves the original pretrained P5 blocks untouched.

## Architecture
- New registered variant: `p3_attention`.
- Standard pretrained `yolo11{size}-seg.pt` backbone/neck, including original P5 SPPF (layer 9) and C2PSA (layer 10).
- One freshly initialized `C2PSA(c,c,n=1)` at the P3 neck output (layer 16, stride 8).
- Existing P2 detection fusion, P3/P4/P5 nucleus mask branch, three signal classes, classifier trunk transfer and losses remain unchanged.
- No trained D-DISH `best.pt` / `last.pt` is used for initialization. This is a **new task fine-tune from standard Ultralytics pretrained weights**, not random initialization of every weight.

## Controlled protocol
Four sequential runs: YOLO11s control, YOLO11s + P3, YOLO11l control, YOLO11l + P3.
Each starts fresh from official YOLO11 pretrained checkpoint weights.
- Original 900 images; no new data under `data/raw`.
- Seed 42, legacy **random 720/180 split** for experimental continuity, not an independent leakage-safe specimen holdout.
- **200 maximum epochs**, with **early stopping on total validation loss** (segmentation + detection), patience **30 consecutive epochs**, minimum absolute improvement **0.001**. Best checkpoint is still selected by validation loss. Both arms use identical stopping settings; each arm may stop at a different epoch.
- AdamW + cosine schedule (200-epoch budget), LR 1e-4; geometric augmentations; P2 detection.
- **Batch size 2 in all four arms** for RTX A4500 memory; do not compare these as an exact like-for-like reproduction of prior batch-size-8 experiments. Compare against the new matched control for the same size.
- Each evaluation uses best.pt with batch size 1, conf 0.001, fixed conf 0.25, IoU 0.70, max_det 300.
- Increased `max_time_img` allowance in postprocess to avoid premature NMS termination in AP sweeps. Watch output for any remaining `NMS time limit` warnings.

## Launch from repository root

```bash
git switch main
git pull --ff-only
uv run --no-sync python -m unittest discover -s tests -v
uv run --no-sync python -m scripts.run_p3_attention --smoke-only
set -o pipefail
uv run --no-sync python -m scripts.run_p3_attention 2>&1 | tee experiment_09_p3_attention.log
```

If only the small model is desired initially:
```bash
uv run --no-sync python -m scripts.run_p3_attention --sizes s
```
To run only the modified branch (less controlled), use `--arms p3_attention`.
After interruption: `--resume`. The runner recognizes an early-stopped checkpoint as complete and automatically evaluates `best.pt`; it never resumes training a run that already stopped. You can override `--early-stop-patience` or `--early-stop-min-delta` for a **new** matched experiment.

**Existing sessions are unaffected:** Pulling this commit does not modify a currently running Python process. In particular, an existing 50-epoch run is not upgraded to 200 epochs by pulling and resuming: its saved cosine schedule and early-stopping protocol are different, so the runner rejects mismatched resumes. Start a separate `--run-root` for the new 200-epoch protocol and keep old results intact.
To preview commands: `--dry-run`.

Outputs:
```text
runs/experiment_09_p3_attention/
  yolo11s/
    control/
      best.pt
      last.pt
      evaluation_best_bs1/metrics.json
    p3_attention/
      ...
  yolo11l/
    control/
      ...
    p3_attention/
      ...
```

## Report
Primary Fusion AP50, AP50–95 and recall/F1 at fixed confidence. Secondary Chr17, HER2, nucleus AP, Dice, parameter count, per-epoch time, VRAM, counting MAE *under unchanged legacy definitions* only.

This is one run per model/arm: perform additional seeds and a leakage-safe independent test before publication. The pathologists' new cell-eligibility rules are **not** introduced in this architectural ablation.
