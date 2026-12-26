# Experiment 11 — P2-only added C2PSA versus prior P3 attention

## Research question
Does placing the *additional* C2PSA at P2 (stride 4), rather than P3
(stride 8), improve fine-scale D-DISH gene-signal detection?

Only the **newly added** attention module moves: the original pretrained P5
SPPF (layer 9) and C2PSA (layer 10) remain intact.

## Architecture and controlled comparison

- Baseline: pretrained YOLO11l + existing P2 fusion + original P5 SPPF/C2PSA,
  no added high-resolution attention (Experiment 09 control).
- Experiment 09: add one C2PSA at P3 neck output (stride 8), retain P5 modules.
- **Experiment 11: add one C2PSA at fused P2 detection feature (stride 4),
  retain P5 modules; do NOT add an extra P3 attention block.**
- P2 input is the existing P3-upsample + backbone-P2 C3k2 fusion output.
- The new P2 C2PSA only directly refines the P2 signal-detection feature.
  P3/P4/P5 segmentation head inputs are not directly modified.
- Fresh official pretrained yolo11l-seg.pt backbone/neck and yolo11l.pt
  classifier-trunk weights. Never warm-start from an earlier D-DISH best.pt.
- Four detection scales P2/P3/P4/P5 and 3 signal classes
  (Fusion, Chr17, HER2). Nucleus segmentation branch unchanged.
- Match Experiment 09: original 900 patches, random 720/180 split, seed 42,
  batch size 2, geometric augmentation, AdamW, 1e-4 LR, cosine schedule,
  200 maximum epochs, early stopping on total validation loss with patience 30
  and absolute min-delta 0.001.
- Use identical best.pt evaluation (batch 1, AP conf 0.001, fixed PRF1 conf
  0.25, NMS IoU 0.70, max detections 300). Compare per-class precision,
  recall, F1, AP50, AP50–95 and nucleus segmentation statistics.
- All three models must be compared only when they use the same 900-image
  annotation set, split and evaluation protocol. This is a preliminary random-
  split ablation, not a leakage-safe subject-held-out performance claim.

## Run (PowerShell, repository root)

After pulling latest main, first run tests:

```powershell
git pull --ff-only
uv run --no-sync python -m unittest tests.test_p2_attention -v
```

Before a full training job, verify the GPU can execute **both forward and
backward** passes with the exact proposed batch size:

```powershell
uv run --no-sync python -m scripts.run_p2_attention --smoke-only
```

Smoke prints PyTorch peak CUDA memory (allocated and reserved) and verifies
the new P2 attention parameters receive finite gradients. CUDA OOM means the
run does not fit *with these settings*: do not assume a forward-only fit is
sufficient. The full training run also needs optimizer state and loader memory.

Launch only the P2 attention arm (default is YOLO11l):

```powershell
uv run --no-sync python -m scripts.run_p2_attention
```

**Reuse the existing Experiment 09 YOLO11l control**: do not run a new
control arm. The default P2 command above trains and evaluates only
`p2_attention`. For the final table, compare:

```text
runs/experiment_09_p3_attention/yolo11l/control/evaluation_best_bs1/metrics.json
runs/experiment_09_p3_attention/yolo11l/p3_attention/evaluation_best_bs1/metrics.json
runs/experiment_11_p2_attention/yolo11l/p2_attention/evaluation_best_bs1/metrics.json
```

The previous checkpoints remain untouched. Verify the original control
used the same 900 patches, 720/180 split, seed, batch size, augmentation,
epoch budget, early-stopping settings and evaluation thresholds.

For a compatible already-started P2 run, append `--resume`.
If the 12 GB GPU cannot complete the smoke test at batch size 2, prefer a GPU
with sufficient VRAM for the **same batch-size-2 protocol**. Using batch size
1 is possible via `--batch-size 1`, but changes the comparison protocol,
so repeat control/P3 arms at that batch size before making architectural
attribution. Do not silently change settings for a partly trained run.

Outputs:

```text
runs/experiment_11_p2_attention/yolo11l/p2_attention/
  best.pt
  last.pt
  history.csv
  evaluation_best_bs1/metrics.json
```

## Interpretation

Primary decision: Fusion AP50, AP50–95, recall, and F1 on the fixed 180-image
validation set. Secondary: Chr17, HER2, nucleus metrics; look for notable
precision/false-positive tradeoffs. P2 spatial resolution is 4x P3 positions;
global-attention activation memory may be substantially higher.

If P2 is a meaningful gain, repeat experiments with independent seeds and
subject-grouped validation. If P2 fails, investigate feature aggregation,
SPPF/PAN-style pooling, or alternative attention mechanisms. A combined
P2+P3 model is a **separate follow-on ablation**; adding it now would not
isolate attention placement.
