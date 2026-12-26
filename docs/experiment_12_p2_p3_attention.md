# Experiment 12: Joint P2 + P3 C2PSA (YOLO11l)

## Hypothesis

The previous experiments found that P3-only extra attention was stronger for
Fusion than P2-only attention. P2-only attention showed a precision/recall
tradeoff, including a substantial Fusion recall loss. Can applying attention
at **both P3 and P2** provide complementary contextual and fine-resolution
information and improve gene-signal detection?

This is a distinct combined-attention ablation, not a transfer of learned
parameters from Experiment 09 or 11.

## Architecture

- Keep original official pretrained YOLO11l P5 SPPF (layer 9) and C2PSA
  (layer 10) unchanged at initialization.
- Add one new `C2PSA(c, c, n=1, e=0.5)` on P3 neck layer 16 (stride 8),
  **before** subsequent neck feature aggregation.
- Upsample this refined P3, concatenate with backbone P2, process using
  existing `p2_fusion` C3k2, then apply one additional freshly initialized
  `C2PSA(c, c, n=1, e=0.5)` on fused P2 (stride 4).
- Signal detection: P2/P3/P4/P5, three gene-signal classes.
- Nucleus segmentation: P3/P4/P5. The P3 modification affects that branch
  and downstream neck features; the P2 attention module only directly affects
  the P2 signal-detection input.
- Two added blocks are trained jointly, both initialized afresh. The backbone,
  neck and compatible heads are initialized from official Ultralytics
  `yolo11l-seg.pt` and `yolo11l.pt`, matching previous variants.
- Training does **not** warm-start from any D-DISH `best.pt`.

```text
Pretrained backbone + neck (pretrained P5 SPPF and C2PSA intact)
                             |
                    Neck layer 16 P3
                             |
                     NEW P3 C2PSA
                       /         \
       P3/P4/P5 heads and       upsample + backbone P2
       bottom-up aggregation           |
                                   P2 C3k2 fusion
                                        |
                                 NEW P2 C2PSA
                                        |
                                 P2 detection head
```

## Identical experiment protocol

- 900 original annotated patches (3 slides), random seed-42 split of
  720 train / 180 validation; verify slide identities before training.
- YOLO11l, geometric augmentation, batch size 2, learning rate `1e-4`,
  AdamW and cosine schedule.
- Max 200 epochs, early-stop patience 30, minimum total validation-loss
  improvement 0.001; evaluate the saved `best.pt`.
- Evaluation: batch size 1, minimum AP confidence 0.001, fixed P/R/F1
  confidence 0.25, NMS IoU 0.70, max detections 300.
- Primary comparisons: per-class Fusion P, R, F1, AP50, AP50–95;
  secondary overall signal macro metrics and Chr17/HER2 performance.
  Nucleus-segmentation metrics remain a safety check.
- This is preliminary single-seed, random-patch validation—not evidence
  of patient-level generalization or statistical significance.

**Do not retrain any control or prior attention arm.** Compare with:

```text
runs/experiment_09_p3_attention/yolo11l/control/evaluation_best_bs1/metrics.json
runs/experiment_09_p3_attention/yolo11l/p3_attention/evaluation_best_bs1/metrics.json
runs/experiment_11_p2_attention/yolo11l/p2_attention/evaluation_best_bs1/metrics.json
runs/experiment_12_p2_p3_attention/yolo11l/p2_p3_attention/evaluation_best_bs1/metrics.json
```

## Run (Windows CMD, from the repository root)

```cmd
git pull --ff-only
uv run --no-sync python -m unittest tests.test_p2_p3_attention -v
uv run --no-sync python -m scripts.run_p2_p3_attention --smoke-only
uv run --no-sync python -m scripts.run_p2_p3_attention
```

The smoke test makes a full optimizer step and checks that *both* new
attention blocks receive gradients. It also reports peak PyTorch CUDA memory.
The runner checks that CUDA is available **before creating run directories**
and aborts rather than accidentally training on CPU. Confirm that your CUDA
PyTorch installation is working before starting.

Outputs:

```text
runs/experiment_12_p2_p3_attention/yolo11l/p2_p3_attention/
  last.pt
  best.pt
  history.csv
  evaluation_best_bs1/metrics.json
```

Experiment 12 prints training progress after batch 1 and every 10 batches,
including stage elapsed time and PyTorch CUDA allocated/reserved memory. This
logging is optional in the general trainer and does not alter optimization.
If the initial training run is so slow that no epoch completes, press Ctrl+C;
there is no checkpoint to resume from. Keep the old incomplete folder intact
and restart with a fresh run root:

```cmd
uv run --no-sync python -m scripts.run_p2_p3_attention --run-root runs/experiment_12_diagnostic
```

Use `--resume` only after this exact Experiment 12 run has a compatible
`last.pt`. An interrupted run *before* the first checkpoint is not
resumable: inspect or relocate the partial output folder. For a fresh
directory use `--run-root runs/experiment_12_p2_p3_fresh`. Never delete
Experiment 09 or 11 outputs.

## Follow-up

If joint P2/P3 does not surpass P3-only attention, retain P3 as the
single-seed leading architecture and investigate neck/FPN-PAN fusion and
SPPF modifications. P4 attention is a distinct possible ablation but
lower-priority until we understand whether improved semantic/contextual
aggregation helps tiny Fusion signal detection.
