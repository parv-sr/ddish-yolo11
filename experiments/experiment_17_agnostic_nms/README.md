# Experiment 17 — class-agnostic signal NMS

Inference-only ablation of the frozen Experiment 16 best.pt. Original SNG validation (300) and HBCH test (242); source manifest must match the checkpoint. No training, nucleus changes, or confidence calibration.

Validation evaluates class-aware IoU .70 (baseline) plus aware and agnostic NMS at .50/.55/.60/.65. Each image is forwarded once; each NMS setting receives an independent clone of the raw decoded predictions, not previously suppressed boxes. Fixed confidence .25, AP floor .001, max_det 300. Lock the agnostic candidate with highest macro F1 at 3px (ties: AP at 3px, then higher NMS IoU). Test only the baseline, locked agnostic candidate and class-aware control at its matching IoU. If the agnostic candidate does not beat baseline validation F1, record baseline as preferred, but still report the predeclared ablation on test. No test tuning. Class-agnostic matching metrics are distinct from class-agnostic NMS.

From repository root (Windows CMD example):

```cmd
uv run --no-sync python -m experiments.experiment_17_agnostic_nms.run --dataset-root "C:\Users\parv\Desktop\ddish\full_patch_data"
```

Use --weights or --run-root to override defaults. Outputs runs/experiment_17_agnostic_nms/metrics.json and exactly five seed-42 random test overlays comparing GT, baseline and selected NMS. Includes all signal AP/PRF1 and centre/IoU diagnostics; no prediction dumps or counting metrics. Nucleus evaluation is omitted because the nucleus head and its post-processing are unchanged. Repeated use of this test specimen is exploratory, not a fresh confirmatory study.
