# Experiment 26 — Structural segmentation with minimum two-signal rule

Baseline: Experiment 24 (seven mask classes), not Experiment 25. Fresh official YOLO11l detection/segmentation initialization, all trainable; same P3 C2PSA, P2 detection, optimizer, seed, batch size, checkpoint selection and confidence thresholds. No prior D-DISH checkpoint. Only intended training change: four mask classes instead of seven.

| Original mask label | Training class |
| --- | --- |
| Nucleus | Candidate nucleus (0) |
| exclude_single_black_signal | Candidate nucleus (0) |
| exclude_single_red_signal | Candidate nucleus (0) |
| exclude_overlapping_red_signals | Candidate nucleus (0) |
| exclude_stromal_cell | Stromal (1) |
| exclude_overlapping_cells | Overlapping cells (2) |
| exclude_signal_on_periphery | Periphery (3) |

Expected mask counts (candidate/stromal/overlapping cells/periphery): train 8361/2431/833/1656; valid 2380/99/214/766; test 4579/860/780/789. All original instances, boxes, polygons and reasons retained, no mask union. Train the signal head on the same original three-class annotations. Incomplete signal annotations are unchanged.

Final prediction rule: keep signals uniquely associated with a candidate nucleus and outside any predicted structural exclusion; require at least two confident detected objects per nucleus, irrespective of colour. Fusion is one object. No biological overlapping-red-signal rejection yet; box overlap alone is not sufficient. Retain all six exclusions in corrected evaluation GT, including overlapping red, exactly as Exp24. Original human-mask oracle unchanged. Checkpoint selection remains max validation AP@3px after candidate-mask inclusion and structural exclusion, before minimum-two rule, for comparison. Confidence .25 for masks and signal support, .001 minimum AP confidence, class-aware NMS IoU .70, max_det 300.

Metrics.json: all existing detector policy reports with per-class P/R/F1/AP@3px and macro metrics, original GT raw detector, four-class mask metrics, candidate vs structural exclusion metrics, and original clinical valid-vs-excluded mask metrics (candidate predicted as valid before signal rules) for direct mask-stage comparison with Exp24. Four-class and structural pooled targets differ from Exp24; don't compare as though they were the same classes. Console prints per-class signal metrics for final minimum-two rule and raw detector original GT. Five deterministic test overlays. No clinical count validation, doublet or cluster estimation. Single seed and exploratory test.

Windows CMD:
```cmd
uv run --no-sync python -m experiments.experiment_26_structural_segmentation.run --dataset-root "C:\Users\parv\Desktop\ddish\full_patch_data" --batch-size 16 --workers 2 --precision bf16 --fused-adamw --cudnn-benchmark --tf32 --channels-last --smoke-only
uv run --no-sync python -m experiments.experiment_26_structural_segmentation.run --dataset-root "C:\Users\parv\Desktop\ddish\full_patch_data" --batch-size 16 --workers 2 --precision bf16 --fused-adamw --cudnn-benchmark --tf32 --channels-last
```

Outputs: runs/experiment_26_structural_segmentation/{best.pt,last.pt,history.csv,metrics.json,overlays/}. Identical flags plus --resume to resume. Smoke writes no run outputs.
