# Experiment 23 — Corrected-GT oracle

Repeats Experiment 22 using the frozen Experiment 18 AP3 best.pt and exact original data fingerprints. The only change to the evaluation target is removal of signal GT with centres inside the union of original exclusion regions, following the confirmed clinical exclusion convention. Retain all other GT, including outside annotated nuclei and cluster-overlapping signals. Preserve original COCO files, original region classes/reasons and training supervision. No training.

Compare all 12 Experiment 22 policies against identical corrected GT, re-matching from scratch at 3px. Original RGB, class-aware NMS .70, confidence .25, AP minimum .001, max_det 300. Baseline has no prediction filtering; no ignore regions. Standard centre matching may cross a region boundary. Two-colour AP remains conditional on fixed-confidence support. No test selection or tuning. Report per-class and macro P/R/F1/AP, TP/FP/FN and deltas, original GT audit, classwise removed/retained totals, original region geometry and exclusion-category overlaps. Expected corrected totals from Exp22: train 16401, validation 5939, test 12916. Five seed-42 test overlays show corrected GT and the same comparison policies as Exp22.

Run (Windows CMD):
```cmd
uv run --no-sync python -m experiments.experiment_23_corrected_gt_oracle.run --dataset-root "C:\Users\parv\Desktop\ddish\full_patch_data"
```
Output: runs/experiment_23_corrected_gt_oracle/metrics.json and overlays. Nonempty output directories rejected. Oracle uses human mask information and does not demonstrate deployable pipeline performance or clinical counting accuracy.
