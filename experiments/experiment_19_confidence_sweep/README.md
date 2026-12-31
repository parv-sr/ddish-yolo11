# Experiments 19 and 20 — frozen Experiment 18 diagnostics

No retraining, no weights modified, no new dependencies. Both require the exact pathologist-only AP3 checkpoint and dataset fingerprints.

19: retain class-aware NMS .70, min confidence .001 and max_det 300. Sweep each class independently on validation at .001, .01 through .99, .995. Select highest F1 at 3px (ties precision then higher threshold). Apply locked thresholds to test once, compare .25 baseline. Report TP/FP/FN, precision, recall, F1, full-ranking AP and truncated AP. AP is not itself optimized by choosing an operating threshold. Five test comparison overlays. No prediction dumps.

20: fixed confidence .25 and same NMS, capture exact classifier-input features for surviving anchors with runtime score and NMS replay checks. Separate by scale and predicted class; distinguish TP, duplicate, wrong-class-near, background-far and ambiguous relative to clinical labels. Centered covariance spectrum on fit subset; balanced standardized ridge probes with confidence-only and combined controls on disjoint validation patches and locked SNG transfer. Fixed seed 42, 75/25 image split, no test fitting. Sparse strata skipped. Spectral differences are descriptive, not evidence that deleting a direction helps; FP labels may include intentionally excluded signals. No cross-scale pooling. No new model checkpoints.

Windows CMD from repository root:
```cmd
uv run --no-sync python -m experiments.experiment_19_confidence_sweep.run --dataset-root "C:\Users\parv\Desktop\ddish\full_patch_data"
uv run --no-sync python -m experiments.experiment_20_spectral_probe.run --dataset-root "C:\Users\parv\Desktop\ddish\full_patch_data"
```
Outputs: runs/experiment_19_confidence_sweep/metrics.json and overlays; runs/experiment_20_spectral_probe/metrics.json. Both reject nonempty output directories.
