# Experiment 22 — Oracle eligibility

Frozen Experiment 18 AP3 best.pt, same dataset fingerprints. One detector forward pass per validation/test patch, unmodified original RGB. Ground-truth region annotations replace predicted segmentation, not ground-truth signals. All rules evaluated with original GT unchanged, same-class greedy centre matching at 3px, NMS .70, confidence .25, min AP confidence .001, max_det 300.

Compare baseline, reject any exclusion, inside nucleus, inside nucleus without exclusion, unique nucleus without exclusion, unique nucleus with two-colour context, and each exclusion category independently. Two-colour proxy requires at least two confident predictions and both colours in the same unambiguous nucleus after rejecting exclusion-overlapping predictions; Fusion contributes both colours. At fixed .25, only predictions >=.25 activate a nucleus; AP uses surviving ranking >=.001 conditional on that fixed gate. No masking input pixels; isolate post-processing effect. Re-match predictions after filtering. Compare classwise and macro P/R/F1/AP, TP/FP/FN and changes against baseline. Audit GT centres against original regions and apply same rules to GT itself separately on all splits to reveal annotation/rule incompatibility. No tuning on test. Five random test comparison overlays.

Oracle region information is unavailable at normal inference. This is a diagnostic, not deployable performance or clinical counting accuracy. Full clinical rules (doublets, clusters, selection of representative tumour population) are not implemented. No count estimation metrics, training, or new dependencies.

Windows CMD:
```cmd
uv run --no-sync python -m experiments.experiment_22_oracle_eligibility.run --dataset-root "C:\Users\parv\Desktop\ddish\full_patch_data"
```
Output: runs/experiment_22_oracle_eligibility/metrics.json and overlays. Nonempty output directory rejected.
