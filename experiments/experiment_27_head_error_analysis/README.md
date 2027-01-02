# Experiment 27 — frozen head error analysis

No training. Default Exp24 best.pt, optional --experiments 24 26 (or 24 25 26). Exp24 always included as fixed baseline. Original data and checkpoints untouched. Same native 256px, splits, class-aware NMS .70, max_det 300, minimum AP confidence .001, P/R/F1 confidence .25, and original corrected GT as Exp24. All three splits. Check checkpoint protocol and original dataset manifest, strict weight load, verify best rather than last checkpoint. Uses one forward pass per patch per model.

Mask analysis:
- AP50/mAP50–95/P/R/F1 ignoring class, and confidence-ordered one-to-one IoU >=.5 matches ignoring class. Shows whether masks find the annotated region and whether the label agrees. Confusion matrix rows GT, columns predicted; explicit unmatched/missed entries. Original seven GT reasons vs predicted model-specific classes, including Exp26 stromal.
- Per-class class-aware FP categories: duplicate same class, wrong label at IoU50, partial overlap (.1 to <.5), no meaningful overlap (<.1). GT coverage by maximum IoU, not one-to-one. Matched-only Dice is conditional.
- Original clinical valid/excluded mask metrics for comparison, before signal rules. Candidate prediction treated as valid for Exp26. Mask class targets differ across models.

Signal analysis:
- Exp20 taxonomy (same 3px matching, >5px nearest is background relative to annotation, otherwise ambiguous). Original and corrected GT, before filtering and final minimum-two rule with predicted/human masks.
- Per-class P/R/F1/AP3 for all original Exp24 policies, confusion of wrong-class predictions, confidence quantiles for each error type, and fixed-confidence counts reconciled with standard metrics.
- Trace identities of initial corrected-GT correct/incorrect detections removed by exclusions, outside candidate, ambiguous membership, or insufficient signals. Counts by touching exclusion mask class are nonexclusive. These are not rematched net TP losses.
- Comparisons against Exp24 and optional locally saved metrics replay check. No threshold sweep or adjustment; no gradient measurements or causality claims. Unannotated true signals can be counted as false positives.

Windows CMD:
```cmd
uv run --no-sync python -m experiments.experiment_27_head_error_analysis.run --dataset-root "C:\Users\parv\Desktop\ddish\full_patch_data" --experiments 24 26
```
Omit --experiments for Exp24 only. Add 25 for binary comparator. Optional --runs-dir if checkpoint directories moved; --run-root for a new output folder. Writes one metrics.json (complete flag, updated after each model) and five standard test overlays per selected model. No model checkpoints or per-prediction dumps. Tests in tests/test_head_error_analysis.py; GPU run not verified here.
