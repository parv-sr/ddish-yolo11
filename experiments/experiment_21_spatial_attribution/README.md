# Experiment 21: Spatial attribution

Read-only diagnostic of Experiment 18 AP3 best.pt, using the exact pathologist-only manifest and original COCO annotations. Validation and test only. Confidence .25, class-aware NMS .70, minimum confidence .001, max_det 300. Reuses Experiment 20 error classification. BG_FP means a prediction centre more than 5px from every three-class ground-truth centre (or no such ground truth in the patch).

Independently mark inside annotated nucleus, exclusion region, and HER2 cluster. Use continuous polygon membership including edges, COCO RLE pixel lookup, or a clipped bounding box if an exclusion/cluster has no segmentation. Invalid nonempty segmentation fails explicitly. Original COCO category names are retained. Report overlapping marginals and all eight mutually exclusive intersections; repeated regions of the same category count only once per prediction. Report annotation geometry and image-level region availability to contextualize absence of overlaps. Include matched TP spatial attribution as a descriptive reference and original error subtype totals for reconciliation. No clinical conclusions from overlap alone; outside annotated nuclei does not imply outside all nuclei.

Run from repo root (Windows CMD):
```cmd
uv run --no-sync python -m experiments.experiment_21_spatial_attribution.run --dataset-root "C:\Users\parv\Desktop\ddish\full_patch_data"
```

Output: runs/experiment_21_spatial_attribution/metrics.json and five seed-42 random test overlays (raw, GT regions, BG_FP centres with membership labels). No prediction dumps, no retraining, no counting metrics, no dependencies. Nonempty output directories rejected.
