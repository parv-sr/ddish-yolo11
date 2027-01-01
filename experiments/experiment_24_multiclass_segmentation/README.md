# Experiment 24 — Seven-class mask head

Warm-start Experiment 18 AP3 best.pt, strict source manifest verification. Preserve the existing backbone, P3 attention, P2 signal head, segmentation mask prototypes and original valid-nucleus classifier row. Expand each P3/P4/P5 segmentation classifier from 1 to 7 outputs; six new rows initialized independently. Jointly fine-tune all weights with the same AdamW and paired D4 augmentation, equal task losses, native 256px and 720/242/300 splits. Original signal boxes remain detector training targets, including excluded nuclei; all seven original mask classes supervise the segmentation head with original COCO boxes and masks. Clusters not learned. Corrected eligible GT derived from Experiment 23 rule only, no deletion of originals.

Checkpoint selection: maximum validation AP@3px after predicted combined filtering (inside any valid mask and outside every exclusion mask); patience 30, min delta .001. Signal confidence .25, mask confidence .25, NMS .70 class-aware, AP minimum .001, max_det 300. Exclusion overrides valid mask when conflicting. Compare raw, predicted exclusion only, predicted combined, predicted minimum-two-signal rule, plus same-detector human-mask oracle variants. Minimum-two rule uses unique valid nucleus and >=2 confident objects regardless of class, Fusion counts as one; no two-colour rule. AP conditional on fixed mask/support confidence. Report seven-class and pooled valid/excluded mask metrics, raw detection on original GT, all clinically eligible signal metrics and five predicted-mask comparison overlays. No counting or cluster estimation. Warm-started comparison, not a clean architecture-only ablation; clinical counting not validated.

Windows CMD:
```cmd
uv run --no-sync python -m experiments.experiment_24_multiclass_segmentation.run --dataset-root "C:\Users\parv\Desktop\ddish\full_patch_data" --batch-size 16 --workers 2 --precision bf16 --fused-adamw --cudnn-benchmark --tf32 --channels-last --smoke-only
uv run --no-sync python -m experiments.experiment_24_multiclass_segmentation.run --dataset-root "C:\Users\parv\Desktop\ddish\full_patch_data" --batch-size 16 --workers 2 --precision bf16 --fused-adamw --cudnn-benchmark --tf32 --channels-last
```

Outputs: runs/experiment_24_multiclass_segmentation/{best.pt,last.pt,history.csv,metrics.json,overlays/}. Smoke writes no run outputs. Use identical flags plus --resume after interruption.
