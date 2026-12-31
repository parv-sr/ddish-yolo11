# Experiment 18 — pathologist-only baseline

Fixed subject-level split: 502459_HBCH (720 train), 6888_HBCH (242 validation), 503776_SNG (300 test). The three intern-annotated SNG subjects are excluded completely. Use original pathologist annotations, not partially revised exhaustive labels. Three-class clinically eligible signal detection and nucleus segmentation; the existing exclusion and cluster categories are omitted as in prior baselines, not treated as explicit spatial ignore regions.

Fresh official pretrained initialization, identical P3 attention/P2 signal architecture and joint loss to Experiment 16. Seed 42, paired D4 augmentation, 200 maximum epochs, patience 30, min_delta .001 for early stopping, exact highest validation class-aware macro AP@3px checkpoint. Both AP@3px and conventional mAP50-95 are computed on the same validation predictions every epoch; AP@3px alone controls early stopping and selection. Class-aware NMS IoU .70, AP confidence floor .001, fixed PRF1 confidence .25, max_det 300. Original box geometry preserved. Centre matching at 1/2/3/5 px and conventional IoU metrics reported on all splits, plus nucleus metrics. Prior experiments' defaults remain unchanged.

Expected dataset layout: each subject under --dataset-root with patches/ and initial_annotations/instances_default.json. The original source JSON and image bytes are fingerprinted. Resume verifies the entire protocol. This cannot independently verify clinical annotation consistency; the source annotation policy is assumed based on provenance. One subject per split; SNG has been used in earlier experiments, so cross-site evaluation is exploratory rather than an untouched confirmatory test.

Windows CMD, from repository root:

```cmd
uv run --no-sync python -m experiments.experiment_18_pathologist_baseline.run --dataset-root "C:\Users\parv\Desktop\ddish\full_patch_data" --batch-size 32 --workers 2 --precision bf16 --fused-adamw --cudnn-benchmark --tf32 --channels-last
```

Outputs under runs/experiment_18_pathologist_ap3/: best.pt, last.pt, history.csv, metrics.json, five seed-42 test overlays. No prediction dumps or counting error metrics. --prepare-only checks the input without CUDA; --smoke-only runs one train and validation batch and the signal AP evaluation without saving training outputs.

The previous IoU-selected run remains under runs/experiment_18_pathologist_baseline/. Do not resume its checkpoints under the new selection protocol; start fresh. AP@3px uses confidence-ordered one-to-one same-class nearest-centre matching within 3 pixels, 101-point interpolated AP and a macro average over classes present in validation.
