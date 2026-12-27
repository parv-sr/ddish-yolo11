# Experiment 13: YOLO11l + P3 attention, four classes, 50217_SK

A separate signal-only experiment for comparison against ddish-detr Experiment 02.
No earlier experiment is modified. Only subject 50217_SK is held out.
The four other subjects use the same seed-42 grouped 10% validation protocol.
The source loader, class remap, box clipping and portable source fingerprints
are ported from ddish-detr src/data/nuclei.py. No source files are changed.
Cluster6/Cluster12 annotations are omitted; their images remain in the dataset.

Class order: HER2 (black), Chr17 (pink), Fusion, HER2_cluster3.
Expected first fold:
- Train 10,917; objects [18651,14053,3062,112]; empty 3548; clipped 229
- Valid 1,216; objects [2044,1459,353,14]; empty 435; clipped 20
- Test 3,446; objects [3031,2559,593,194]; empty 1544; clipped 44

The model uses the existing Experiment 09 P3AttentionYOLO, P2 signal detection,
pretrained P5 SPPF/C2PSA, official YOLO11l detection and segmentation weights,
and a new four-class output. The nucleus segmentation head is frozen and not
executed. No trained D-DISH checkpoint is used for initialization.

The DETR-aligned settings are 256px, 200 max epochs, patience 30, min delta
0.001, AdamW 1e-4, weight decay 1e-4, cosine schedule, seed 42.
FP16 with GradScaler is the default; BF16 is available. YOLO retains its
existing aspect-preserving letterbox and geometric transforms (DETR uses
square resize) and detection loss/assignment. Validation loss chooses best.
No RAM caching is used on Windows. DataLoader workers use standard spawn.

Metrics use the existing YOLO 101-point AP and greedy matching, fixed confidence
0.25 and match IoU 0.50, AP floor 0.001, max detections 300. YOLO uses class-aware
NMS at 0.70 (DETR uses no NMS). Predicted boxes are mapped back into original
crop coordinates and clipped before matching. Same subjects and metric
definitions, but not identical architectures, optimizers' step counts,
image preprocessing or inference postprocessing. Treat timing across different
GPUs as system throughput, not a controlled architecture-speed comparison.

## Windows PowerShell (from the repository root)

Set DATA to the copied original six-class YOLO_TRAIN_DATA folder.
It must contain all five subject subfolders, each with images, labels,
and data.yaml. Preserve source file bytes when copying.

~~~powershell
$DATA = "D:\YOLO_TRAIN_DATA"
$MOD = "experiments.experiment_13_p3_heldout.run"
$FAST = @("--precision", "bf16", "--fused-adamw", "--cudnn-benchmark", "--tf32", "--channels-last")

nvidia-smi
uv run --no-sync python -m unittest experiments.experiment_13_p3_heldout.test_experiment -v
uv run --no-sync python -m $MOD --dataset-root $DATA --prepare-only
~~~

For an exact cross-machine identity check, copy the DETR prepared fold's
data/processed/experiment_02/50217_SK/manifest.json to Windows (e.g.
detr_50217_SK_manifest.json) and add --reference-manifest with that path
to any invocation. This checks every source image/label hash, split member,
class count and clipping/omission count. Counts alone do not prove identity.

Check BF16 support using:
~~~powershell
uv run --no-sync python -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
~~~

If BF16 unsupported or a BF16 kernel fails, change the precision argument to
fp16 (or fp32 for diagnosis), and keep the resulting flags for the full run.
A CUDA smoke/benchmark is required before full training.

~~~powershell
uv run --no-sync python -m $MOD --dataset-root $DATA --batch-size 2 --workers 2 @FAST --smoke-only
uv run --no-sync python -m $MOD --dataset-root $DATA --batch-size 2 --workers 2 @FAST --benchmark-steps 50 --warmup-steps 10
uv run --no-sync python -m $MOD --dataset-root $DATA --batch-size 4 --workers 2 @FAST --benchmark-steps 50 --warmup-steps 10
uv run --no-sync python -m $MOD --dataset-root $DATA --batch-size 8 --workers 2 @FAST --benchmark-steps 50 --warmup-steps 10
~~~

Run candidates separately, stop if a candidate OOMs, and do not run other
GPU jobs concurrently. Choose by images/s, finite gradients and headroom
in both allocated and reserved CUDA memory. Warmup is excluded from timing.
Smoke tests perform a training step plus a validation batch; benchmark modes
do not publish run artifacts. Smaller microbatches have more optimizer updates
per epoch. Use the selected batch size for the entire run.

## Full run (example batch 4, only after capacity testing)

~~~powershell
$BS = 4
$RUN = "runs/experiment_13_p3_heldout_bs$BS"
uv run --no-sync python -m $MOD --dataset-root $DATA --batch-size $BS --workers 2 @FAST --run-root $RUN
~~~

Add --resume with identical protocol and data to resume. A completed test
evaluation is not rerun on resume. Interrupted runs before the first
checkpoint require a fresh run root.

Outputs: $RUN/50217_SK/{manifest.json,best.pt,last.pt,history.csv,metrics.json}.
Epoch times and maximum-budget ETA reflect training+validation and exclude
checkpoint writes/test evaluation. The report uses the DETR signal_detection
JSON layout. No five-fold aggregate is produced.
