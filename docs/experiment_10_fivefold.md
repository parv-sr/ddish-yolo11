# Experiment 10 — Unified YOLO11l six-class signal detection, five fixed subject folds

**This experiment is fully isolated from existing `src.train`, `src.dataset`, and original `data/raw` studies.**

## Dataset

`/data1/2025aiz0003/YOLO_TRAIN_DATA/` has exactly five *preassigned* held-out folds:
`50217_SK`, `502452_SJ`, `502459_SJ`, `6291_SJ`, `6888_SJ`.

Each folder has `images/*.png`, `labels/*.txt` (YOLO normalized xywh detection boxes), and `data.yaml`. The six class IDs are **preserved exactly**:

| ID | Label |
|---:|---|
| 0 | HER2_cluster3 |
| 1 | HER2_cluster6 |
| 2 | HER2_cluster12 |
| 3 | fusion(Her2+Chr17) |
| 4 | pink(Chr17) |
| 5 | black(Her2) |

The input images are RGB nucleus crops of **variable spatial sizes and aspect ratios**, not the original 256x256 patches. We letterbox to 256x256, preserve aspect ratio and correctly transform all normalized boxes; empty label files are genuine background-only examples. Training-only horizontal flips and 90-degree rotations reuse the original D-DISH geometric augmentation; validation and test crops are unaugmented.

**No nucleus ground-truth masks exist** in these labels. We use the existing unified `ClassifierTransferYOLO` backbone/neck, original P2 signal detection branch, and pretrained detection classifier trunk with a *new six-class output*. The nucleus segmentation branch remains in the architecture but is frozen and not trained or evaluated, rather than fabricating mask targets. This is a six-class signal detection evaluation, **not nucleus segmentation**.

## Fixed held-out design

Exactly five runs, each holding out **one whole folder** as the final test subject. The other four are used for training; a reproducible 10% *grouped by source tile* subset of those four is used for best-checkpoint validation. The test fold is never used for optimization or best-checkpoint selection.

Each of the five independent runs starts from the official `yolo11l-seg.pt` and `yolo11l.pt` pretrained checkpoints, **never any D-DISH `best.pt`**. The default training protocol is 50 epochs, batch size 8, 256px images, AdamW LR 1e-4, cosine schedule, seed 42. Batch size and epochs can be overridden via CLI; use the same values for every fold for a fair comparison.

Validation loss selects `best.pt`; it is evaluated exactly once against the held-out test folder at confidence 0.001 for AP and fixed confidence 0.25 for precision/recall/F1, IoU match 0.50, NMS IoU 0.70, max detections 300. The pipeline attempts compiled torchvision NMS with a 20s/image postprocessing time allowance.

## Commands (IIT server)

```bash
cd /home/2025aiz0003/parv/ddish-yolo11
git switch main && git pull --ff-only
uv run --no-sync python -m unittest discover -s tests -v

# Read only: confirm labels, class mapping and partitions before GPU work.
uv run --no-sync python -m experiments.fivefold.run --prepare-only

# One fold, one optimizer step to validate six-class training on your GPU.
uv run --no-sync python -m experiments.fivefold.run --folds 50217_SK --smoke-only

# Run all five folds sequentially. tmux is recommended for long SSH sessions.
set -o pipefail
uv run --no-sync python -m experiments.fivefold.run \
  2>&1 | tee experiment_10_fivefold.log
```

If interrupted, resume without retraining completed folds:

```bash
uv run --no-sync python -m experiments.fivefold.run --resume \
  2>&1 | tee -a experiment_10_fivefold.log
```

Run a particular fold by adding `--folds 502452_SJ`. If GPU memory is insufficient, stop before completing the experiment and restart all five in a new `--run-root` with a uniformly smaller `--batch-size` (e.g. `4`). Do not change batch size midway: the resume guard rejects inconsistent protocols.

## Performance investigation and opt-in CUDA acceleration

**Keep the current running job untouched.** Editing the code on disk does not
change the already-running Python process. If a run is paused, use
`--resume --profile` with unchanged training options to obtain a per-epoch
`performance.csv`. Profiling is compatible with old Experiment 10 checkpoints.

```bash
# In a second SSH terminal while training runs:
nvidia-smi
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
ps -u "$USER" -o pid,ppid,%cpu,%mem,rss,etime,stat,cmd --sort=-%cpu | head -20
free -h
vmstat 1 5
```

The separate, explicitly opt-in speed switches are:
- `--fused-adamw`: CUDA fused AdamW optimizer (rather than default foreach).
- `--amp-bf16`: mixed-precision BF16 convolution/linear kernels, provided the
  NVIDIA GPU supports BF16; no FP16 GradScaler is used.
- `--cudnn-benchmark`: let cuDNN choose the best conv algorithm for fixed 256px inputs.
- `--tf32`: allow TensorFloat-32 fast matmul kernels.
- `--profile`: separate train/validation/checkpoint times and log CPU/GPU memory.

**Do not silently enable these midway through a fold or between folds.** The
optimizer and numerical precision change the training protocol, so checkpoint
metadata refuses an incompatible resume. For a *fresh* accelerated five-fold
study, use a **different** run root consistently for every fold:

```bash
uv run --no-sync python -m experiments.fivefold.run \
  --run-root runs/experiment_10_fivefold_yolo11l_accelerated \
  --fused-adamw --amp-bf16 --cudnn-benchmark --tf32 --profile \
  --folds 50217_SK --smoke-only

uv run --no-sync python -m experiments.fivefold.run \
  --run-root runs/experiment_10_fivefold_yolo11l_accelerated \
  --fused-adamw --amp-bf16 --cudnn-benchmark --tf32 --profile
```

Changes to these numerical settings require empirical verification of
convergence and per-class AP. Lower epoch time is not guaranteed if the
bottleneck is the CPU image pipeline, file I/O, GPU sharing, or thermal/power
throttling. Fusing Conv+BatchNorm weights is an **inference-only** optimization
and should not be applied to a BN-training network. NMS acceleration affects
test evaluation only; NMS is not called in the training loop.

## Outputs

```text
runs/experiment_10_fivefold_yolo11l/
  50217_SK/
    manifest.json
    history.csv
    last.pt
    best.pt
    evaluation/
      metrics.json
      metrics.csv
  502452_SJ/
    ...
  502459_SJ/
    ...
  6291_SJ/
    ...
  6888_SJ/
    ...
  summary.json
```

Each per-fold CSV uses the submitted spreadsheet's `VAL Batch / Class / Images / Instances / P / R / mAP` organization, with **F1** and **AP50** included. `summary.json` reports five-fold mean and sample standard deviation. No XLSX is generated yet; the reference workbook will be populated once completed metrics exist.

**Important limitations:**
- Class `HER2_cluster12` is absent from all five supplied fold statistics; it cannot have a measured AP. `HER2_cluster6` appears only in two folders, so estimates will be unstable. Classes absent from a test fold have N/A AP, not zero.
- P/R/F1 here use a fixed confidence of 0.25, so values are not necessarily directly comparable to Ultralytics' internally optimized P/R values in the reference spreadsheet.
- Different subjects have different numbers of crops and different class frequencies. Report every fold and macro means, not only one pooled metric.
- Model-selection validation and subject-held-out testing are distinct. This preserves the lab-defined five folds; it does not require a sixth folder.
- Predictions are letterboxed to 256px, so box metrics are evaluated in that same transformed coordinate system.
