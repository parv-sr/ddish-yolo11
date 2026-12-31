# D-DISH YOLO11

A unified multitask YOLO11 framework for dual-colour dual in situ hybridisation (D-DISH) breast cancer microscopy. The model shares a pretrained backbone and feature pyramid between two tasks:

- **Nucleus instance segmentation:** delineate individual nuclei.
- **Gene-signal detection:** localise HER2 (black), Chr17 (pink) and Fusion signals.

The research focuses on detecting small, densely distributed signals while maintaining reliable performance across specimens and acquisition sites.

## Architecture

The current reference architecture is YOLO11l with an additional C2PSA attention block at the P3 neck output (stride 8). It retains the original pretrained P5 SPPF and C2PSA modules.

| Feature level | Stride | Signal detection | Nucleus segmentation |
| --- | --- | --- | --- |
| P2 | 4 | Yes | — |
| P3 | 8 | Yes | Yes |
| P4 | 16 | Yes | Yes |
| P5 | 32 | Yes | Yes |

A high-resolution P2 fusion branch supports small-object detection. Both task heads are trained jointly, using official YOLO11 detection and segmentation weights for compatible pretrained components and fresh initialisation for new layers.

## Research progress

- Attention-placement experiments investigate the effect of adding C2PSA at different feature resolutions. In the preliminary matched comparisons, P3-only attention performed better for Fusion than P2-only attention; P2-only attention showed a substantial Fusion recall trade-off. P3 attention is therefore the current reference architecture.
- Earlier random-patch experiments are useful for architectural ablations but do not establish generalisation to independent specimens. The current protocol separates specimens across training, validation and testing.
- Precision, recall and Fusion detection remain important areas for improvement. Cross-site evaluation also exposes differences in annotation-box geometry: IoU-based metrics can penalise centre-correct detections when box sizes differ substantially. Centre-distance metrics complement, rather than replace, standard IoU metrics.

Current work focuses on diagnosing detection errors, evaluating suppression and confidence calibration, and investigating learned feature representations before further architectural changes. The latest baseline protocol is defined in Experiment 16; its results are not yet reported here.

## Setup

Python 3.13 or newer, [uv](https://docs.astral.sh/uv/) and a CUDA-capable PyTorch installation are required for the current training pipeline. Use a PyTorch build compatible with the installed NVIDIA driver and GPU.

```bash
uv sync
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The examples below run from the repository root on Windows or Linux. Adjust the dataset path, batch size and precision for the available hardware.

## Data and evaluation protocol

The current SNG-to-HBCH protocol uses native 256 × 256 RGB patches:

| Partition | Specimens | Patches |
| --- | --- | ---: |
| Training | `503610SL-SNG`, `503674SL-SNG`, `503763SL-SNG` | 900 |
| Validation | `503776_SNG` | 300 |
| Test | `6888_HBCH` | 242 |

Each specimen directory contains `patches/` and `initial_annotations/instances_default.json` (COCO-format annotations). The default example dataset root is `data/full_patch_data/`. Source annotations and images are not modified; the loader validates membership, class mappings and cross-split image duplication. The test specimen is excluded from training and checkpoint selection.

Signal evaluation reports classwise precision, recall, F1, AP50 and AP50–95, alongside one-to-one centre matching at 1, 2, 3 and 5 pixels. Nucleus evaluation includes instance-mask AP and matched-instance Dice. The baseline uses class-aware NMS at IoU 0.70, a fixed confidence of 0.25 for precision/recall/F1, an AP confidence floor of 0.001 and a maximum of 300 detections per image. These NMS and evaluation matching thresholds serve different purposes.

Medical image data and trained checkpoints are not committed to Git.

## Training the current baseline

Experiment 16 reuses the joint P3-attention architecture and canonical forward cross-site partition, with seed 42, paired geometric augmentation, AdamW, cosine learning-rate decay and a maximum of 200 epochs. Best-checkpoint selection uses validation signal mAP50–95, with early stopping based on validation mAP (patience 30, minimum improvement 0.001).

First check the data, gradients and AP inference with a smoke test:

```bash
uv run --no-sync python -m experiments.experiment_16_p3_baseline.run --dataset-root data/full_patch_data --batch-size 8 --workers 2 --precision bf16 --smoke-only
```

Train and evaluate:

```bash
uv run --no-sync python -m experiments.experiment_16_p3_baseline.run --dataset-root data/full_patch_data --batch-size 8 --workers 2 --precision bf16 --fused-adamw --cudnn-benchmark --tf32 --channels-last
```

Choose `fp16` or `fp32` if BF16 is unsupported. Use the intended training options for the smoke test as well. Append `--resume` to the same training command to resume a compatible checkpoint, or choose a new `--run-root` for a separate run.

A completed baseline writes:

```text
runs/yolo11l_p3_attention_sng_to_hbch/
  best.pt
  last.pt
  history.csv
  metrics.json
  overlays/
    01.png ... 05.png
```

The consolidated metrics report covers all three partitions; five randomly selected test overlays accompany it. Dataset provenance and run configuration are stored in the checkpoints.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/model_variants/` | YOLO11 architectural variants |
| `src/dataset.py`, `src/augment.py`, `src/losses.py` | Data processing, augmentation and joint objectives |
| `src/train.py` | General training pipeline |
| `src/inference/`, `src/evaluation/` | Post-processing and evaluation |
| `experiments/` | Reproducible experiment-specific protocols |
| `scripts/` | Historical experiment runners and utilities |
| `tests/` | Automated tests |
| `docs/` | Architecture and experiment documentation |

## Experiment documentation

- [Experiment 09 — P3 attention](docs/experiment_09_p3_attention.md)
- [Experiment 11 — P2 attention](docs/experiment_11_p2_attention.md)
- [Experiment 12 — Combined P2/P3 attention](docs/experiment_12_p2_p3_attention.md)
- [Experiment 13 — P4 attention](docs/experiment_13_p4_attention.md)
- [Experiment 14 — Forward cross-site baseline](experiments/experiment_14_full_patches/README.md)
- [Experiment 15 — Reverse cross-site protocol](experiments/experiment_15_reverse_site/README.md)
- [Experiment 16 — Current P3-attention baseline](experiments/experiment_16_p3_baseline/README.md)

Historical runs retain their original protocols and should only be compared directly when dataset, evaluation and training settings are compatible.

## References

- Ultralytics. [YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/).
- Sun, Y., & Liang, Z. (2026). *Tiny fabric defect detection with a high resolution branch in YOLOv11n.* Discover Artificial Intelligence, 6, Article 1574. https://doi.org/10.1007/s44163-026-02553-w
