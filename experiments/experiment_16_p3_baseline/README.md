# Fresh YOLO11l P3-attention baseline

Reuses Experiment 14's exact architecture, joint losses, canonical original SNG-to-HBCH partition and fresh official pretrained initialization. Historical runs remain unchanged. Train 900 SNG patches, validation 300 separate SNG patches, test 242 HBCH patches. Paired D4 only; no colour jitter. Native 256px, seed 42, AdamW, cosine schedule, 200 epochs, LR 1e-4. Class-aware NMS IoU .70, AP floor .001, fixed P/R/F1 confidence .25, max 300.

Best checkpoint is the exact highest validation **signal** mAP50-95 (first epoch wins ties); patience 30 and min_delta .001 apply to early stopping only. Joint validation loss remains in history. The test set does not select checkpoints or thresholds. Evaluation uses original annotations; HBCH annotation geometry can depress IoU AP, so centre AP is also reported.

Run from repo root:

```bash
uv run --no-sync python -m experiments.experiment_16_p3_baseline.run --dataset-root data/full_patch_data --batch-size 8 --workers 2 --precision bf16 --fused-adamw --cudnn-benchmark --tf32 --channels-last
```

Set the dataset path and batch size to suit the machine. Use --smoke-only to check gradients and AP inference, --resume for interruption. Default output folder: runs/yolo11l_p3_attention_sng_to_hbch. Normal completed run contains best.pt, last.pt, history.csv, metrics.json (train/valid/test signal and nucleus metrics; IoU and centre matching), and exactly five seed-42 random test overlays (original GT vs predictions). Protocol and source manifest are embedded in checkpoints. No prediction dumps, signal-counting metrics, or separate evaluation JSON files. No NMS or threshold ablations in this baseline.
