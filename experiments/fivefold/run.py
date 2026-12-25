"""Experiment 10: five *predefined* subject-held-out YOLO11l signal detection folds.

Each fold initializes the unified model from official YOLO11 pretrained weights;
only its own last.pt may be used with --resume. A grouped validation subset is
drawn from the *other four* folders for best.pt selection. The designated test
folder is evaluated only after training. Existing src.train is unchanged.

Run: uv run --no-sync python -m experiments.fivefold.run --prepare-only
     uv run --no-sync python -m experiments.fivefold.run --smoke-only
     uv run --no-sync python -m experiments.fivefold.run
"""
from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

# Ensure the compiled torchvision NMS kernels are registered before NMS loads.
import torchvision  # noqa: F401
from ultralytics.utils.loss import v8DetectionLoss

from experiments.fivefold.data import (
    CLASS_NAMES, FOLD_NAMES, NucleusCropDataset, collate_crops,
    read_folds, select_partition,
)
from experiments.fivefold.model import (
    MODEL_SCHEMA, build_sixclass_unified_model, signal_forward,
)
from src.evaluation.metrics import (
    APAccumulator, normalized_boxes_to_xyxy, pairwise_box_iou,
)
from src.inference.postprocess import non_max_suppression
from src.losses import HeadAdapter, prepare_targets


def loader(records: list, args: argparse.Namespace, shuffle: bool) -> DataLoader:
    return DataLoader(
        NucleusCropDataset(records, image_size=args.imgsz, augment=shuffle),
        batch_size=args.batch_size if shuffle else args.eval_batch_size,
        shuffle=shuffle, num_workers=args.workers,
        collate_fn=collate_crops, pin_memory=torch.cuda.is_available(),
        persistent_workers=args.workers > 0,
    )


def detection_epoch(model, criterion, data_loader, device, optimizer=None, *, amp_bf16: bool = False) -> float:
    training = optimizer is not None
    model.train(training)
    if not training:
        # Ultralytics heads must return raw loss tensors even with BN in eval.
        model.signal_head.training = True
    total_loss, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for batch in data_loader:
            images = batch["images"].to(device, non_blocking=True)
            target = prepare_targets(batch["targets"], "signals", device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            # BF16 autocast is opt-in: never change the precision of an
            # already-running fold without explicitly starting a new protocol.
            context = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if amp_bf16 else nullcontext()
            )
            with context:
                predictions = signal_forward(model, images)
                losses, _ = criterion(predictions, target)
                loss = losses.sum()
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite detection loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
            # Ultralytics loss is batch-scaled, as in original src.train.
            total_loss += float(loss.detach())
            count += images.shape[0]
    if count == 0:
        raise RuntimeError("Empty data loader")
    return total_loss / count


def test_evaluate(model, records: list, args: argparse.Namespace, device) -> dict:
    model.eval()
    metric = APAccumulator(CLASS_NAMES, fixed_conf=args.fixed_conf)
    image_count = Counter()
    test_loader = loader(records, args, shuffle=False)
    with torch.inference_mode():
        for batch_idx, batch in enumerate(test_loader, 1):
            images = batch["images"].to(device, non_blocking=True)
            predictions = signal_forward(model, images)
            if not isinstance(predictions, tuple):
                raise RuntimeError("Expected YOLO Detect evaluation tuple")
            decoded = predictions[0]
            # Six output classes, including rare cluster labels. Never merge
            # clusters into HER2 or change the original label IDs.
            detections = non_max_suppression(
                decoded, conf_thres=args.conf, iou_thres=args.nms_iou,
                nc=len(CLASS_NAMES), max_det=args.max_det,
                agnostic=False, max_time_img=20.0,
            )
            for rows, target in zip(detections, batch["targets"], strict=True):
                classes = target["signal_classes"].to(device)
                for cls in classes.unique().tolist():
                    image_count[int(cls)] += 1
                gt = normalized_boxes_to_xyxy(
                    target["signal_boxes"].to(device),
                    (args.imgsz, args.imgsz),
                )
                overlaps = pairwise_box_iou(rows[:, :4], gt)
                metric.update(
                    rows[:, 4], rows[:, 5].long(), classes, overlaps,
                )
            if batch_idx % 50 == 0 or batch_idx == len(test_loader):
                print(f"  Test evaluation: {batch_idx}/{len(test_loader)} batches", flush=True)

    result = metric.summarize()
    classes = []
    for cls, row in enumerate(result["classes"]):
        out = dict(row)
        out["class_id"] = cls
        out["images"] = int(image_count[cls])
        # A class absent from this test subject has undefined AP and
        # class-specific recall; do not report a false zero score.
        if out["gt"] == 0:
            for name in ("precision", "recall", "f1", "ap50", "map50_95"):
                out[name] = None
        classes.append(out)

    aggregate = result["macro"]
    return {
        "images": len(records),
        "instances": sum(int(row["gt"]) for row in classes),
        "all": aggregate,
        "classes": classes,
        "conf_for_ap": args.conf,
        "fixed_prf1_conf": args.fixed_conf,
        "match_iou": 0.50,
        "nms_iou": args.nms_iou,
        "max_det": args.max_det,
    }


def save_results(folder: Path, fold: str, report: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2))
    columns = (
        "VAL Batch", "Class", "Images", "Instances",
        "P", "R", "F1", "AP50", "mAP50-95",
    )
    with (folder / "metrics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        def row_values(name: str, images: int, instances: int, values: dict):
            writer.writerow([
                fold, name, images, instances,
                values.get("precision"), values.get("recall"), values.get("f1"),
                values.get("ap50"), values.get("map50_95"),
            ])
        row_values("all", report["images"], report["instances"], report["all"])
        for row in report["classes"]:
            if row["gt"] > 0:
                row_values(row["class"], row["images"], row["gt"], row)
    print(f"Saved {folder / 'metrics.json'} and {folder / 'metrics.csv'}", flush=True)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def partition_hash(train, validation, test) -> str:
    """Detect accidental reshuffling or edits when resuming a fold."""
    encoded = "\n".join(
        f"{split}:{record.image}:{record.label.stat().st_size}:{record.label.stat().st_mtime_ns}"
        for split, items in (("train", train), ("validation", validation), ("test", test))
        for record in sorted(items, key=lambda r: str(r.image))
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def atomic_checkpoint(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def performance_options(args) -> dict[str, bool]:
    return {
        "amp_bf16": bool(getattr(args, "amp_bf16", False)),
        "fused_adamw": bool(getattr(args, "fused_adamw", False)),
        "cudnn_benchmark": bool(getattr(args, "cudnn_benchmark", False)),
        "tf32": bool(getattr(args, "tf32", False)),
    }


def checkpoint_meta(args, fold: str, fingerprint: str) -> dict:
    result = {
        "schema": MODEL_SCHEMA,
        "fold": fold,
        "dataset_root": str(args.dataset_root.resolve()),
        "partition_sha256": fingerprint,
        "classes": list(CLASS_NAMES),
        "size": "l",
        "image_size": args.imgsz,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "init_source": "official_yolo11l_seg_and_detect_pretrained",
    }
    # Backward compatible with existing Experiment 10 checkpoints, which
    # predate these opt-in options. Absent means all options are disabled.
    opts = performance_options(args)
    if any(opts.values()):
        result["performance_options"] = opts
    return result


def verify_resume(checkpoint: dict, meta: dict) -> None:
    for key, expected in meta.items():
        if checkpoint.get(key) != expected:
            raise RuntimeError(
                f"Checkpoint protocol mismatch in {key}: "
                f"{checkpoint.get(key)!r} != {expected!r}"
            )
    defaults = dict.fromkeys(
        ("amp_bf16", "fused_adamw", "cudnn_benchmark", "tf32"), False
    )
    if checkpoint.get("performance_options", defaults) != meta.get("performance_options", defaults):
        raise RuntimeError("Cannot change mixed precision, fused optimizer or CUDA settings when resuming")


def current_rss_mib() -> float | None:
    """Physical RAM used by this process (not the entire DataLoader family)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        return None
    return None


def process_fold(fold: str, folds: dict, args, device) -> None:
    train, validation, test = select_partition(
        folds, fold, seed=args.seed, val_fraction=args.val_fraction,
    )
    folder = args.run_root / fold
    last_path, best_path = folder / "last.pt", folder / "best.pt"
    result_path = folder / "evaluation" / "metrics.json"
    print(
        f"\n{'=' * 70}\nHELD-OUT FOLD: {fold}\n"
        f"Train {len(train)}, internal validation {len(validation)}, "
        f"test {len(test)}\n{'=' * 70}",
        flush=True,
    )
    if args.prepare_only:
        return

    fingerprint = partition_hash(train, validation, test)
    meta = checkpoint_meta(args, fold, fingerprint)

    if result_path.is_file() and args.resume:
        print(f"Already evaluated: {result_path}", flush=True)
        return

    if folder.exists() and not args.resume and any(folder.iterdir()) and not args.smoke_only:
        raise RuntimeError(f"{folder} already has output; use --resume to continue safely")
    if args.resume and folder.exists() and not last_path.is_file() and not best_path.is_file() and any(folder.iterdir()):
        raise RuntimeError(f"{folder} has outputs without any checkpoint; inspect it manually")

    seed_all(args.seed)
    model = build_sixclass_unified_model("l").to(device)
    criterion = v8DetectionLoss(HeadAdapter(model.signal_head))
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr, weight_decay=1e-4,
        fused=True if args.fused_adamw else None,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.1,
    )
    if args.smoke_only:
        from torch.utils.data import Subset
        sample = Subset(NucleusCropDataset(train, image_size=args.imgsz, augment=True), range(min(2, len(train))))
        batches = DataLoader(sample, batch_size=min(2, len(train)), collate_fn=collate_crops)
        train_loss = detection_epoch(model, criterion, batches, device, optimizer, amp_bf16=args.amp_bf16)
        print(f"Smoke optimizer step OK: detection loss {train_loss:.4f}", flush=True)
        return

    start, best_val = 1, float("inf")
    if args.resume and last_path.is_file():
        ckpt = torch.load(last_path, map_location="cpu", weights_only=True)
        verify_resume(ckpt, meta)
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start = int(ckpt["epoch"]) + 1
        best_val = float(ckpt["best_val"])
        print(f"Resuming {fold} from epoch {start}", flush=True)

    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps({
            **meta,
            "train_images": len(train),
            "validation_images": len(validation),
            "test_images": len(test),
            "training_folders": [name for name in FOLD_NAMES if name != fold],
        }, indent=2))
    history_path = folder / "history.csv"
    if start == 1:
        with history_path.open("w", newline="") as f:
            csv.writer(f).writerow(["epoch", "lr", "train_det_loss", "val_det_loss", "seconds"])

    train_loader = loader(train, args, shuffle=True)
    val_loader = loader(validation, args, shuffle=False)
    profile_path = folder / "performance.csv"
    if args.profile and (start == 1 or not profile_path.is_file()):
        with profile_path.open("w", newline="") as f:
            csv.writer(f).writerow([
                "epoch", "train_seconds", "val_seconds", "checkpoint_seconds",
                "rss_mib", "cuda_peak_allocated_mib", "cuda_peak_reserved_mib",
            ])
    for epoch in range(start, args.epochs + 1):
        if args.profile and device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        began = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss = detection_epoch(
            model, criterion, train_loader, device, optimizer,
            amp_bf16=args.amp_bf16,
        )
        if args.profile and device.type == "cuda":
            torch.cuda.synchronize(device)
        train_end = time.perf_counter()
        val_loss = detection_epoch(
            model, criterion, val_loader, device,
            amp_bf16=args.amp_bf16,
        )
        if args.profile and device.type == "cuda":
            torch.cuda.synchronize(device)
        val_end = time.perf_counter()
        scheduler.step()
        elapsed = val_end - began
        print(
            f"{fold} epoch {epoch:03d}/{args.epochs} "
            f"train_det={train_loss:.4f} val_det={val_loss:.4f} "
            f"{elapsed:.1f}s", flush=True,
        )
        with history_path.open("a", newline="") as f:
            csv.writer(f).writerow([epoch, lr, train_loss, val_loss, elapsed])
        improved = val_loss < best_val
        if improved:
            best_val = val_loss
        state = {
            **meta, "epoch": epoch, "best_val": best_val,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }
        atomic_checkpoint(state, last_path)
        if improved:
            atomic_checkpoint(state, best_path)
        if args.profile:
            checkpoint_end = time.perf_counter()
            if device.type == "cuda":
                gpu_alloc = round(torch.cuda.max_memory_allocated(device) / 1048576, 1)
                gpu_reserved = round(torch.cuda.max_memory_reserved(device) / 1048576, 1)
            else:
                gpu_alloc = gpu_reserved = None
            profile_data = (
                epoch, round(train_end - began, 2),
                round(val_end - train_end, 2), round(checkpoint_end - val_end, 2),
                current_rss_mib(), gpu_alloc, gpu_reserved,
            )
            with profile_path.open("a", newline="") as f:
                csv.writer(f).writerow(profile_data)
            print(
                f"  PROFILE: train={profile_data[1]}s val={profile_data[2]}s "
                f"save={profile_data[3]}s RSS={profile_data[4]}MiB "
                f"CUDA peak={profile_data[5]}MiB reserved={profile_data[6]}MiB",
                flush=True,
            )

    if not best_path.is_file():
        raise RuntimeError(f"Missing best checkpoint for fold {fold}")
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    verify_resume(best, meta)
    model.load_state_dict(best["model"], strict=True)
    print(f"Evaluating held-out test fold {fold} from epoch {best['epoch']}", flush=True)
    result = test_evaluate(model, test, args, device)
    report = {**meta, "best_epoch": int(best["epoch"]), **result}
    save_results(folder / "evaluation", fold, report)


def write_summary(root: Path, selected: tuple[str, ...]) -> None:
    if set(selected) != set(FOLD_NAMES):
        return
    reports = []
    for fold in FOLD_NAMES:
        path = root / fold / "evaluation" / "metrics.json"
        if not path.is_file():
            print("Summary unavailable: some folds not yet evaluated", flush=True)
            return
        reports.append(json.loads(path.read_text()))
    keys = ("precision", "recall", "f1", "ap50", "map50_95")
    summary = {
        "folds": list(FOLD_NAMES),
        "macro_over_evaluable_classes": {
            key: {
                "mean": float(np.mean([report["all"][key] for report in reports])),
                "std": float(np.std([report["all"][key] for report in reports], ddof=1)),
            }
            for key in keys
        },
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Five-fold aggregate: {root / 'summary.json'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, default=Path("/data1/2025aiz0003/YOLO_TRAIN_DATA"))
    p.add_argument("--run-root", type=Path, default=Path("runs/experiment_10_fivefold_yolo11l"))
    p.add_argument("--folds", nargs="+", choices=FOLD_NAMES, default=list(FOLD_NAMES))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=1)
    p.add_argument("--imgsz", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--fixed-conf", type=float, default=0.25)
    p.add_argument("--nms-iou", type=float, default=0.7)
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fused-adamw", action="store_true", help="Opt-in CUDA fused AdamW (new runs only)")
    p.add_argument("--amp-bf16", action="store_true", help="Opt-in CUDA BF16 autocast (new runs only)")
    p.add_argument("--cudnn-benchmark", action="store_true", help="Opt-in cuDNN algorithm tuning for fixed 256px images")
    p.add_argument("--tf32", action="store_true", help="Opt-in TensorFloat-32 matmul kernels")
    p.add_argument("--profile", action="store_true", help="Log per-epoch train/val/save times and memory")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--smoke-only", action="store_true")
    args = p.parse_args()
    if len(set(args.folds)) != len(args.folds):
        p.error("Duplicate folds")
    if args.epochs < 1 or args.batch_size < 1 or args.eval_batch_size < 1 or args.workers < 0:
        p.error("Invalid epochs/batch sizes/workers")
    if args.lr <= 0 or not (0 < args.conf <= args.fixed_conf <= 1):
        p.error("Invalid learning rate or confidence thresholds")
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.run_root = args.run_root.expanduser().resolve()
    folds = read_folds(args.dataset_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (args.fused_adamw or args.amp_bf16 or args.tf32) and device.type != "cuda":
        p.error("--fused-adamw, --amp-bf16 and --tf32 require CUDA")
    if args.amp_bf16 and not torch.cuda.is_bf16_supported():
        p.error("--amp-bf16 requires a BF16-capable NVIDIA GPU")
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(
        f"Model unified YOLO11l, six-class detection-only; device={device}; "
        f"performance_options={performance_options(args)}; profile={args.profile}",
        flush=True,
    )
    for fold in args.folds:
        process_fold(fold, folds, args, device)
    if not (args.prepare_only or args.smoke_only):
        write_summary(args.run_root, tuple(args.folds))


if __name__ == "__main__":
    main()
