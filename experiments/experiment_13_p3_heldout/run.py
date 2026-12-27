"""Single held-out YOLO11l P3 run, aligned to ddish-detr Experiment 02."""

import argparse
import csv
import json
import math
import time
from itertools import islice
from pathlib import Path
from statistics import mean

import torch
from ultralytics.utils.loss import v8DetectionLoss

from experiments.experiment_13_p3_heldout.data import CLASS_NAMES, make_partition
from experiments.experiment_13_p3_heldout.model import build_model
from experiments.fivefold.model import signal_forward
from experiments.fivefold.run import atomic_checkpoint, loader, seed_all
from src.early_stopping import EarlyStopping
from src.evaluation.metrics import APAccumulator, normalized_boxes_to_xyxy, pairwise_box_iou
from src.inference.postprocess import non_max_suppression
from src.losses import HeadAdapter, prepare_targets


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--reference-manifest", type=Path)
    p.add_argument("--run-root", type=Path, default=Path("runs/experiment_13_p3_heldout"))
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--min-delta", type=float, default=.001)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp16")
    p.add_argument("--fused-adamw", action="store_true")
    p.add_argument("--cudnn-benchmark", action="store_true")
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--channels-last", action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only", action="store_true")
    modes.add_argument("--smoke-only", action="store_true")
    modes.add_argument("--benchmark-steps", type=int, default=0)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if (args.batch_size < 1 or args.workers < 0 or args.epochs < 1
            or args.patience < 1 or args.benchmark_steps < 0 or args.warmup_steps < 0
            or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.min_delta) or args.min_delta < 0):
        p.error("Invalid training or benchmark settings")
    if args.resume and (args.prepare_only or args.smoke_only or args.benchmark_steps):
        p.error("Resume requires full training mode")
    args.imgsz = 256
    args.eval_batch_size = args.batch_size
    return args


def protocol(args, manifest):
    return {
        "schema": "ddish_yolo11l_p3_fourclass_heldout_v1",
        "manifest": manifest,
        "model": "yolo11l_p3_attention",
        "init_source": "official_yolo11l_seg_and_detect_pretrained",
        "imgsz": args.imgsz,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "epochs": args.epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "lr": args.lr,
        "precision": args.precision,
        "fused_adamw": args.fused_adamw,
        "cudnn_benchmark": args.cudnn_benchmark,
        "tf32": args.tf32,
        "channels_last": args.channels_last,
        "minimum_ap_conf": .001,
        "fixed_prf1_conf": .25,
        "nms_iou": .7,
        "max_det": 300,
    }


def verify_protocol(old, current):
    if old != current:
        raise ValueError("Run protocol or dataset changed; use a fresh run root")


def epoch(model, criterion, batches, device, args, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    if not training:
        model.signal_head.training = True  # raw predictions for validation loss
    model.nucleus_head.eval()
    total, count = 0., 0
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    with torch.set_grad_enabled(training):
        for batch in batches:
            pixels = batch["images"].to(
                device, non_blocking=True,
                memory_format=torch.channels_last if args.channels_last else torch.preserve_format)
            target = prepare_targets(batch["targets"], "signals", device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype, enabled=args.precision != "fp32"):
                predictions = signal_forward(model, pixels)
                losses, _ = criterion(predictions, target)
                loss = losses.sum()
            value = float(loss.detach())
            if not math.isfinite(value):
                raise RuntimeError("Non-finite detection loss")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
                scaler.step(optimizer)
                scaler.update()
            total += value  # Ultralytics loss is already batch-scaled
            count += len(pixels)
    if not count:
        raise RuntimeError("Empty loader")
    return total / count


def content_bounds(record, size):
    """Same rounding/padding as NucleusCropDataset; evaluation clips to real image."""
    from PIL import Image
    with Image.open(record.image) as source:
        w, h = source.size
    scale = min(size / w, size / h)
    nw = max(1, min(size, round(w * scale)))
    nh = max(1, min(size, round(h * scale)))
    left, top = (size - nw) // 2, (size - nh) // 2
    return left, top, nw, nh, w, h


def restore_boxes(boxes, bounds):
    """Remove letterbox padding and map clipped xyxy to original image coordinates."""
    left, top, nw, nh, w, h = bounds
    boxes = boxes.clone().float()
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) * w / nw).clamp(0, w)
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) * h / nh).clamp(0, h)
    return boxes


@torch.inference_mode()
def evaluate(model, records, args, device):
    model.eval()
    accumulator = APAccumulator(CLASS_NAMES, fixed_conf=.25)
    # Match the established YOLO inference protocol, batch 1 and FP32.
    args.eval_batch_size = 1
    test_loader = loader(records, args, shuffle=False)
    by_path = {str(record.image): record for record in records}
    for i, batch in enumerate(test_loader, 1):
        pixels = batch["images"].to(device, non_blocking=True)
        predictions = signal_forward(model, pixels)
        if not isinstance(predictions, tuple):
            raise RuntimeError("Expected YOLO inference tuple")
        detections = non_max_suppression(
            predictions[0], conf_thres=.001, iou_thres=.7,
            nc=len(CLASS_NAMES), max_det=300, agnostic=False, max_time_img=20.)
        for rows, target in zip(detections, batch["targets"], strict=True):
            bounds = content_bounds(by_path[target["path"]], args.imgsz)
            boxes = restore_boxes(rows[:, :4], bounds)
            keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            truth = normalized_boxes_to_xyxy(target["signal_boxes"].to(device),
                                               (args.imgsz, args.imgsz))
            truth = restore_boxes(truth, bounds)
            accumulator.update(rows[keep, 4], rows[keep, 5].long(),
                               target["signal_classes"].to(device),
                               pairwise_box_iou(boxes[keep], truth))
        if i % 100 == 0 or i == len(test_loader):
            print(f"Test {i}/{len(test_loader)}", flush=True)
    result = accumulator.summarize()
    for row in result["classes"]:
        row["ap50_95"] = row["map50_95"]
    return result


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def main(argv=None):
    args = parse_args(argv)
    splits, manifest = make_partition(args.dataset_root, args.reference_manifest)
    for name in ("train", "valid", "test"):
        m = manifest[name]
        print(f"{name}: {len(m['images'])} images; objects={m['objects_per_class']}; "
              f"empty={m['empty_images']}; clipped={m['clipped_boxes']}", flush=True)
    if args.prepare_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing to train on CPU")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support BF16")
    device = torch.device("cuda")
    print(f"CUDA: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | "
          f"CUDA runtime {torch.version.cuda}", flush=True)
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    if args.tf32:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    seed_all(42)
    meta = protocol(args, manifest)
    folder = args.run_root / "50217_SK"
    last, best = folder / "last.pt", folder / "best.pt"
    metrics = folder / "metrics.json"
    info = folder / "manifest.json"
    transient = args.smoke_only or args.benchmark_steps
    if not transient:
        if args.resume:
            if not (info.is_file() and last.is_file() and best.is_file()):
                raise FileNotFoundError("Resume requires manifest and both checkpoints")
            verify_protocol(json.loads(info.read_text(encoding="utf-8")), meta)
            if metrics.is_file():
                print(f"Already evaluated: {metrics}")
                return
        elif folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"{folder} has outputs; use --resume or a fresh run root")
    model = build_model().to(device)
    if args.channels_last:
        model.to(memory_format=torch.channels_last)
    criterion = v8DetectionLoss(HeadAdapter(model.signal_head))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=1e-4,
                                  fused=True if args.fused_adamw else None)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16", init_scale=1024.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * .1)
    train_loader = loader(splits["train"], args, shuffle=True)
    val_loader = loader(splits["valid"], args, shuffle=False)
    if args.smoke_only:
        torch.cuda.reset_peak_memory_stats(device)
        loss = epoch(model, criterion, islice(train_loader, 1), device, args, optimizer, scaler)
        grads = [p.grad for p in model.p3_attention.parameters() if p.grad is not None]
        if (not grads or not all(torch.isfinite(g).all().item() for g in grads)
                or not any(torch.count_nonzero(g).item() for g in grads)):
            raise RuntimeError("P3 attention lacks finite gradients")
        if any(p.grad is not None for p in model.nucleus_head.parameters()):
            raise RuntimeError("Frozen nucleus head received gradients")
        val = epoch(model, criterion, islice(val_loader, 1), device, args)
        print(f"Smoke passed | batch={args.batch_size} | loss={loss:.4f} | val={val:.4f} | "
              f"peak allocated={torch.cuda.max_memory_allocated(device)/2**30:.2f} GiB | "
              f"reserved={torch.cuda.max_memory_reserved(device)/2**30:.2f} GiB")
        return
    if args.benchmark_steps:
        if args.warmup_steps + args.benchmark_steps > len(splits["train"]) // args.batch_size:
            raise ValueError("Not enough complete training batches for benchmark")
        iterator = iter(train_loader)
        if args.warmup_steps:
            epoch(model, criterion, islice(iterator, args.warmup_steps), device, args, optimizer, scaler)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        began = time.perf_counter()
        loss = epoch(model, criterion, islice(iterator, args.benchmark_steps),
                     device, args, optimizer, scaler)
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - began
        images = args.batch_size * args.benchmark_steps
        print(f"BENCHMARK | batch={args.batch_size} | steps={args.benchmark_steps} | "
              f"images={images} | time={seconds:.2f}s | {images/seconds:.2f} images/s | "
              f"{seconds/args.benchmark_steps*1000:.1f} ms/step | "
              f"peak allocated={torch.cuda.max_memory_allocated(device)/2**30:.2f} GiB | "
              f"reserved={torch.cuda.max_memory_reserved(device)/2**30:.2f} GiB | loss={loss:.4f}")
        return

    stopper = EarlyStopping(args.patience, args.min_delta)
    start = 1
    durations = []
    history = folder / "history.csv"
    columns = ["epoch", "lr", "train_det_loss", "val_det_loss", "seconds",
               "peak_allocated_gib", "peak_reserved_gib", "elapsed_seconds", "eta_seconds"]
    if args.resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        verify_protocol(checkpoint["protocol"], meta)
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start = checkpoint["epoch"] + 1
        stopper.best, stopper.bad_epochs = checkpoint["best_val"], checkpoint["bad_epochs"]
        # Checkpoint history is authoritative if interrupted during CSV publication.
        rows = checkpoint["history"]
        if [r[0] for r in rows] != list(range(1, start)):
            raise RuntimeError("Checkpoint history is inconsistent")
        durations = [r[4] for r in rows]
    else:
        folder.mkdir(parents=True, exist_ok=True)
        write_json(info, meta)
        rows = []
    def publish_history():
        tmp = history.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(rows)
        tmp.replace(history)
    publish_history()
    for number in range(start, args.epochs + 1):
        if stopper.bad_epochs >= stopper.patience:
            break
        torch.cuda.reset_peak_memory_stats(device)
        began = time.perf_counter()
        rate = optimizer.param_groups[0]["lr"]
        train_loss = epoch(model, criterion, train_loader, device, args, optimizer, scaler)
        val_loss = epoch(model, criterion, val_loader, device, args)
        scheduler.step()
        improved, stop = stopper.step(val_loss)
        elapsed = time.perf_counter() - began
        durations.append(elapsed)
        allocated = torch.cuda.max_memory_allocated(device)/2**30
        reserved = torch.cuda.max_memory_reserved(device)/2**30
        eta = 0 if stop else mean(durations[-5:]) * (args.epochs - number)
        rows.append([number, rate, train_loss, val_loss, elapsed, allocated,
                     reserved, sum(durations), eta])
        state = {"protocol": meta, "epoch": number, "best_val": stopper.best,
                 "bad_epochs": stopper.bad_epochs, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "history": rows}
        if improved:
            atomic_checkpoint(state, best)
        atomic_checkpoint(state, last)
        publish_history()
        print(f"Epoch {number:03d}/{args.epochs} | train={train_loss:.4f} | val={val_loss:.4f} | "
              f"best={stopper.best:.4f} | lr={rate:.2e} | GPU {allocated:.2f}/{reserved:.2f} GiB "
              f"(alloc/res) | train+val {elapsed:.1f}s | ETA(max) {eta/3600:.2f}h | "
              f"{'NEW BEST' if improved else f'stale {stopper.bad_epochs}/{stopper.patience}'}",
              flush=True)
        if stop:
            print("Validation-loss early stopping", flush=True)
            break
    checkpoint = torch.load(best, map_location="cpu", weights_only=True)
    verify_protocol(checkpoint["protocol"], meta)
    model.load_state_dict(checkpoint["model"], strict=True)
    result = evaluate(model, splits["test"], args, device)
    report = {"model": meta["model"], "split": "loso_grouped", "seed": 42,
              "eval_split": "test", "evaluation_images": len(splits["test"]),
              "dataset": manifest["dataset"], "held_out_subject": "50217_SK",
              "classes": list(CLASS_NAMES), "source_sha256_by_subject": manifest["source_sha256_by_subject"],
              "minimum_ap_conf": .001, "fixed_prf1_conf": .25, "match_iou": .50,
              "max_det": 300, "nms": "class-aware", "nms_iou": .7,
              "best_epoch": checkpoint["epoch"], "signal_detection": result}
    write_json(metrics, report)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved {metrics}", flush=True)


if __name__ == "__main__":
    main()
