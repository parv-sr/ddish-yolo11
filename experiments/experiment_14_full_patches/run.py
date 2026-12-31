"""Joint P3 attention baseline on fixed native 256px subject splits."""

import argparse
import csv
import json
import math
import time
from itertools import islice
from pathlib import Path
from statistics import mean

import torch

from .data import CLASS_NAMES, load_partition, print_audit
from .dataset import loader
from .model import build_model
from experiments.fivefold.run import atomic_checkpoint, seed_all
from src.early_stopping import EarlyStopping
from src.evaluation.metrics import APAccumulator, normalized_boxes_to_xyxy, pairwise_box_iou, pairwise_mask_iou
from src.inference.postprocess import decode_batch
from src.losses import DDishLoss


def parse_args(argv=None, *, fresh_baseline=False, pathologist_only=False):
    if pathologist_only and not fresh_baseline:
        raise ValueError("Pathologist-only protocol requires fresh mAP baseline")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--reference-manifest", type=Path)
    default_root = ("runs/experiment_18_pathologist_ap3" if pathologist_only
                    else "runs/yolo11l_p3_attention_sng_to_hbch" if fresh_baseline
                    else "runs/experiment_14_full_patches")
    p.add_argument("--run-root", type=Path, default=Path(default_root))
    p.add_argument("--batch-size", type=int, default=8 if fresh_baseline else 2)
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
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args(argv)
    if (args.batch_size < 1 or args.workers < 0 or args.epochs < 1
            or args.patience < 1 or args.benchmark_steps < 0 or args.warmup_steps < 0
            or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.min_delta) or args.min_delta < 0):
        p.error("Invalid training or benchmark settings")
    if args.resume and (args.prepare_only or args.smoke_only or args.benchmark_steps):
        p.error("Resume requires full training mode")
    args.fresh_baseline = fresh_baseline
    args.pathologist_only = pathologist_only
    args.imgsz = 256
    args.eval_batch_size = args.batch_size
    return args


def protocol(args, manifest):
    result = {
        "schema": "ddish_yolo11l_p3_joint_full_patches_v1",
        "manifest": manifest,
        "model": "yolo11l_p3_attention",
        "init_source": "official_yolo11l_seg_and_detect_pretrained",
        "imgsz": args.imgsz,
        "joint_loss_weights": {"segmentation": 1.0, "detection": 1.0},
        "augmentation": "paired_d4",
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
    if getattr(args, "fresh_baseline", False):
        result.update(schema="ddish_yolo11l_p3_signal_map_baseline_v1",
                      checkpoint_selection="max_validation_signal_map50_95",
                      early_stopping="validation_signal_map50_95_min_delta")
    if getattr(args, "pathologist_only", False):
        result.update(schema="ddish_yolo11l_p3_pathologist_ap3_baseline_v2",
                      checkpoint_selection="max_validation_signal_ap3",
                      early_stopping="validation_signal_ap3_min_delta")
    return result


def verify_protocol(old, current):
    if old != current:
        raise ValueError("Run protocol or dataset changed; use a fresh run root")


def epoch(model, criterion, batches, device, args, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    if not training:
        model.signal_head.training = True
        model.nucleus_head.training = True
    total, seg_total, det_total, count = 0., 0., 0., 0
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    with torch.set_grad_enabled(training):
        for batch in batches:
            pixels = batch["images"].to(
                device, non_blocking=True,
                memory_format=torch.channels_last if args.channels_last else torch.preserve_format)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype, enabled=args.precision != "fp32"):
                predictions = model(pixels)
                loss, parts = criterion(predictions, batch["targets"])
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
            seg_total += float(parts["segmentation"])
            det_total += float(parts["detection"])
            count += len(pixels)
    if not count:
        raise RuntimeError("Empty loader")
    return total / count, seg_total / count, det_total / count


@torch.inference_mode()
def evaluate(model, records, args, device):
    model.eval()
    signal = APAccumulator(CLASS_NAMES, fixed_conf=.25)
    nucleus = APAccumulator(("Nucleus",), fixed_conf=.25)
    args.eval_batch_size = 1
    batches = loader(records, args, shuffle=False)
    for i, batch in enumerate(batches, 1):
        pixels = batch["images"].to(device, non_blocking=True)
        predictions = decode_batch(model(pixels), (256, 256), conf=.001,
                                   nms_iou=.7, max_det=300, signal_nc=len(CLASS_NAMES))
        for pred, target in zip(predictions, batch["targets"], strict=True):
            boxes = pred.signals.boxes.float().clamp(0, 256)
            keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            truth = normalized_boxes_to_xyxy(target["signal_boxes"].to(device), (256, 256))
            signal.update(pred.signals.scores[keep], pred.signals.classes[keep],
                          target["signal_classes"].to(device), pairwise_box_iou(boxes[keep], truth))
            masks = target["nucleus_masks"].to(device)
            nucleus.update(pred.nuclei.scores, pred.nuclei.classes,
                           torch.zeros(len(masks), dtype=torch.long, device=device),
                           pairwise_mask_iou(pred.nuclei.masks, masks), track_dice=True)
        if i % 30 == 0 or i == len(batches):
            print(f"Test {i}/{len(batches)}", flush=True)
    results = signal.summarize(), nucleus.summarize()
    for result in results:
        for row in result["classes"]:
            row["ap50_95"] = row["map50_95"]
    return results


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def main(argv=None, *, fresh_baseline=False, pathologist_only=False):
    args = parse_args(argv, fresh_baseline=fresh_baseline, pathologist_only=pathologist_only)
    if fresh_baseline:
        from experiments.experiment_16_p3_baseline.report import validation_map, validation_signal_metrics, evaluate_splits
    splits, manifest = load_partition(args.dataset_root, args.reference_manifest,
                                      pathologist_only=pathologist_only)
    print_audit(manifest)
    for name in ("train", "valid", "test"):
        m = manifest[name]
        print(f"{name}: {len(m['images'])} images; objects={m['objects_per_class']}; "
              f"empty={m['empty_images']}; clipped={m['clipped_boxes']}", flush=True)
    if args.prepare_only:
        args.run_root.mkdir(parents=True, exist_ok=True)
        path = args.run_root / "dataset_manifest.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Existing prepared manifest differs")
        write_json(path, manifest)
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
    folder = args.run_root if fresh_baseline else args.run_root / "6888_HBCH"
    last, best = folder / "last.pt", folder / "best.pt"
    metrics = folder / "metrics.json"
    info = folder / "manifest.json"
    transient = args.smoke_only or args.benchmark_steps
    if not transient:
        if args.resume:
            if not (last.is_file() and best.is_file()):
                raise FileNotFoundError("Resume requires both checkpoints")
            if fresh_baseline:
                for path in (last, best):
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    verify_protocol(saved["protocol"], meta)
                    del saved
            else:
                if not info.is_file():
                    raise FileNotFoundError("Resume requires manifest")
                verify_protocol(json.loads(info.read_text(encoding="utf-8")), meta)
            if metrics.is_file():
                print(f"Already evaluated: {metrics}")
                return
        elif folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"{folder} has outputs; use --resume or a fresh run root")
    model = build_model().to(device)
    if args.channels_last:
        model.to(memory_format=torch.channels_last)
    criterion = DDishLoss(model)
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
        for head in (model.nucleus_head, model.signal_head):
            grads = [p.grad for p in head.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all().item() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads):
                raise RuntimeError("Joint head lacks finite nonzero gradients")
        val = epoch(model, criterion, islice(val_loader, 1), device, args)
        if fresh_baseline:
            smoke_record = next(r for r in splits["valid"] if r["annotations"])
            if pathologist_only:
                smoke_map, smoke_ap3 = validation_signal_metrics(model, [smoke_record], device)
                print(f"Signal AP evaluation smoke passed: mAP={smoke_map:.4f} AP@3px={smoke_ap3:.4f}", flush=True)
            else:
                smoke_map = validation_map(model, [smoke_record], device)
                print(f"Signal mAP evaluation smoke passed: {smoke_map:.4f}", flush=True)
        print(f"Smoke passed | batch={args.batch_size} | loss={loss[0]:.4f} | val={val[0]:.4f} | "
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
              f"reserved={torch.cuda.max_memory_reserved(device)/2**30:.2f} GiB | loss={loss[0]:.4f}")
        return

    stopper = EarlyStopping(args.patience, args.min_delta)
    start = 1
    durations = []
    best_map = -math.inf
    best_ap3 = -math.inf
    history = folder / "history.csv"
    columns = ["epoch", "lr", "train_joint_loss", "val_joint_loss", "seconds",
               "peak_allocated_gib", "peak_reserved_gib", "elapsed_seconds", "eta_seconds",
               "train_seg_loss", "train_det_loss", "val_seg_loss", "val_det_loss"]
    if fresh_baseline:
        columns.append("val_signal_map50_95")
    if pathologist_only:
        columns.append("val_signal_ap3")
    if args.resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        verify_protocol(checkpoint["protocol"], meta)
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start = checkpoint["epoch"] + 1
        stopper.best, stopper.bad_epochs = checkpoint["best_val"], checkpoint["bad_epochs"]
        if fresh_baseline:
            best_map = checkpoint["best_map"]
        if pathologist_only:
            best_ap3 = checkpoint["best_ap3"]
        # Checkpoint history is authoritative if interrupted during CSV publication.
        rows = checkpoint["history"]
        if [r[0] for r in rows] != list(range(1, start)):
            raise RuntimeError("Checkpoint history is inconsistent")
        durations = [r[4] for r in rows]
    else:
        folder.mkdir(parents=True, exist_ok=True)
        if not fresh_baseline:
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
        train_loss, train_seg, train_det = epoch(model, criterion, train_loader, device, args, optimizer, scaler)
        val_loss, val_seg, val_det = epoch(model, criterion, val_loader, device, args)
        scheduler.step()
        if pathologist_only:
            val_map, val_ap3 = validation_signal_metrics(model, splits["valid"], device)
            _, stop = stopper.step(-val_ap3)
            improved = val_ap3 > best_ap3
            if improved:
                best_ap3 = val_ap3
                best_map = val_map  # mAP at the AP@3px-selected epoch, not maximum mAP
        elif fresh_baseline:
            val_map = validation_map(model, splits["valid"], device)
            # Save the exact highest AP checkpoint; min_delta governs patience only.
            _, stop = stopper.step(-val_map)
            improved = val_map > best_map
            if improved:
                best_map = val_map
        else:
            improved, stop = stopper.step(val_loss)
        elapsed = time.perf_counter() - began
        durations.append(elapsed)
        allocated = torch.cuda.max_memory_allocated(device)/2**30
        reserved = torch.cuda.max_memory_reserved(device)/2**30
        eta = 0 if stop else mean(durations[-5:]) * (args.epochs - number)
        rows.append([number, rate, train_loss, val_loss, elapsed, allocated,
                     reserved, sum(durations), eta, train_seg, train_det, val_seg, val_det])
        if fresh_baseline:
            rows[-1].append(val_map)
        if pathologist_only:
            rows[-1].append(val_ap3)
        state = {"protocol": meta, "epoch": number, "best_val": stopper.best,
                 "bad_epochs": stopper.bad_epochs, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "history": rows}
        if fresh_baseline:
            state["best_map"] = best_map
        if pathologist_only:
            state["best_ap3"] = best_ap3
        if improved:
            atomic_checkpoint(state, best)
        atomic_checkpoint(state, last)
        publish_history()
        if pathologist_only:
            selection = f"val AP@3px={val_ap3:.4f} | best AP@3px={best_ap3:.4f} | val mAP50-95={val_map:.4f}"
        else:
            selection = (f"val mAP50-95={val_map:.4f} | best mAP={best_map:.4f}"
                         if fresh_baseline else f"best={stopper.best:.4f}")
        print(f"Epoch {number:03d}/{args.epochs} | train={train_loss:.4f} | val={val_loss:.4f} | "
              f"seg={train_seg:.3f}/{val_seg:.3f} det={train_det:.3f}/{val_det:.3f} | {selection} | lr={rate:.2e} | GPU {allocated:.2f}/{reserved:.2f} GiB "
              f"(alloc/res) | train+val {elapsed:.1f}s | ETA(max) {eta/3600:.2f}h | "
              f"{'NEW BEST' if improved else f'stale {stopper.bad_epochs}/{stopper.patience}'}",
              flush=True)
        if stop:
            print("Validation signal AP@3px early stopping" if pathologist_only
                  else "Validation signal mAP early stopping" if fresh_baseline
                  else "Validation-loss early stopping", flush=True)
            break
    if args.skip_eval:
        print(f"Training complete: {best}", flush=True)
        return
    checkpoint = torch.load(best, map_location="cpu", weights_only=True)
    verify_protocol(checkpoint["protocol"], meta)
    model.load_state_dict(checkpoint["model"], strict=True)
    if fresh_baseline:
        report = evaluate_splits(model, splits, meta, checkpoint, args, device, folder)
        write_json(metrics, report)
        print(f"Saved {metrics}", flush=True)
        return
    result, nucleus_result = evaluate(model, splits["test"], args, device)
    report = {"model": meta["model"], "split": manifest["split"], "seed": 42,
              "eval_split": "test", "evaluation_images": len(splits["test"]),
              "dataset": manifest["dataset"], "held_out_subject": "6888_HBCH",
              "classes": list(CLASS_NAMES), "source_sha256_by_subject": manifest["source_sha256_by_subject"],
              "minimum_ap_conf": .001, "fixed_prf1_conf": .25, "match_iou": .50,
              "max_det": 300, "nms": "class-aware", "nms_iou": .7,
              "best_epoch": checkpoint["epoch"], "signal_detection": result, "nucleus_segmentation": nucleus_result,
              "subjects": {k: manifest[k]["subjects"] for k in ("train", "valid", "test")}}
    write_json(metrics, report)
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved {metrics}", flush=True)


if __name__ == "__main__":
    main()
