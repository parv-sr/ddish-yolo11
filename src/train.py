import argparse
import csv
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import (
    DDishDataset,
    collate_ddish,
    load_records,
    split_by_source,
    split_random,
)
from src.losses import DDishLoss
from src.model_variants import MODEL_NAMES, MODEL_SIZES, ModelConfig, build_model
from src.augment import GeometricAugment
from src.early_stopping import EarlyStopping


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", choices=MODEL_NAMES, default="baseline")
    parser.add_argument("--size", choices=MODEL_SIZES, default="n")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument(
        "--early-stop-patience", type=int, default=0,
        help="Stop after N consecutive epochs without sufficient validation-loss improvement; 0 disables.",
    )
    parser.add_argument(
        "--early-stop-min-delta", type=float, default=0.0,
        help="Minimum absolute improvement in validation loss required to reset patience.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--log-every-batches", type=int, default=0,
        help="Print elapsed time and CUDA memory every N batches; 0 disables.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/ddish11n"),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init-weights", type=Path, default=None,
        help="Warm-start model tensors from an existing best.pt; reset optimizer and schedule.",
    )
    parser.add_argument(
        "--split",
        choices=["source", "random"],
        default="source",
        help="Training/validation splitting strategy",
    )
    parser.add_argument(
        "--p2-detection",
        action="store_true",
        help="Enable the high-res P2 signal detection branch."
    )
    parser.add_argument(
        "--geom-augment",
        action="store_true",
        help="Enable synchronised geometric augmentation"
    )

    return parser.parse_args()


def make_loader(
    records: list[dict[str, Any]],
    batch_size: int,
    shuffle: bool,
    workers: int,
    pin_memory: bool,
    augment: bool = False,
) -> DataLoader:
    dataset = DDishDataset(
        records,
        transform=(
            GeometricAugment()
            if augment
            else None
        ),
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_ddish,
        pin_memory=pin_memory,
        persistent_workers=workers > 0,
    )

def run_epoch(
    model: torch.nn.Module,
    criterion: DDishLoss,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    log_every_batches: int = 0,
) -> np.ndarray:
    training = optimizer is not None
    epoch_started = time.perf_counter()

    if training:
        model.train()
    else:
        model.eval()

        # Request raw predictions from the YOLO heads for loss
        # calculation, while keeping BatchNorm in evaluation mode.
        model.nucleus_head.training = True
        model.signal_head.training = True

    totals = np.zeros(3, dtype=np.float64)
    n_images = 0

    with torch.set_grad_enabled(training):
        for batch_number, batch in enumerate(loader, start=1):
            images = batch["images"].to(
                device, non_blocking=True
            )
            targets = batch["targets"]

            if training:
                optimizer.zero_grad(set_to_none=True)

            predictions = model(images)
            loss, parts = criterion(predictions, targets)

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss encountered")

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 10.0
                )

                optimizer.step()

            # Ultralytics returns batch-scaled losses.
            totals += [
                loss.detach().item(),
                parts["segmentation"].item(),
                parts["detection"].item(),
            ]

            n_images += images.shape[0]

            if log_every_batches and (
                batch_number == 1 or batch_number % log_every_batches == 0 or batch_number == len(loader)
            ):
                elapsed = time.perf_counter() - epoch_started
                cuda_usage = ""
                if device.type == "cuda":
                    allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
                    reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
                    cuda_usage = f" | CUDA allocated {allocated:.2f} GiB, reserved {reserved:.2f} GiB"
                stage = "train" if training else "val"
                print(
                    f"  {stage} batch {batch_number}/{len(loader)} | "
                    f"{elapsed:.1f}s elapsed ({elapsed / batch_number:.2f}s/batch avg)"
                    f"{cuda_usage}",
                    flush=True,
                )

    return totals / n_images


def main() -> None:
    args = parse_args()

    if args.resume and args.init_weights is not None:
        raise ValueError("--resume and --init-weights are mutually exclusive")

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    if args.log_every_batches < 0:
        raise ValueError("--log-every-batches must be nonnegative")
    if args.early_stop_patience == 0 and args.early_stop_min_delta != 0:
        raise ValueError("--early-stop-min-delta requires --early-stop-patience > 0")
    stopper = EarlyStopping(
        patience=args.early_stop_patience,
        min_delta=args.early_stop_min_delta,
    )

    args.run_dir.mkdir(parents=True, exist_ok=True)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    records = load_records("data/raw")

    if args.split == "random":
        train_records, val_records, split_ids = split_random(
            records,
            seed=42,
            val_fraction=0.2,
        )
    else:
        train_records, val_records, split_ids = split_by_source(
            records,
            seed=42,
        )

    print("Split strategy:", args.split)
    print("Training images:", len(train_records))
    print("Validation images:", len(val_records))

    if args.split == "source":
        print("Validation source groups:", split_ids)
    else:
        print("Random validation image IDs:", len(split_ids))

    print("Device:", device)
    print(
        f"Train: {len(train_records)} / "
        f"Val: {len(val_records)}"
    )

    train_loader = make_loader(
        train_records,
        args.batch_size,
        True,
        args.workers,
        device.type == "cuda",
        augment=args.geom_augment
    )

    val_loader = make_loader(
        val_records,
        args.batch_size,
        False,
        args.workers,
        device.type == "cuda",
        augment=False
    )

    config: ModelConfig = ModelConfig(name=args.model, size=args.size, p2_detection=args.p2_detection)
    model = build_model(config).to(device)
    print(f"Model: {config.name} | size: {config.size} | parameters: {sum(p.numel() for p in model.parameters()):,}")
    criterion = DDishLoss(model)

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.1,
    )

    last_path = args.run_dir / "last.pt"
    best_path = args.run_dir / "best.pt"
    csv_path = args.run_dir / "history.csv"

    start_epoch = 1
    best_val = float("inf")
    init_source: str | None = None

    if args.init_weights is not None:
        source = torch.load(args.init_weights, map_location="cpu", weights_only=True)
        source_config = ModelConfig.from_checkpoint(source)
        if (
            source_config.name != "classifier_transfer"
            or source_config.size != config.size
            or not source_config.p2_detection
            or config.name not in ("classifier_transfer", "p3_relocated")
            or not config.p2_detection
        ):
            raise ValueError(
                f"Incompatible warm-start: source={source_config}, target={config}; "
                "expected same-size classifier_transfer P2 checkpoint"
            )
        if (
            source.get("split") != args.split
            or source.get("split_ids") != split_ids
        ):
            raise ValueError("Warm-start checkpoint has different validation split")

        if config.name == "p3_relocated":
            from src.model_variants.p3_relocated import load_from_classifier_transfer
            load_from_classifier_transfer(model, source["model"])
        else:
            model.load_state_dict(source["model"], strict=True)

        init_source = str(args.init_weights.resolve())
        print(f"Warm-started from {init_source}; optimizer and schedule reset")
        # Same shuffle and augmentation randomness for matched baseline/refinement arms.
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

    if args.resume:
        checkpoint = torch.load(
            last_path,
            map_location=device,
            weights_only=True,
        )

        if ModelConfig.from_checkpoint(checkpoint) != config:
            raise RuntimeError("Checkpoint model configuration mismatch")
        if checkpoint.get("early_stop_patience", 0) != args.early_stop_patience:
            raise RuntimeError("Early stopping patience differs from the checkpoint")
        if checkpoint.get("early_stop_min_delta", 0.0) != args.early_stop_min_delta:
            raise RuntimeError("Early stopping min_delta differs from the checkpoint")
        if args.early_stop_patience and checkpoint.get("early_stop_target_epochs") != args.epochs:
            raise RuntimeError(
                "Cannot resume early-stopping run with a different epoch budget; "
                "the cosine LR schedule would no longer match"
            )
        if checkpoint.get("early_stopped", False):
            raise RuntimeError(
                "Run already finished through early stopping; use its best.pt for evaluation"
            )

        saved_augment: bool = bool(checkpoint.get("geom_augment", False))
        if saved_augment != args.geom_augment:
            raise RuntimeError("Augmentation configuration mismatch")

        saved_p2: bool = bool(
            checkpoint.get("p2_detection", False)
        )

        if saved_p2 != args.p2_detection:
            raise RuntimeError(
                "P2 architecture mismatch. "
                "Use the correct --p2-detection flag."
            )
        saved_split = checkpoint.get("split", "source")
        saved_ids = checkpoint.get(
            "split_ids",
            checkpoint.get("held_out"),
        )

        if saved_split != args.split or saved_ids != split_ids:
            raise RuntimeError("Training split mismatch")

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])

        start_epoch = checkpoint["epoch"] + 1
        best_val = float(checkpoint["best_val"])
        stopper.best = best_val
        stopper.bad_epochs = int(checkpoint.get("early_stop_bad_epochs", 0))
        init_source = checkpoint.get("init_weights")

        print(f"Resuming from epoch {start_epoch}; "
              f"early-stop bad epochs: {stopper.bad_epochs}")

    else:
        with csv_path.open("w", newline="") as file:
            csv.writer(file).writerow([
                "epoch",
                "lr",
                "train_total",
                "train_seg",
                "train_det",
                "val_total",
                "val_seg",
                "val_det",
                "seconds",
            ])

    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()

        lr = optimizer.param_groups[0]["lr"]

        train_losses = run_epoch(
            model, criterion, train_loader, optimizer, device,
            log_every_batches=args.log_every_batches,
        )

        val_losses = run_epoch(
            model, criterion, val_loader, None, device,
            log_every_batches=args.log_every_batches,
        )

        scheduler.step()
        elapsed = time.perf_counter() - started

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train {train_losses[0]:.3f} "
            f"(seg {train_losses[1]:.3f}, "
            f"det {train_losses[2]:.3f}) | "
            f"val {val_losses[0]:.3f} "
            f"(seg {val_losses[1]:.3f}, "
            f"det {val_losses[2]:.3f}) | "
            f"{elapsed:.1f}s",
            flush=True,
        )

        with csv_path.open("a", newline="") as file:
            csv.writer(file).writerow([
                epoch,
                lr,
                *train_losses,
                *val_losses,
                elapsed,
            ])

        improved, should_stop = stopper.step(float(val_losses[0]))
        best_val = stopper.best

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "geom_augment" : args.geom_augment,
            "best_val": best_val,
            "split" : args.split,
            "split_ids" : split_ids,
            "p2_detection" : args.p2_detection,
            "variant": config.size,
            "model_config": config.to_dict(),
            "init_weights": init_source,
            "signal_classes": [
                "fusion(Her2+Chr17)",
                "pink(Chr17)",
                "black(Her2)",
            ],
        }
        if args.early_stop_patience:
            checkpoint.update({
                "early_stop_patience": args.early_stop_patience,
                "early_stop_min_delta": args.early_stop_min_delta,
                "early_stop_bad_epochs": stopper.bad_epochs,
                "early_stop_target_epochs": args.epochs,
                "early_stopped": should_stop,
            })

        torch.save(checkpoint, last_path)

        if improved:
            torch.save(checkpoint, best_path)

        if should_stop:
            print(
                f"Early stopping at epoch {epoch}: validation loss did not "
                f"improve by > {args.early_stop_min_delta:g} for "
                f"{stopper.bad_epochs} consecutive epochs. "
                f"Best validation loss: {best_val:.6f}.",
                flush=True,
            )
            break

    print("\nTraining finished.")
    print("Best checkpoint:", best_path)


if __name__ == "__main__":
    main()
