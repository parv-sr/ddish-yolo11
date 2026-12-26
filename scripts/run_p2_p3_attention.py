"""Experiment 12: joint P2+P3 C2PSA trained from official pretrained YOLO11.

IMPORTANT: No D-DISH checkpoints are loaded at initialization. Every new run
uses the original Ultralytics yolo11{size}-seg.pt and yolo11{size}.pt weights.
Both new attention modules initialize from scratch; original P5 SPPF/C2PSA stays intact.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = ("s", "l")
ARMS = ("p2_p3_attention",)
SLIDES = {"503610SL-SNG", "503674SL-SNG", "503763SL-SNG"}


def commands(size: str, arm: str, run_dir: Path, *,
             epochs: int = 200, batch_size: int = 2,
             lr: float = 1e-4, early_stop_patience: int = 30,
             early_stop_min_delta: float = 1e-3,
             resume: bool = False, log_every_batches: int = 10) -> dict[str, list[str]]:
    if size not in SIZES or arm not in ARMS:
        raise ValueError(f"Unsupported model or arm: {size}/{arm}")
    model_name = "p2_p3_attention"
    train = [
        sys.executable, "-m", "src.train",
        "--model", model_name, "--size", size,
        "--epochs", str(epochs), "--batch-size", str(batch_size),
        "--lr", str(lr),
        "--log-every-batches", str(log_every_batches),
        "--early-stop-patience", str(early_stop_patience),
        "--early-stop-min-delta", str(early_stop_min_delta),
        "--split", "random",
        "--p2-detection", "--geom-augment",
        "--run-dir", str(run_dir),
    ]
    if resume:
        # Resume only this run's own last.pt, never another experiment's best.pt.
        train.append("--resume")

    return {
        "smoke": [
            sys.executable, "-m", "scripts.smoke_train",
            "--model", model_name, "--size", size, "--p2-detection",
            "--batch-size", str(batch_size), "--profile-vram",
        ],
        "train": train,
        "evaluate": [
            sys.executable, "-m", "src.evaluation.evaluate",
            "--weights", str(run_dir / "best.pt"),
            "--split", "random", "--batch-size", "1",
            "--conf", "0.001", "--fixed-conf", "0.25",
            "--nms-iou", "0.70", "--max-det", "300",
            "--output-dir", str(run_dir / "evaluation_best_bs1"),
        ],
    }


def verify_original_dataset() -> None:
    from src.dataset import load_records, split_random

    records = load_records(ROOT / "data/raw")
    slides = {record["slide"] for record in records}
    if len(records) != 900 or slides != SLIDES:
        raise RuntimeError(
            f"Expected only the original 900 patches from {sorted(SLIDES)}; "
            f"found {len(records)} records from {sorted(slides)}. "
            "Keep the incoming images outside data/raw."
        )
    _, validation, _ = split_random(records, seed=42, val_fraction=0.2)
    if len(validation) != 180:
        raise RuntimeError("Expected the original seed-42 720/180 split")
    print("Original 900 patches verified; random split 720/180, seed=42", flush=True)


def run_step(label: str, cmd: list[str], dry_run: bool) -> None:
    print(f"\n[{label}] {shlex.join(cmd)}", flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=["l"])
    parser.add_argument(
        "--arms", nargs="+", choices=ARMS, default=["p2_p3_attention"],
        help="Train only the joint P2+P3 arm; reuse previous experiment controls.",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument(
        "--early-stop-patience", type=int, default=30,
        help="Stop after this many epochs without improved validation loss.",
    )
    parser.add_argument(
        "--early-stop-min-delta", type=float, default=1e-3,
        help="Minimum absolute decrease in validation loss to reset patience.",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--log-every-batches", type=int, default=10,
                        help="Print progress after the first batch and every N batches.")
    parser.add_argument("--run-root", type=Path, default=Path("runs/experiment_12_p2_p3_attention"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    if args.log_every_batches < 1:
        parser.error("--log-every-batches must be >= 1")
    if args.early_stop_patience < 1 or not (0 <= args.early_stop_min_delta < float("inf")):
        parser.error("early-stop-patience must be >=1 and min-delta finite and nonnegative")
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.arms)) != len(args.arms):
        parser.error("Do not repeat size or arm choices")
    root = args.run_root if args.run_root.is_absolute() else ROOT / args.run_root

    if not args.dry_run:
        verify_original_dataset()
        # Prevent accidental multi-hour CPU training on remote Windows hosts.
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable in this Python environment; refusing to "
                "launch Experiment 12 on CPU. Check torch.version.cuda and "
                "torch.cuda.is_available() before retrying."
            )
        print(f"CUDA ready: {torch.cuda.get_device_name(0)}", flush=True)

    for size in args.sizes:
        for arm in args.arms:
            folder = root / f"yolo11{size}" / arm
            last = folder / "last.pt"
            report_dir = folder / "evaluation_best_bs1"
            report = report_dir / "metrics.json"
            complete = False
            can_resume = False

            if not args.dry_run and not args.smoke_only and folder.exists():
                if last.is_file():
                    if not args.resume:
                        parser.error(f"{folder} already has a checkpoint. Use --resume.")
                    import torch
                    from src.model_variants import ModelConfig

                    saved = torch.load(last, map_location="cpu", weights_only=True)
                    expected = ModelConfig(
                        name="p2_p3_attention",
                        size=size, p2_detection=True,
                    )
                    if ModelConfig.from_checkpoint(saved) != expected:
                        raise RuntimeError(f"Unexpected checkpoint architecture in {last}")
                    if saved.get("split") != "random" or saved.get("geom_augment") is not True:
                        raise RuntimeError(f"Unexpected training data/augmentation protocol in {last}")
                    if saved.get("init_weights") is not None:
                        raise RuntimeError(f"Refusing run initialized from a D-DISH checkpoint: {last}")
                    if (
                        saved.get("early_stop_patience") != args.early_stop_patience
                        or saved.get("early_stop_min_delta") != args.early_stop_min_delta
                        or saved.get("early_stop_target_epochs") != args.epochs
                    ):
                        raise RuntimeError(
                            f"{last} was trained with another epoch/early-stopping protocol. "
                            "Use the original options to finish it, or choose a fresh --run-root."
                        )
                    complete = (
                        int(saved["epoch"]) >= args.epochs
                        or bool(saved.get("early_stopped", False))
                    )
                    can_resume = not complete
                elif any(folder.iterdir()):
                    parser.error(
                        f"{folder} contains partial files without last.pt. "
                        "Inspect them manually or change --run-root."
                    )

            steps = commands(
                size, arm, folder, epochs=args.epochs, batch_size=args.batch_size,
                lr=args.lr,
                early_stop_patience=args.early_stop_patience,
                early_stop_min_delta=args.early_stop_min_delta,
                log_every_batches=args.log_every_batches,
                resume=can_resume,
            )
            if not args.resume or not last.is_file():
                run_step(f"{size}/{arm} smoke", steps["smoke"], args.dry_run)
            if args.smoke_only:
                continue

            if not complete:
                run_step(f"{size}/{arm} train", steps["train"], args.dry_run)
            else:
                print(f"Already trained: {folder}", flush=True)

            if not args.dry_run and report_dir.exists():
                if args.resume and report.is_file():
                    print(f"Already evaluated: {report}", flush=True)
                    continue
                raise RuntimeError(f"Existing incomplete evaluation directory: {report_dir}")
            run_step(f"{size}/{arm} evaluation", steps["evaluate"], args.dry_run)

    print("\nExperiment 12 P2+P3 attention complete.", flush=True)


if __name__ == "__main__":
    main()
