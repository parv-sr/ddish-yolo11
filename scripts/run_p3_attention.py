"""Experiment 09: train add-only P3 C2PSA and matched controls from pretrained YOLO11.

IMPORTANT: No D-DISH checkpoints are loaded at initialization. Every new run
uses the original Ultralytics yolo11{size}-seg.pt and yolo11{size}.pt weights.
The original P5 SPPF/C2PSA remains in the P3-attention variant.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = ("s", "l")
ARMS = ("control", "p3_attention")
SLIDES = {"503610SL-SNG", "503674SL-SNG", "503763SL-SNG"}


def commands(size: str, arm: str, run_dir: Path, *,
             epochs: int = 50, batch_size: int = 2,
             lr: float = 1e-4, resume: bool = False) -> dict[str, list[str]]:
    if size not in SIZES or arm not in ARMS:
        raise ValueError(f"Unsupported model or arm: {size}/{arm}")
    model_name = "classifier_transfer" if arm == "control" else "p3_attention"
    train = [
        sys.executable, "-m", "src.train",
        "--model", model_name, "--size", size,
        "--epochs", str(epochs), "--batch-size", str(batch_size),
        "--lr", str(lr), "--split", "random",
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
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--run-root", type=Path, default=Path("runs/experiment_09_p3_attention"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.arms)) != len(args.arms):
        parser.error("Do not repeat size or arm choices")
    root = args.run_root if args.run_root.is_absolute() else ROOT / args.run_root

    if not args.dry_run:
        verify_original_dataset()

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
                        name="classifier_transfer" if arm == "control" else "p3_attention",
                        size=size, p2_detection=True,
                    )
                    if ModelConfig.from_checkpoint(saved) != expected:
                        raise RuntimeError(f"Unexpected checkpoint architecture in {last}")
                    if saved.get("split") != "random" or saved.get("geom_augment") is not True:
                        raise RuntimeError(f"Unexpected training data/augmentation protocol in {last}")
                    if saved.get("init_weights") is not None:
                        raise RuntimeError(f"Refusing run initialized from a D-DISH checkpoint: {last}")
                    complete = int(saved["epoch"]) >= args.epochs
                    can_resume = not complete
                elif any(folder.iterdir()):
                    parser.error(
                        f"{folder} contains partial files without last.pt. "
                        "Inspect them manually or change --run-root."
                    )

            steps = commands(
                size, arm, folder, epochs=args.epochs, batch_size=args.batch_size,
                lr=args.lr, resume=can_resume,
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

    print("\nExperiment 09 complete.", flush=True)


if __name__ == "__main__":
    main()
