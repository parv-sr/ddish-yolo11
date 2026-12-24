"""Experiment 08: paired P3 SPPF+C2PSA relocation using s/l best checkpoints.

Each size runs (1) original-architecture continuation and (2) P3 relocation
from the *same* best.pt. Same epochs, optimizer reset, seed, batch and LR.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = ("s", "l")
SLIDES = {"503610SL-SNG", "503674SL-SNG", "503763SL-SNG"}


def commands(size: str, arm: str, source: Path, run_dir: Path,
             epochs: int = 15, batch_size: int = 2, lr: float = 5e-5,
             resume: bool = False) -> dict[str, list[str]]:
    if size not in SIZES or arm not in ("control", "p3_relocated"):
        raise ValueError(f"Unknown size/arm {size}/{arm}")
    model = "classifier_transfer" if arm == "control" else "p3_relocated"
    train = [
        sys.executable, "-m", "src.train", "--model", model,
        "--size", size, "--epochs", str(epochs),
        "--batch-size", str(batch_size), "--lr", str(lr),
        "--split", "random", "--p2-detection", "--geom-augment",
        "--run-dir", str(run_dir),
    ]
    if resume:
        train.append("--resume")
    else:
        train.extend(["--init-weights", str(source)])
    return {
        "smoke": [sys.executable, "-m", "scripts.smoke_train",
                  "--model", model, "--size", size, "--p2-detection"],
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


def run_step(name: str, cmd: list[str], dry_run: bool) -> None:
    print(f"\n[{name}] {shlex.join(cmd)}", flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)


def verify_input(source_paths: dict[str, Path]) -> None:
    import torch
    from src.dataset import load_records, split_random
    from src.model_variants import ModelConfig

    records = load_records(ROOT / "data/raw")
    if len(records) != 900 or {r["slide"] for r in records} != SLIDES:
        raise RuntimeError("Experiment 08 requires only the original 900-patch dataset")
    _, validation, split_ids = split_random(records, seed=42, val_fraction=0.2)
    if len(validation) != 180:
        raise RuntimeError("Expected seed-42 split of 720 train / 180 validation")
    for size, path in source_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing YOLO11{size} baseline: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ModelConfig.from_checkpoint(ckpt)
        if cfg != ModelConfig(name="classifier_transfer", size=size, p2_detection=True):
            raise ValueError(f"Unexpected baseline architecture in {path}: {cfg}")
        if ckpt.get("split") != "random" or ckpt.get("split_ids") != split_ids:
            raise ValueError(f"Baseline in {path} uses a different validation split")
        print(f"Validated YOLO11{size} source: {path}", flush=True)
    print("Validated 900 original patches and baseline checkpoint splits", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--s-best", type=Path, default=Path("runs/experiment_06_yolo11s/best.pt"))
    parser.add_argument("--l-best", type=Path, default=Path("runs/capacity_sweep/yolo11l/best.pt"))
    parser.add_argument("--run-root", type=Path, default=Path("runs/experiment_08_p3"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch size and lr must be positive")
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("Duplicate sizes are not permitted")
    source_paths = {
        size: ((p if p.is_absolute() else ROOT / p).resolve())
        for size, p in (("s", args.s_best), ("l", args.l_best))
        if size in args.sizes
    }
    root = args.run_root if args.run_root.is_absolute() else ROOT / args.run_root

    if not args.dry_run:
        verify_input(source_paths)

    for size in args.sizes:
        for arm in ("control", "p3_relocated"):
            folder = root / f"yolo11{size}" / arm
            # Two runs always start from identical original best.pt weights.
            if args.resume and (folder / "last.pt").is_file():
                import torch
                saved = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
                complete = int(saved["epoch"]) >= args.epochs
                resume = not complete
                if saved.get("init_weights") != str(source_paths[size]):
                    raise ValueError(f"Source checkpoint changed for {folder}")
            else:
                complete = False
                resume = False
                # src.train creates its directory before loading warm-start weights.
                # An interrupted/failed load can therefore leave an empty directory.
                # Reuse only truly empty directories; never overwrite partial outputs.
                if (
                    not args.dry_run and not args.smoke_only
                    and folder.exists() and any(folder.iterdir())
                ):
                    parser.error(
                        f"{folder} contains files without a resumable checkpoint. "
                        "Inspect it or use a different --run-root."
                    )
            steps = commands(size, arm, source_paths[size], folder,
                             epochs=args.epochs, batch_size=args.batch_size,
                             lr=args.lr, resume=resume)
            if not args.resume or not (folder / "last.pt").exists():
                run_step(f"{size}/{arm}:smoke", steps["smoke"], args.dry_run)
            if args.smoke_only:
                continue
            if not complete:
                run_step(f"{size}/{arm}:train", steps["train"], args.dry_run)
            else:
                print(f"Already trained: {folder}", flush=True)
            report = folder / "evaluation_best_bs1" / "metrics.json"
            if not args.dry_run and report.exists():
                if args.resume:
                    print(f"Already evaluated: {report}", flush=True)
                    continue
                raise RuntimeError(f"Refusing to overwrite {report}")
            run_step(f"{size}/{arm}:evaluation", steps["evaluate"], args.dry_run)

    print("\nExperiment 08 paired P3 relocation comparisons complete.", flush=True)


if __name__ == "__main__":
    main()
