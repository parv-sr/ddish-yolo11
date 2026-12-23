"""Run YOLO11m/l/x capacity experiments on the unchanged original data."""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = ("m", "l", "x")
EXPECTED_SLIDES = frozenset({"503610SL-SNG", "503674SL-SNG", "503763SL-SNG"})

def commands(size: str, run_dir: Path, resume: bool = False) -> dict[str, list[str]]:
    if size not in SIZES:
        raise ValueError(f"Unsupported sweep model size: {size}")
    python = sys.executable
    train = [
        python, "-m", "src.train",
        "--model", "classifier_transfer", "--size", size,
        "--epochs", "50", "--batch-size", "8", "--lr", "1e-4",
        "--split", "random", "--p2-detection", "--geom-augment",
        "--run-dir", str(run_dir),
    ]
    if resume:
        train.append("--resume")
    steps = {
        "smoke": [python, "-m", "scripts.smoke_train",
                  "--model", "classifier_transfer", "--size", size, "--p2-detection"],
        "train": train,
    }
    for checkpoint in ("best", "last"):
        steps[f"evaluate_{checkpoint}"] = [
            python, "-m", "src.evaluation.evaluate",
            "--weights", str(run_dir / f"{checkpoint}.pt"),
            "--split", "random", "--batch-size", "1",
            "--conf", "0.001", "--fixed-conf", "0.25",
            "--nms-iou", "0.70", "--max-det", "300",
            "--output-dir", str(run_dir / f"evaluation_{checkpoint}_bs1"),
        ]
    steps["count_best"] = [
        python, "-m", "src.evaluation.counts",
        "--weights", str(run_dir / "best.pt"),
        "--signal-conf", "0.25", "--nucleus-conf", "0.50",
        "--nms-iou", "0.70", "--max-det", "300",
        "--output-dir", str(run_dir / "counting_best"),
    ]
    return steps

def verify_original_dataset() -> None:
    from src.dataset import load_records, split_random
    records = load_records(ROOT / "data/raw")
    slides = {record["slide"] for record in records}
    if len(records) != 900 or slides != EXPECTED_SLIDES:
        raise RuntimeError(
            "This capacity sweep requires the original 900 patches in the three "
            f"original slide folders. Found {len(records)} records in {sorted(slides)}. "
            "Do not add the new dataset to data/raw/ yet."
        )
    _, validation, _ = split_random(records, seed=42, val_fraction=0.2)
    if len(validation) != 180:
        raise RuntimeError("Expected 180 validation images from seed 42")
    print("Verified original data: 720 train / 180 validation", flush=True)

def run_step(label: str, command: list[str], dry_run: bool) -> None:
    print(f"\n[{label}] {shlex.join(command)}", flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--run-root", type=Path, default=Path("runs/capacity_sweep"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.smoke_only and args.skip_smoke:
        parser.error("--smoke-only conflicts with --skip-smoke")
    if len(set(args.sizes)) != len(args.sizes):
        parser.error("--sizes must not contain duplicates")

    root = args.run_root if args.run_root.is_absolute() else ROOT / args.run_root
    if not args.dry_run:
        verify_original_dataset()
        if not args.smoke_only:
            for size in args.sizes:
                run_dir = root / f"yolo11{size}"
                if run_dir.exists() and not args.resume:
                    parser.error(f"{run_dir} exists; use --resume or a different --run-root")
                if args.resume and run_dir.exists() and not (run_dir / "last.pt").exists():
                    parser.error(f"{run_dir} exists without last.pt; inspect before resuming")

    for size in args.sizes:
        run_dir = root / f"yolo11{size}"
        resume_checkpoint = args.resume and (run_dir / "last.pt").is_file()
        steps = commands(size, run_dir, resume=resume_checkpoint)
        print(f"\n===== YOLO11{size} =====", flush=True)
        if not args.skip_smoke:
            run_step(f"{size}:smoke", steps["smoke"], args.dry_run)
        if args.smoke_only:
            continue
        run_step(f"{size}:train", steps["train"], args.dry_run)
        for key, folder in (
            ("evaluate_best", "evaluation_best_bs1"),
            ("evaluate_last", "evaluation_last_bs1"),
            ("count_best", "counting_best"),
        ):
            report_dir = run_dir / folder
            if not args.dry_run and report_dir.exists():
                if args.resume and (report_dir / "metrics.json").is_file():
                    print(f"Skipping completed report: {report_dir}", flush=True)
                    continue
                raise RuntimeError(f"Existing incomplete report directory: {report_dir}")
            run_step(f"{size}:{key}", steps[key], args.dry_run)

    print("\nCapacity sweep finished (or commands printed).", flush=True)

if __name__ == "__main__":
    main()
