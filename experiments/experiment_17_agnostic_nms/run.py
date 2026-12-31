"""Sweep signal NMS on validation and evaluate locked settings on test."""
import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from experiments.experiment_14_full_patches.data import CLASS_NAMES, load_partition
from experiments.experiment_14_full_patches.model import build_model
from experiments.experiment_14_full_patches.run import write_json
from experiments.experiment_14_full_patches.diagnostics_core import arrays
from experiments.experiment_16_p3_baseline.report import (
    CentreAndIoUMetrics, truth, update_signal,
)
from src.evaluation.metrics import APAccumulator
from src.inference.postprocess import non_max_suppression, EVAL_NMS_MAX_TIME_IMG

BASELINE = "aware_0.70"
THRESHOLDS = (.50, .55, .60, .65)
SETTINGS = {BASELINE: (False, .70)}
SETTINGS.update({f"{mode}_{iou:.2f}": (mode == "agnostic", iou)
                 for iou in THRESHOLDS for mode in ("aware", "agnostic")})


def select_agnostic(results):
    """Validation macro F1 at 3px, then AP at 3px, then higher IoU."""
    candidates = [key for key in SETTINGS if SETTINGS[key][0]]
    def rank(key):
        macro = results[key]["matching"]["centre_3px"]["macro"]
        return macro["f1"], macro["ap"], SETTINGS[key][1]
    return max(candidates, key=rank)


def suppress(decoded, setting):
    agnostic, iou = SETTINGS[setting]
    # Ultralytics NMS may convert coordinates in-place. Every setting must
    # start from the same untouched pre-NMS predictions.
    rows = non_max_suppression(
        decoded.clone(), conf_thres=.001, iou_thres=iou,
        nc=len(CLASS_NAMES), max_det=300, agnostic=agnostic,
        max_time_img=EVAL_NMS_MAX_TIME_IMG,
    )[0]
    return arrays(rows[:, :4].cpu().numpy(), rows[:, 4].cpu().numpy(),
                  rows[:, 5].long().cpu().numpy())


class Metrics:
    def __init__(self):
        self.signal = APAccumulator(CLASS_NAMES, fixed_conf=.25)
        self.matching = CentreAndIoUMetrics()

    def update(self, prediction, gt, gt_labels):
        update_signal(self.signal, *prediction, gt, gt_labels)
        self.matching.update(*prediction, gt, gt_labels)

    def summarize(self):
        signal = self.signal.summarize()
        for row in signal["classes"]:
            row["ap50_95"] = row["map50_95"]
        return {"signal_detection": signal, "matching": self.matching.summarize()}


def comparison_overlay(path, gt, labels, baseline, selected, key, output):
    colors = ("#00e5ff", "#ff40a0", "#ffb000")
    with Image.open(path) as source:
        original = source.convert("RGB").resize((768, 768), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (4 * 768, 808), "white")
    def fixed(pred):
        b, s, c = pred
        return b[s >= .25], c[s >= .25]
    panels = (("Original", [], []), ("Ground truth", gt, labels),
              ("Baseline aware 0.70", *fixed(baseline)),
              (key + " (conf >= 0.25)", *fixed(selected)))
    for i, (title, boxes, classes) in enumerate(panels):
        im = original.copy()
        draw = ImageDraw.Draw(im)
        for box, cls in zip(boxes, classes):
            draw.rectangle(tuple(float(v) * 3 for v in box), outline=colors[int(cls)], width=2)
            cx, cy = (np.asarray(box[:2]) + np.asarray(box[2:])) * 1.5
            draw.ellipse((cx-2, cy-2, cx+2, cy+2), fill=colors[int(cls)])
        canvas.paste(im, (i * 768, 40))
        ImageDraw.Draw(canvas).text((i * 768 + 8, 8),
            title + " | cyan=Black, magenta=Pink, orange=Fusion", fill="black")
    canvas.save(output)


@torch.inference_mode()
def evaluate(model, records, keys, device, split, gallery=None, selected=None):
    acc = {key: Metrics() for key in keys}
    indices = random.Random(42).sample(range(len(records)), 5) if gallery is not None else []
    chosen = {index: number for number, index in enumerate(indices, 1)}
    for index, record in enumerate(records):
        with Image.open(record["path"]) as image:
            x = torch.from_numpy(np.array(image.convert("RGB"), copy=True))
        x = x.permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        decoded = model(x)["signals"][0]
        gt, gt_labels = truth(record)
        predictions = {}
        for key in keys:
            pred = suppress(decoded, key)
            acc[key].update(pred, gt, gt_labels)
            if index in chosen:
                predictions[key] = pred
        if index in chosen:
            comparison_overlay(record["path"], gt, gt_labels, predictions[BASELINE],
                               predictions[selected], selected,
                               gallery / f"{chosen[index]:02d}.png")
        if (index + 1) % 30 == 0 or index + 1 == len(records):
            print(f"{split}: {index+1}/{len(records)}", flush=True)
    return ({key: item.summarize() for key, item in acc.items()},
            [records[i]["relative_path"] for i in indices])


def print_table(title, results):
    print(f"\n{title}", flush=True)
    print(f"{'Setting':<17} {'AP@3px':>9} {'P@3px':>9} {'R@3px':>9} {'F1@3px':>9} {'mAP50-95':>10} {'TP':>7} {'FP':>7}")
    for key, report in results.items():
        groups = report["matching"]["centre_3px"]
        m = groups["macro"]
        ap = report["signal_detection"]["macro"]["map50_95"]
        tp = sum(groups[c]["tp"] for c in CLASS_NAMES)
        fp = sum(groups[c]["fp"] for c in CLASS_NAMES)
        print(f"{key:<17} {100*m['ap']:9.2f} {100*m['precision']:9.2f} "
              f"{100*m['recall']:9.2f} {100*m['f1']:9.2f} {100*ap:10.2f} {tp:7d} {fp:7d}",
              flush=True)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--weights", type=Path,
                   default=Path("runs/yolo11l_p3_attention_sng_to_hbch/best.pt"))
    p.add_argument("--run-root", type=Path, default=Path("runs/experiment_17_agnostic_nms"))
    args = p.parse_args(argv)
    if args.run_root.exists() and any(args.run_root.iterdir()):
        raise FileExistsError("Output directory is not empty; choose a new --run-root")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    splits, manifest = load_partition(args.dataset_root)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    protocol = checkpoint["protocol"]
    if (protocol.get("schema") != "ddish_yolo11l_p3_signal_map_baseline_v1"
            or protocol.get("checkpoint_selection") != "max_validation_signal_map50_95"
            or protocol["manifest"] != manifest
            or protocol["model"] != "yolo11l_p3_attention"
            or protocol["nms_iou"] != .7
            or protocol["fixed_prf1_conf"] != .25
            or protocol["minimum_ap_conf"] != .001
            or protocol["max_det"] != 300):
        raise ValueError("Expected Experiment 16 checkpoint and identical dataset/protocol")
    epoch = int(checkpoint["epoch"])
    if not np.isclose(checkpoint["history"][-1][-1], checkpoint["best_map"], rtol=0, atol=1e-12):
        raise ValueError("Use Experiment 16 best.pt rather than last.pt")
    device = torch.device("cuda")
    model = build_model().to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    del checkpoint
    print(f"Frozen Experiment 16 checkpoint: epoch {epoch}", flush=True)
    valid, _ = evaluate(model, splits["valid"], list(SETTINGS), device, "Validation")
    print_table("Validation sweep (confidence 0.25)", valid)
    selected = select_agnostic(valid)
    paired = f"aware_{SETTINGS[selected][1]:.2f}"
    baseline_f1 = valid[BASELINE]["matching"]["centre_3px"]["macro"]["f1"]
    selected_f1 = valid[selected]["matching"]["centre_3px"]["macro"]["f1"]
    preferred = selected if selected_f1 > baseline_f1 else BASELINE
    print(f"Locked agnostic setting: {selected}; matched control: {paired}; "
          f"validation preference (baseline vs agnostic): {preferred}", flush=True)
    # No other candidate is evaluated on test. The matched aware control
    # separates the effect of class-agnostic suppression from IoU alone.
    args.run_root.mkdir(parents=True, exist_ok=True)
    gallery = args.run_root / "overlays"
    gallery.mkdir()
    test, images = evaluate(model, splits["test"], [BASELINE, paired, selected],
                            device, "Test", gallery, selected)
    print_table("Locked HBCH test comparison", test)
    for cls in CLASS_NAMES:
        print(cls, flush=True)
        for key, result in test.items():
            m = result["matching"]["centre_3px"][cls]
            print(f"  {key}: AP={100*m['ap']:.2f} P={100*m['precision']:.2f} "
                  f"R={100*m['recall']:.2f} F1={100*m['f1']:.2f} "
                  f"TP={m['tp']} FP={m['fp']} FN={m['fn']}", flush=True)
    report = {
        "experiment": 17, "model": protocol["model"], "best_epoch": epoch,
        "checkpoint_sha256": digest(args.weights),
        "source_sha256_by_subject": manifest["source_sha256_by_subject"],
        "subjects": {k: manifest[k]["subjects"] for k in ("valid", "test")},
        "images": {k: len(splits[k]) for k in ("valid", "test")},
        "classes": list(CLASS_NAMES), "fixed_conf": .25,
        "minimum_ap_conf": .001, "max_det": 300,
        "settings": {k: {"agnostic": a, "iou": i} for k, (a, i) in SETTINGS.items()},
        "selection": "validation class-aware macro F1@3px; ties AP@3px then higher NMS IoU",
        "selected_agnostic": selected, "matched_aware_control": paired,
        "validation_preference": preferred,
        "validation": valid, "test": test, "overlay_images": images,
    }
    write_json(args.run_root / "metrics.json", report)
    print(f"Saved {args.run_root / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
