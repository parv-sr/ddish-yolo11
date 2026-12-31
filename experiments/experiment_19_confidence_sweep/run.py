"""Validation-only per-class confidence sweep on frozen Experiment 18."""
import random

import numpy as np
import torch
from PIL import Image, ImageDraw

from .common import arguments, setup, pixels, nms, prediction
from experiments.experiment_14_full_patches.data import CLASS_NAMES
from experiments.experiment_14_full_patches.diagnostics_core import geometry, match, summarize
from experiments.experiment_14_full_patches.run import write_json
from experiments.experiment_16_p3_baseline.report import truth

GRID = tuple(round(i / 100, 2) for i in range(1, 100)) + (.001, .995)
GRID = tuple(sorted(GRID))


class Sweep:
    def __init__(self):
        self.groups = [[[], [], 0] for _ in CLASS_NAMES]

    def update(self, pred, gt, gt_labels):
        boxes, scores, labels = pred
        _, dist = geometry(boxes, gt)
        for ci, group in enumerate(self.groups):
            pi, gi = np.flatnonzero(labels == ci), np.flatnonzero(gt_labels == ci)
            group[0].append(scores[pi])
            group[1].append(match(dist[np.ix_(pi, gi)], 3., True))
            group[2] += len(gi)

    def finish(self):
        return [(np.concatenate(s), np.concatenate(f), n) for s, f, n in self.groups]


def at_threshold(group, threshold):
    scores, flags, gt = group
    keep = scores >= threshold
    tp = int(flags[keep].sum())
    fp = int(keep.sum()) - tp
    fn = gt - tp
    p = tp / (tp + fp) if tp + fp else 0.
    r = tp / gt if gt else 0.
    return {"threshold": threshold, "gt": gt, "tp": tp, "fp": fp, "fn": fn,
            "precision": p, "recall": r, "f1": 2*p*r/(p+r) if p+r else 0.,
            "ap_full_ranking": summarize([scores], [flags], gt)["ap"],
            "ap_after_filtering": summarize([scores[keep]], [flags[keep]], gt)["ap"]}


def choose(groups):
    grid = {cls: [at_threshold(group, t) for t in GRID]
            for cls, group in zip(CLASS_NAMES, groups, strict=True)}
    if any(not group[2] for group in groups):
        raise ValueError("Every class must have validation ground truth")
    selected = {cls: max(rows, key=lambda r: (r["f1"], r["precision"], r["threshold"]))["threshold"]
                for cls, rows in grid.items()}
    return selected, grid


def report(groups, thresholds):
    rows = {cls: at_threshold(group, thresholds[cls])
            for cls, group in zip(CLASS_NAMES, groups, strict=True)}
    evaluable = [r for r in rows.values() if r["gt"]]
    rows["macro"] = {k: float(np.mean([r[k] for r in evaluable])) if evaluable else None
                     for k in ("precision", "recall", "f1", "ap_full_ranking", "ap_after_filtering")}
    rows["totals"] = {k: sum(rows[c][k] for c in CLASS_NAMES) for k in ("gt", "tp", "fp", "fn")}
    return rows


def overlay(record, gt, labels, pred, selected, path):
    boxes, scores, classes = pred
    with Image.open(record["path"]) as im:
        original = im.convert("RGB").resize((768,768), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (3072, 808), "white")
    chosen = scores >= np.array([selected[CLASS_NAMES[c]] for c in classes])
    base = scores >= .25
    for i, (title, bb, cc) in enumerate((("Original", [], []), ("Ground truth", gt, labels),
                                        ("Baseline conf=.25", boxes[base], classes[base]),
                                        ("Validation-selected thresholds", boxes[chosen], classes[chosen]))):
        im = original.copy()
        draw = ImageDraw.Draw(im)
        for box, c in zip(bb, cc):
            color = ("#00e5ff", "#ff40a0", "#ffb000")[int(c)]
            draw.rectangle(tuple(float(v)*3 for v in box), outline=color, width=2)
            x,y = (box[:2]+box[2:])*1.5
            draw.ellipse((x-2,y-2,x+2,y+2), fill=color)
        canvas.paste(im, (i*768,40))
        ImageDraw.Draw(canvas).text((i*768+8,8),title,fill="black")
    canvas.save(path)


@torch.inference_mode()
def collect(model, records, device, split, gallery=None, selected=None):
    acc = Sweep()
    indices = random.Random(42).sample(range(len(records)), 5) if gallery else []
    chosen = {idx:i+1 for i,idx in enumerate(indices)}
    for i, record in enumerate(records):
        pred = prediction(nms(model(pixels(record, device))["signals"][0]))
        gt, labels = truth(record)
        acc.update(pred, gt, labels)
        if i in chosen:
            overlay(record, gt, labels, pred, selected, gallery / f"{chosen[i]:02d}.png")
        if (i+1)%30 == 0 or i+1 == len(records):
            print(f"{split}: {i+1}/{len(records)}", flush=True)
    return acc.finish(), [records[i]["relative_path"] for i in indices]


def print_report(split, result):
    print(split, flush=True)
    for setting, rows in result.items():
        for cls in (*CLASS_NAMES, "macro"):
            r = rows[cls]
            print(f"{setting} {cls}: conf={r.get('threshold','classwise')} "
                  f"P={100*r['precision']:.2f} R={100*r['recall']:.2f} F1={100*r['f1']:.2f} "
                  f"AP3(full)={100*r['ap_full_ranking']:.2f} AP3(filtered)={100*r['ap_after_filtering']:.2f}", flush=True)


def main(argv=None):
    args = arguments(__doc__, "runs/experiment_19_confidence_sweep", argv)
    model, splits, device, meta = setup(args)
    valid, _ = collect(model, splits["valid"], device, "Validation")
    selected, grid = choose(valid)
    print("Locked thresholds:", selected, flush=True)
    baseline = dict.fromkeys(CLASS_NAMES, .25)
    validation = {"baseline": report(valid, baseline), "selected": report(valid, selected)}
    print_report("Validation", validation)
    args.run_root.mkdir(parents=True, exist_ok=True)
    gallery = args.run_root / "overlays"
    gallery.mkdir()
    test, images = collect(model, splits["test"], device, "Test", gallery, selected)
    testing = {"baseline": report(test, baseline), "selected": report(test, selected)}
    print_report("Test", testing)
    write_json(args.run_root / "metrics.json", {**meta, "experiment": 19,
        "selection": "independent per-class maximum validation F1@3px; ties precision then higher threshold",
        "selected_thresholds": selected, "validation_grid": grid, "validation": validation,
        "test": testing, "overlay_images": images, "matching": "same-class greedy confidence-ordered centre <=3px",
        "ap_note": "Full ranking AP invariant to operating threshold; filtered AP truncates ranking."})


if __name__ == "__main__":
    main()
