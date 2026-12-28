"""Read-only signal diagnostics, shared by both detector repositories."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASS_NAMES = ("HER2 (black)", "Chr17 (pink)", "Fusion")
IOU_THRESHOLDS = (.1, .25, .5, .75)
DIST_THRESHOLDS = (1., 2., 3., 5.)
FIXED_CONF = .25
MIN_CONF = .001
MAX_DET = 300


def arrays(boxes, scores, labels):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=int).reshape(-1)
    if not (len(boxes) == len(scores) == len(labels)):
        raise ValueError("Inconsistent prediction lengths")
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("Nonfinite predictions")
    if np.any((labels < 0) | (labels >= len(CLASS_NAMES))):
        raise ValueError("Unexpected signal class")
    boxes = boxes.clip(0, 256)
    keep = np.flatnonzero((scores >= MIN_CONF) &
                          (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))
    keep = keep[np.argsort(-scores[keep], kind="stable")][:MAX_DET]
    return boxes[keep], scores[keep], labels[keep]


def geometry(pred, gt):
    lt = np.maximum(pred[:, None, :2], gt[None, :, :2])
    rb = np.minimum(pred[:, None, 2:], gt[None, :, 2:])
    inter = np.maximum(rb - lt, 0).prod(axis=-1)
    union = (pred[:, 2:] - pred[:, :2]).prod(axis=-1)[:, None] + (
        gt[:, 2:] - gt[:, :2]).prod(axis=-1)[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    pc = (pred[:, :2] + pred[:, 2:]) / 2
    gc = (gt[:, :2] + gt[:, 2:]) / 2
    dist = np.linalg.norm(pc[:, None, :] - gc[None, :, :], axis=-1)
    return iou, dist


def match(quality, threshold, distance=False):
    """Confidence-ordered, one-to-one greedy matching; highest IoU or nearest centre."""
    used = np.zeros(quality.shape[1], dtype=bool)
    flags = np.zeros(quality.shape[0], dtype=bool)
    for i, row in enumerate(quality):
        eligible = np.flatnonzero(~used & ((row <= threshold) if distance else (row >= threshold)))
        if len(eligible):
            best = eligible[np.argmin(row[eligible]) if distance else np.argmax(row[eligible])]
            flags[i] = True
            used[best] = True
    return flags


def summarize(scores, flags, gt):
    scores = np.concatenate(scores) if scores else np.empty(0)
    flags = np.concatenate(flags) if flags else np.empty(0, dtype=bool)
    order = np.argsort(-scores, kind="stable")
    scores, flags = scores[order], flags[order]
    fixed = scores >= FIXED_CONF
    tp = int(flags[fixed].sum())
    fp = int(fixed.sum()) - tp
    fn = gt - tp
    p = tp / (tp + fp) if tp + fp else 0.
    r = tp / gt if gt else 0.
    if gt and len(flags) and flags.any():
        recall = np.r_[0., np.cumsum(flags) / gt, 1.]
        precision = np.r_[0., np.cumsum(flags) / np.arange(1, len(flags)+1), 0.]
        precision = np.maximum.accumulate(precision[::-1])[::-1]
        ap = float(precision[np.searchsorted(recall, np.linspace(0, 1, 101))].mean())
    else:
        ap = 0.
    return {"gt": gt, "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r,
            "f1": 2*p*r/(p+r) if p+r else 0., "ap": ap}


def dimensions(boxes):
    if not boxes:
        return {"count": 0}
    wh = np.concatenate(boxes, axis=0)
    if not len(wh):
        return {"count": 0}
    def q(a):
        return [float(x) for x in np.percentile(a, [10, 50, 90])]
    return {"count": len(wh), "width_p10_p50_p90": q(wh[:, 0]),
            "height_p10_p50_p90": q(wh[:, 1]), "area_p10_p50_p90": q(wh.prod(axis=1))}


def overlay(path, pred, scores, labels, gt, gt_labels, output):
    colors = ("#00e5ff", "#ff40a0", "#ffb000")
    with Image.open(path) as source:
        original = source.convert("RGB").resize((768, 768), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (768*3, 808), "white")
    for panel, title in enumerate(("Original", "Ground truth", "Predictions >= 0.25")):
        im = original.copy()
        draw = ImageDraw.Draw(im)
        if panel == 1:
            boxes, classes = gt, gt_labels
        elif panel == 2:
            boxes, classes = pred[scores >= FIXED_CONF], labels[scores >= FIXED_CONF]
        else:
            boxes, classes = [], []
        for box, cls in zip(boxes, classes):
            draw.rectangle(tuple(float(v)*3 for v in box), outline=colors[int(cls)], width=2)
            cx, cy = (np.asarray(box[:2]) + np.asarray(box[2:])) * 1.5
            draw.ellipse((cx-2, cy-2, cx+2, cy+2), fill=colors[int(cls)])
        canvas.paste(im, (panel*768, 40))
        ImageDraw.Draw(canvas).text((panel*768+8, 8), title+" | cyan=Black, magenta=Pink, orange=Fusion", fill="black")
    canvas.save(output)


def diagnose(records, predict, output, visualize=12):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    gallery = output / "overlays"
    if visualize:
        gallery.mkdir(exist_ok=True)
    chosen = set(np.linspace(0, len(records)-1, min(visualize, len(records)), dtype=int)) if visualize else set()
    specs = [(f"iou_{v:g}", v, False) for v in IOU_THRESHOLDS]
    specs += [(f"centre_{v:g}px", v, True) for v in DIST_THRESHOLDS]
    keys = list(CLASS_NAMES) + ["class_agnostic"]
    accum = {name: {key: [[], [], 0] for key in keys} for name, _, _ in specs}
    sizes = {key: {"gt": [], "pred": []} for key in CLASS_NAMES}
    nearest = {key: [] for key in CLASS_NAMES}
    counts = []
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as out:
        for index, record in enumerate(records):
            pred, scores, labels = arrays(*predict(record["path"]))
            gt = np.asarray([a["bbox"] for a in record["annotations"]], dtype=float).reshape(-1, 4)
            gt[:, 2:] += gt[:, :2]
            gt_labels = np.asarray([a["category_id"] for a in record["annotations"]], dtype=int)
            iou, dist = geometry(pred, gt)
            fixed = scores >= FIXED_CONF
            counts.append({"image": record["relative_path"], "gt": len(gt), "pred": int(fixed.sum())})
            for ci, key in enumerate(keys):
                pi = np.flatnonzero(labels == ci) if ci < 3 else np.arange(len(pred))
                gi = np.flatnonzero(gt_labels == ci) if ci < 3 else np.arange(len(gt))
                if ci < 3:
                    sizes[key]["gt"].append(gt[gi, 2:]-gt[gi, :2])
                    ii = pi[fixed[pi]]
                    sizes[key]["pred"].append(pred[ii, 2:]-pred[ii, :2])
                    if len(ii) and len(gi):
                        nearest[key].extend(dist[np.ix_(ii, gi)].min(axis=1).tolist())
                for name, threshold, distance in specs:
                    q = (dist if distance else iou)[np.ix_(pi, gi)]
                    flags = match(q, threshold, distance)
                    acc = accum[name][key]
                    acc[0].append(scores[pi])
                    acc[1].append(flags)
                    acc[2] += len(gi)
            out.write(json.dumps({"image": record["relative_path"], "gt_boxes_xyxy": gt.tolist(),
                                  "gt_classes": gt_labels.tolist(), "pred_boxes_xyxy": pred.tolist(),
                                  "scores": scores.tolist(), "classes": labels.tolist()})+"\n")
            if index in chosen:
                overlay(record["path"], pred, scores, labels, gt, gt_labels, gallery / f"{index:04d}.png")
            if (index+1) % 30 == 0 or index+1 == len(records):
                print(f"Evaluated {index+1}/{len(records)}", flush=True)
    results = {}
    for name, groups in accum.items():
        rows = {key: summarize(*group) for key, group in groups.items()}
        rows["macro"] = {metric: float(np.mean([rows[k][metric] for k in CLASS_NAMES if rows[k]["gt"]]))
                         if any(rows[k]["gt"] for k in CLASS_NAMES) else None
                         for metric in ("precision", "recall", "f1", "ap")}
        results[name] = rows
    error = np.array([r["pred"]-r["gt"] for r in counts], dtype=float)
    report = {"images": len(records), "minimum_ap_conf": MIN_CONF, "fixed_conf": FIXED_CONF,
              "matching": results,
              "box_sizes": {k: {t: dimensions(v) for t, v in group.items()} for k, group in sizes.items()},
              "nearest_same_class_gt_centre_px": {k: [float(x) for x in np.percentile(v,[10,50,90])] if v else None for k,v in nearest.items()},
              "count_mae": float(np.abs(error).mean()), "count_bias": float(error.mean())}
    (output/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output/"image_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    for name, rows in results.items():
        print(name, "macro", rows["macro"], "class-agnostic", rows["class_agnostic"], flush=True)
    return report
