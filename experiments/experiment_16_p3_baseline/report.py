"""Signal-AP checkpoint selection and one consolidated joint evaluation."""
import random

import numpy as np
import torch
from PIL import Image

from experiments.experiment_14_full_patches.data import CLASS_NAMES
from experiments.experiment_14_full_patches.dataset import loader
from experiments.experiment_14_full_patches.diagnostics_core import (
    arrays, geometry, match, summarize, overlay, IOU_THRESHOLDS, DIST_THRESHOLDS,
)
from src.evaluation.metrics import APAccumulator, pairwise_box_iou, pairwise_mask_iou
from src.inference.postprocess import decode_batch, non_max_suppression, EVAL_NMS_MAX_TIME_IMG


def truth(record):
    boxes = np.asarray([a["bbox"] for a in record["annotations"]], dtype=float).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    labels = np.asarray([a["category_id"] for a in record["annotations"]], dtype=int)
    return boxes, labels


def update_signal(acc, pred, scores, labels, gt, gt_labels):
    # Same tensor IoU implementation as the legacy baseline.
    b, g = torch.from_numpy(pred).float(), torch.from_numpy(gt).float()
    acc.update(torch.from_numpy(scores).float(), torch.from_numpy(labels),
               torch.from_numpy(gt_labels), pairwise_box_iou(b, g))


@torch.inference_mode()
def validation_map(model, records, device):
    """Preserve the Experiment 16 selection metric."""
    return _validation_signals(model, records, device, centre=False)[0]


def validation_signal_metrics(model, records, device):
    """Compute mAP and class-aware macro AP@3px from the same forward/NMS pass."""
    return _validation_signals(model, records, device, centre=True)


class Centre3AP:
    def __init__(self):
        self.buckets = [[[], [], 0] for _ in CLASS_NAMES]

    def update(self, pred, scores, labels, gt, gt_labels):
        _, dist = geometry(pred, gt)
        for ci, bucket in enumerate(self.buckets):
            pi = np.flatnonzero(labels == ci)
            gi = np.flatnonzero(gt_labels == ci)
            bucket[0].append(scores[pi])
            bucket[1].append(match(dist[np.ix_(pi, gi)], 3., True))
            bucket[2] += len(gi)

    def summarize(self):
        ap = [summarize(*b)["ap"] for b in self.buckets if b[2]]
        if not ap or not np.isfinite(ap).all():
            raise RuntimeError("Validation signal AP@3px is not finite")
        return float(np.mean(ap))


@torch.inference_mode()
def _validation_signals(model, records, device, *, centre):
    """Evaluate only the signal head on unaugmented validation images."""
    model.eval()
    acc = APAccumulator(CLASS_NAMES, fixed_conf=.25)
    centre_acc = Centre3AP() if centre else None
    for record in records:
        with Image.open(record["path"]) as image:
            x = torch.from_numpy(np.array(image.convert("RGB"), copy=True))
        x = x.permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        decoded = model(x)["signals"][0]
        rows = non_max_suppression(decoded, conf_thres=.001, iou_thres=.7,
                                   nc=len(CLASS_NAMES), max_det=300,
                                   agnostic=False, max_time_img=EVAL_NMS_MAX_TIME_IMG)[0]
        pred, scores, labels = arrays(rows[:, :4].cpu().numpy(),
                                      rows[:, 4].cpu().numpy(),
                                      rows[:, 5].long().cpu().numpy())
        gt, gt_labels = truth(record)
        update_signal(acc, pred, scores, labels, gt, gt_labels)
        if centre_acc is not None:
            centre_acc.update(pred, scores, labels, gt, gt_labels)
    score = acc.summarize()["macro"]["map50_95"]
    if score is None or not np.isfinite(score):
        raise RuntimeError("Validation signal mAP50-95 is not finite")
    return float(score), centre_acc.summarize() if centre_acc is not None else None


class CentreAndIoUMetrics:
    """Reuse the established confidence-ordered one-to-one matching."""
    def __init__(self):
        self.specs = [(f"iou_{v:g}", v, False) for v in IOU_THRESHOLDS]
        self.specs += [(f"centre_{v:g}px", v, True) for v in DIST_THRESHOLDS]
        self.keys = list(CLASS_NAMES) + ["class_agnostic"]
        self.acc = {name: {key: [[], [], 0] for key in self.keys}
                    for name, _, _ in self.specs}

    def update(self, pred, scores, labels, gt, gt_labels):
        iou, dist = geometry(pred, gt)
        for ci, key in enumerate(self.keys):
            pi = np.flatnonzero(labels == ci) if ci < len(CLASS_NAMES) else np.arange(len(pred))
            gi = np.flatnonzero(gt_labels == ci) if ci < len(CLASS_NAMES) else np.arange(len(gt))
            for name, threshold, distance in self.specs:
                q = (dist if distance else iou)[np.ix_(pi, gi)]
                bucket = self.acc[name][key]
                bucket[0].append(scores[pi])
                bucket[1].append(match(q, threshold, distance))
                bucket[2] += len(gi)

    def summarize(self):
        result = {}
        for name, groups in self.acc.items():
            rows = {key: summarize(*group) for key, group in groups.items()}
            evaluable = [rows[k] for k in CLASS_NAMES if rows[k]["gt"]]
            rows["macro"] = {metric: float(np.mean([r[metric] for r in evaluable]))
                             if evaluable else None
                             for metric in ("precision", "recall", "f1", "ap")}
            result[name] = rows
        return result


@torch.inference_mode()
def evaluate_splits(model, splits, protocol, checkpoint, args, device, folder):
    model.eval()
    args.eval_batch_size = 1
    manifest = protocol["manifest"]
    report = {
        "model": protocol["model"], "dataset": manifest["dataset"], "seed": 42,
        "source_sha256_by_subject": manifest["source_sha256_by_subject"],
        "checkpoint_selection": protocol["checkpoint_selection"],
        "best_epoch": checkpoint["epoch"], "best_validation_map50_95": checkpoint["best_map"],
        "minimum_ap_conf": .001, "fixed_conf": .25, "max_det": 300,
        "nms": "class-aware", "nms_iou": .7,
        "classes": list(CLASS_NAMES), "splits": {},
    }
    if "best_ap3" in checkpoint:
        report.pop("best_validation_map50_95")
        report["best_validation_ap3"] = checkpoint["best_ap3"]
        report["validation_map50_95_at_selected_epoch"] = checkpoint["best_map"]
    gallery = folder / "overlays"
    gallery.mkdir(exist_ok=True)
    indices = random.Random(42).sample(range(len(splits["test"])), 5)
    chosen = {index: number for number, index in enumerate(indices, 1)}
    report["overlay_images"] = [splits["test"][i]["relative_path"] for i in indices]
    for split in ("train", "valid", "test"):
        records = splits[split]
        signal = APAccumulator(CLASS_NAMES, fixed_conf=.25)
        nucleus = APAccumulator(("Nucleus",), fixed_conf=.25)
        matching = CentreAndIoUMetrics()
        batches = loader(records, args, shuffle=False)
        for index, (record, batch) in enumerate(zip(records, batches, strict=True)):
            pixels = batch["images"].to(device, non_blocking=True)
            output = decode_batch(model(pixels), (256, 256), conf=.001,
                                  nms_iou=.7, max_det=300, signal_nc=len(CLASS_NAMES))[0]
            target = batch["targets"][0]
            pred, scores, labels = arrays(output.signals.boxes.cpu().numpy(),
                                          output.signals.scores.cpu().numpy(),
                                          output.signals.classes.cpu().numpy())
            gt, gt_labels = truth(record)
            update_signal(signal, pred, scores, labels, gt, gt_labels)
            matching.update(pred, scores, labels, gt, gt_labels)
            masks = target["nucleus_masks"].to(device)
            nucleus.update(output.nuclei.scores, output.nuclei.classes,
                           torch.zeros(len(masks), dtype=torch.long, device=device),
                           pairwise_mask_iou(output.nuclei.masks, masks), track_dice=True)
            if split == "test" and index in chosen:
                overlay(record["path"], pred, scores, labels, gt, gt_labels,
                        gallery / f"{chosen[index]:02d}.png")
            if (index + 1) % 60 == 0 or index + 1 == len(records):
                print(f"Final {split}: {index+1}/{len(records)}", flush=True)
        signal_result, nucleus_result = signal.summarize(), nucleus.summarize()
        for result in (signal_result, nucleus_result):
            for row in result["classes"]:
                row["ap50_95"] = row["map50_95"]
        nucleus_result.pop("matched_instance_count", None)
        report["splits"][split] = {
            "subjects": manifest[split]["subjects"], "images": len(records),
            "signal_detection": signal_result, "nucleus_segmentation": nucleus_result,
            "matching": matching.summarize(),
        }
        print(f"{split}: signal mAP50-95={signal_result['macro']['map50_95']:.4f}", flush=True)
    return report
