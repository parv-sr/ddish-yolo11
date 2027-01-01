"""Corrected-GT oracle: clinically excluded signal centres are not targets."""
import random

import numpy as np
import torch

from experiments.experiment_14_full_patches.data import CLASS_NAMES
from experiments.experiment_14_full_patches.run import write_json
from experiments.experiment_16_p3_baseline.report import truth
from experiments.experiment_19_confidence_sweep.common import arguments, setup, pixels, nms, prediction
from experiments.experiment_19_confidence_sweep.run import Sweep, report
from experiments.experiment_21_spatial_attribution.run import load_regions
from experiments.experiment_22_oracle_eligibility.run import (
    POLICIES, GTAudit, audit_train, spatial_context, policies, overlay,
)


def eligible_truth(boxes, labels, context):
    """Drop only GT whose centre belongs to any exclusion region."""
    keep = ~context[0][:, 1]
    return boxes[keep], labels[keep]


def correction_summary(audit):
    """Keep the original classwise counts and all exclusion-reason overlaps."""
    return audit["rule_applied_to_gt_itself"]["reject_any_exclusion"]


@torch.inference_mode()
def evaluate(model, records, root, device, split, gallery=None):
    by_path, geometry_audit = load_regions(root, records)
    audit = GTAudit()
    acc = {name: Sweep() for name in POLICIES}
    chosen = random.Random(42).sample(range(len(records)), 5) if gallery is not None else []
    indices = {idx: i+1 for i, idx in enumerate(chosen)}
    for i, record in enumerate(records):
        regions = by_path[record["relative_path"]]
        original_gt, original_labels = truth(record)
        context = spatial_context(original_gt, regions)
        audit.update(context, original_labels)
        gt, gt_labels = eligible_truth(original_gt, original_labels, context)
        pred = prediction(nms(model(pixels(record, device))["signals"][0]))
        boxes, scores, labels = pred
        keep = policies(spatial_context(boxes, regions), labels, scores >= .25)
        for name, mask in keep.items():
            # All variants see exactly the same corrected GT. Re-match after
            # filtering; never use the GT signal locations to filter predictions.
            acc[name].update((boxes[mask], scores[mask], labels[mask]), gt, gt_labels)
        if i in indices:
            overlay(record, regions, gt, gt_labels, pred, keep, gallery/f"{indices[i]:02d}.png")
        if (i+1)%30 == 0 or i+1 == len(records):
            print(f"{split}: {i+1}/{len(records)}", flush=True)
    original_audit = audit.finish(sorted(geometry_audit))
    correction = correction_summary(original_audit)
    rows = {name: report(a.finish(), dict.fromkeys(CLASS_NAMES, .25)) for name, a in acc.items()}
    baseline = rows["baseline"]
    print(f"{split} GT correction: {correction['all']}", flush=True)
    for name, row in rows.items():
        for cls in CLASS_NAMES:
            if row[cls]["gt"] != correction[cls]["retained"]:
                raise RuntimeError("Corrected GT denominator mismatch")
        if row["totals"]["gt"] != correction["all"]["retained"]:
            raise RuntimeError("Corrected GT total mismatch")
        row["delta_vs_baseline"] = {
            **{k: row["totals"][k]-baseline["totals"][k] for k in ("tp","fp","fn")},
            **{k: row["macro"][k]-baseline["macro"][k]
               for k in ("precision","recall","f1","ap_full_ranking")},
        }
        m, t = row["macro"], row["totals"]
        print(f"{split} {name}: P={100*m['precision']:.2f} R={100*m['recall']:.2f} "
              f"F1={100*m['f1']:.2f} AP3={100*m['ap_full_ranking']:.2f} "
              f"TP={t['tp']} FP={t['fp']} FN={t['fn']}", flush=True)
    return {"region_annotation_geometry": geometry_audit,
            "original_gt_audit": original_audit, "gt_correction": correction,
            "policies": rows, "overlay_images": [records[i]["relative_path"] for i in chosen]}


def main(argv=None):
    args = arguments(__doc__, "runs/experiment_23_corrected_gt_oracle", argv)
    model, splits, device, meta = setup(args)
    training = audit_train(splits["train"], args.dataset_root)
    validation = evaluate(model, splits["valid"], args.dataset_root, device, "Validation")
    args.run_root.mkdir(parents=True, exist_ok=True)
    gallery = args.run_root/"overlays"
    gallery.mkdir()
    test = evaluate(model, splits["test"], args.dataset_root, device, "Test", gallery)
    write_json(args.run_root/"metrics.json", {
        **meta, "experiment": 23, "confidence": .25,
        "evaluation_target": "clinical_exclusion_filtered_signal_gt_v1",
        "gt_rule": "Remove original signal GT only if its centre lies in any annotated exclusion region; retain all other signals, including outside annotated nuclei. No other GT filtering.",
        "oracle": "Original human region annotations only; no signal GT used to keep predictions.",
        "matching": "Same-class confidence-ordered greedy centre <=3px; rematch every variant to identical corrected GT. No ignore regions; standard distance matching can cross a region boundary.",
        "rules": list(POLICIES),
        "two_colour_rule": "Same as Experiment 22: unique nucleus, outside exclusions, at least two objects at confidence >=.25 and both colours; Fusion contributes both.",
        "ap_note": "AP over surviving ranking >=.001; two-colour AP conditional on fixed .25 context gate.",
        "overlay_note": "GT signals and regions panel shows corrected GT; original region polygons retained.",
        "caveat": "Oracle uses human masks at inference; not deployable performance or clinical counting accuracy. Only the confirmed exclusion-centre rule changes GT. Original files and model training unchanged. Test comparisons exploratory.",
        "training_gt_audit": training,
        "training_gt_correction": correction_summary(training),
        "validation": validation, "test": test,
    })
    print(f"Saved {args.run_root/'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
