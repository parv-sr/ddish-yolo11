"""Oracle region-gated signal detection: fixed checkpoint, original ground truth."""
import random
from collections import Counter

import numpy as np
import torch
from PIL import Image, ImageDraw

from experiments.experiment_14_full_patches.data import CLASS_NAMES
from experiments.experiment_14_full_patches.run import write_json
from experiments.experiment_16_p3_baseline.report import truth
from experiments.experiment_19_confidence_sweep.common import arguments, setup, pixels, nms, prediction
from experiments.experiment_19_confidence_sweep.run import Sweep, report
from experiments.experiment_21_spatial_attribution.run import (
    load_regions, contains, Attribution, draw_regions, SIGNAL_COLORS,
)

EXCLUSIONS = (
    "exclude_stromal_cell", "exclude_overlapping_cells",
    "exclude_overlapping_red_signals", "exclude_single_red_signal",
    "exclude_single_black_signal", "exclude_signal_on_periphery",
)
POLICIES = (
    "baseline", "reject_any_exclusion", "inside_nucleus",
    "inside_nucleus_no_exclusion", "unique_nucleus_no_exclusion",
    "unique_nucleus_two_colours",
) + tuple("reject_" + name for name in EXCLUSIONS)


def spatial_context(boxes, regions):
    points = (boxes[:, :2] + boxes[:, 2:]) / 2
    flags = np.zeros((len(points), 3), bool)
    subtypes = {}
    nuclei = []
    for region in regions:
        hit = contains(points, region)
        group = region["group"]
        flags[:, ("nucleus", "exclusion", "cluster").index(group)] |= hit
        subtypes.setdefault(region["name"], np.zeros(len(points), bool))
        subtypes[region["name"]] |= hit
        if group == "nucleus":
            nuclei.append(hit)
    memberships = np.column_stack(nuclei) if nuclei else np.zeros((len(points), 0), bool)
    return flags, subtypes, memberships


def policies(context, labels, support):
    """Use only region membership, predicted classes and fixed-confidence support."""
    flags, subtypes, memberships = context
    nucleus, exclusion, _cluster = flags.T
    unique = memberships.sum(axis=1) == 1
    clean = unique & ~exclusion
    # Ambiguous membership is not assigned to an arbitrary nucleus.
    # Fusion contributes both colours, but a single predicted object is insufficient.
    active = memberships & (clean & support)[:, None]
    black = (active & ((labels == 0) | (labels == 2))[:, None]).any(axis=0)
    pink = (active & ((labels == 1) | (labels == 2))[:, None]).any(axis=0)
    eligible = black & pink & (active.sum(axis=0) >= 2)
    result = {
        "baseline": np.ones(len(labels), bool),
        "reject_any_exclusion": ~exclusion,
        "inside_nucleus": nucleus,
        "inside_nucleus_no_exclusion": nucleus & ~exclusion,
        "unique_nucleus_no_exclusion": clean,
        "unique_nucleus_two_colours": clean & (memberships & eligible[None, :]).any(axis=1),
    }
    for name in EXCLUSIONS:
        result["reject_" + name] = ~subtypes.get(name, np.zeros(len(labels), bool))
    return result


class GTAudit:
    def __init__(self):
        self.groups = {cls: Attribution() for cls in (*CLASS_NAMES, "all")}
        self.retained = {name: Counter() for name in POLICIES}

    def update(self, context, labels):
        flags, subtypes, _ = context
        keep = policies(context, labels, np.ones(len(labels), bool))
        for ci, cls in enumerate(CLASS_NAMES):
            sel = labels == ci
            self.groups[cls].update(flags[sel], {k:v[sel] for k,v in subtypes.items()})
            for name, mask in keep.items():
                self.retained[name][cls] += int((mask & sel).sum())
        self.groups["all"].update(flags, subtypes)

    def finish(self, categories):
        attribution = {cls: a.summarize(categories) for cls,a in self.groups.items()}
        retained = {}
        for name, counts in self.retained.items():
            retained[name] = {}
            for cls in (*CLASS_NAMES, "all"):
                n = sum(counts.values()) if cls == "all" else counts[cls]
                total = attribution[cls]["total"]
                retained[name][cls] = {"gt":total, "retained":n, "removed":total-n,
                    "retained_fraction":n/total if total else None}
        return {"attribution":attribution, "rule_applied_to_gt_itself":retained}


def audit_train(records, root):
    by_path, geometry_audit = load_regions(root, records)
    audit = GTAudit()
    for i,record in enumerate(records):
        gt, labels = truth(record)
        audit.update(spatial_context(gt, by_path[record["relative_path"]]), labels)
        if (i+1)%100 == 0 or i+1 == len(records):
            print(f"Training GT audit: {i+1}/{len(records)}", flush=True)
    return {"region_annotation_geometry":geometry_audit, **audit.finish(sorted(geometry_audit))}


def overlay(record, regions, gt, gt_labels, pred, keep, output):
    boxes, scores, labels = pred
    fixed = scores >= .25
    with Image.open(record["path"]) as src:
        raw = src.convert("RGB").resize((768,768),Image.Resampling.NEAREST)
    settings = [("Original", None, None),
                ("GT signals and regions", gt, gt_labels),
                ("Baseline", boxes[fixed], labels[fixed])]
    for name in ("reject_any_exclusion","inside_nucleus_no_exclusion","unique_nucleus_two_colours"):
        ix = fixed & keep[name]
        settings.append((name,boxes[ix],labels[ix]))
    canvas = Image.new("RGB",(768*3,824*2),"white")
    header = ImageDraw.Draw(canvas)
    for i,(title,bb,cc) in enumerate(settings):
        x,y = (i%3)*768,(i//3)*824
        im = raw.copy()
        if bb is not None:
            draw_regions(im,regions)
            draw = ImageDraw.Draw(im)
            for b,c in zip(bb,cc):
                color = SIGNAL_COLORS[int(c)]
                draw.rectangle(tuple(float(v)*3 for v in b),outline=color,width=2)
                cx,cy = (b[:2]+b[2:])*1.5
                draw.ellipse((cx-2,cy-2,cx+2,cy+2),fill=color)
        canvas.paste(im,(x,y+56))
        header.text((x+8,y+5),title,fill="black")
        header.text((x+8,y+22),"Regions: green nucleus | orange exclusion | purple cluster",fill="black")
        header.text((x+8,y+39),"Signals: cyan HER2 | pink Chr17 | yellow Fusion",fill="black")
    canvas.save(output)


@torch.inference_mode()
def evaluate(model, records, root, device, split, gallery=None):
    by_path, geometry_audit = load_regions(root, records)
    audit = GTAudit()
    acc = {name:Sweep() for name in POLICIES}
    chosen = random.Random(42).sample(range(len(records)),5) if gallery is not None else []
    indices = {idx:i+1 for i,idx in enumerate(chosen)}
    for i,record in enumerate(records):
        regions = by_path[record["relative_path"]]
        gt, gt_labels = truth(record)
        audit.update(spatial_context(gt,regions),gt_labels)
        pred = prediction(nms(model(pixels(record,device))["signals"][0]))
        boxes,scores,labels = pred
        keep = policies(spatial_context(boxes,regions),labels,scores>=.25)
        for name,mask in keep.items():
            # Re-match after each filtering rule; preserve all original GT.
            acc[name].update((boxes[mask],scores[mask],labels[mask]),gt,gt_labels)
        if i in indices:
            overlay(record,regions,gt,gt_labels,pred,keep,gallery/f"{indices[i]:02d}.png")
        if (i+1)%30==0 or i+1==len(records):
            print(f"{split}: {i+1}/{len(records)}",flush=True)
    rows = {name:report(a.finish(),dict.fromkeys(CLASS_NAMES,.25)) for name,a in acc.items()}
    baseline = rows["baseline"]
    for name,row in rows.items():
        row["delta_vs_baseline"] = {
            **{k:row["totals"][k]-baseline["totals"][k] for k in ("tp","fp","fn")},
            **{k:row["macro"][k]-baseline["macro"][k]
               for k in ("precision","recall","f1","ap_full_ranking")},
        }
        m,t = row["macro"],row["totals"]
        print(f"{split} {name}: P={100*m['precision']:.2f} R={100*m['recall']:.2f} "
              f"F1={100*m['f1']:.2f} AP3={100*m['ap_full_ranking']:.2f} "
              f"TP={t['tp']} FP={t['fp']} FN={t['fn']}",flush=True)
    return {"region_annotation_geometry":geometry_audit, **audit.finish(sorted(geometry_audit)),
            "policies":rows,"overlay_images":[records[i]["relative_path"] for i in chosen]}


def main(argv=None):
    args = arguments(__doc__,"runs/experiment_22_oracle_eligibility",argv)
    model,splits,device,meta = setup(args)
    training = audit_train(splits["train"],args.dataset_root)
    validation = evaluate(model,splits["valid"],args.dataset_root,device,"Validation")
    args.run_root.mkdir(parents=True,exist_ok=True)
    gallery = args.run_root/"overlays"
    gallery.mkdir()
    test = evaluate(model,splits["test"],args.dataset_root,device,"Test",gallery)
    write_json(args.run_root/"metrics.json",{**meta,"experiment":22,"confidence":.25,
        "oracle":"ground-truth spatial regions only; never use signal GT to keep predictions",
        "matching":"same-class confidence-ordered centre <=3px; re-match each variant to unchanged original signal GT",
        "rules":list(POLICIES),
        "two_colour_rule":"unique nucleus membership, no exclusion overlap; at least two objects at conf>=.25 and both colours, Fusion contributes both; lower confidence predictions may survive only in a nucleus activated by fixed-confidence support",
        "ap_note":"AP over surviving score ranking >=.001; two-colour rule has a fixed .25 context gate and its AP is conditional on that gate, not a threshold-varying cell decision",
        "gt_audit_note":"Applying rules to GT itself is a compatibility diagnostic, not the detector evaluation; no GT removed from evaluation",
        "caveat":"Oracle uses human region labels at inference. Not deployable performance or a theoretical upper bound on all pipelines. Exclusion polygons may contain annotated signals. No clinical counting validation, doublet merging, cluster estimation, or clinical scoring.",
        "training_gt_audit":training,"validation":validation,"test":test})
    print(f"Saved {args.run_root/'metrics.json'}",flush=True)


if __name__=="__main__":
    main()
