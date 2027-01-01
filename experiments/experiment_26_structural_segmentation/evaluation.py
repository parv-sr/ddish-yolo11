"""Evaluate clinically eligible signals using predicted masks, and human-mask reference."""
import random

import numpy as np
import torch
from PIL import Image, ImageDraw

from experiments.experiment_14_full_patches.data import CLASS_NAMES
from experiments.experiment_16_p3_baseline.report import truth, Centre3AP
from experiments.experiment_19_confidence_sweep.common import pixels
from experiments.experiment_19_confidence_sweep.run import Sweep, report
from experiments.experiment_14_full_patches.diagnostics_core import arrays
from experiments.experiment_21_spatial_attribution.run import draw_regions, SIGNAL_COLORS
from experiments.experiment_22_oracle_eligibility.run import spatial_context
from src.inference.postprocess import decode_batch
from src.evaluation.metrics import APAccumulator, pairwise_mask_iou
from .data import MASK_CLASSES, mask_targets, original_clinical_mask_labels

SIGNAL_CONF = .25
MASK_CONF = .25
NAMES = ("unfiltered", "predicted_exclusion", "predicted_combined", "predicted_minimum_two_signals",
         "oracle_exclusion", "oracle_combined", "oracle_minimum_two_signals")


def minimum_two(clean, memberships, scores):
    """Exactly one valid nucleus per signal; >=2 objects, any colour incl. Fusion."""
    unique = clean & (memberships.sum(axis=1)==1)
    support = memberships & (unique & (scores>=SIGNAL_CONF))[:,None]
    eligible = support.sum(axis=0)>=2
    return unique & (memberships & eligible[None,:]).any(axis=1)


def predicted_context(boxes, masks, classes):
    points = np.floor((boxes[:,:2]+boxes[:,2:])/2).astype(int)
    hit = np.zeros((len(boxes), len(masks)),bool)
    valid = ((points>=0)&(points<256)).all(axis=1)
    hit[valid] = masks[:,points[valid,1],points[valid,0]].T
    memberships = hit[:,classes==0]
    excluded = hit[:,classes!=0].any(axis=1)
    return memberships, excluded


def prediction_rules(boxes, scores, masks, classes):
    members, excluded = predicted_context(boxes,masks,classes)
    clean = members.any(axis=1) & ~excluded
    return {"unfiltered":np.ones(len(boxes),bool), "predicted_exclusion":~excluded,
            "predicted_combined":clean, "predicted_minimum_two_signals":minimum_two(clean,members,scores)}


def oracle_rules(boxes,scores,regions):
    flags, _, members = spatial_context(boxes,regions)
    clean = flags[:,0] & ~flags[:,1]
    return {"oracle_exclusion":~flags[:,1], "oracle_combined":clean,
            "oracle_minimum_two_signals":minimum_two(clean,members,scores)}


def infer(model, record, device):
    pred = decode_batch(model(pixels(record,device)), (256,256), conf=.001,
                        nms_iou=.7,max_det=300,signal_nc=3,nucleus_nc=4)[0]
    sig = arrays(pred.signals.boxes.cpu().numpy(),pred.signals.scores.cpu().numpy(),
                 pred.signals.classes.cpu().numpy())
    masks = pred.nuclei.masks.cpu().numpy().astype(bool)
    classes = pred.nuclei.classes.cpu().numpy()
    keep = pred.nuclei.scores.cpu().numpy()>=MASK_CONF
    rules = prediction_rules(sig[0],sig[1],masks[keep],classes[keep])
    return pred,sig,rules,masks[keep],classes[keep]


@torch.inference_mode()
def validation(model,records,device):
    model.eval()
    accum = {k:Centre3AP() for k in ("unfiltered","predicted_exclusion","predicted_combined")}
    for record in records:
        _, (b,s,c), rules, _, _ = infer(model,record,device)
        gt,labels = record["eligible_gt"]
        for name,a in accum.items():
            keep = rules[name]
            a.update(b[keep],s[keep],c[keep],gt,labels)
    return {name:a.summarize() for name,a in accum.items()}


MASK_COLORS = ("#36bc65","#ffae00","#ef4444","#a879ec")


def draw_predicted_regions(image,masks,classes):
    for mask,cls in zip(masks,classes,strict=True):
        pad = np.pad(mask,1)
        interior = pad[:-2,1:-1]&pad[2:,1:-1]&pad[1:-1,:-2]&pad[1:-1,2:]
        edge = Image.fromarray(((mask&~interior)*255).astype(np.uint8)).resize(image.size,Image.Resampling.NEAREST)
        image.paste(MASK_COLORS[int(cls)],(0,0),edge)


def overlay(record,sig,rules,masks,classes,path):
    b,s,c = sig
    gt,gl = record["eligible_gt"]
    with Image.open(record["path"]) as src:
        original = src.convert("RGB").resize((768,768),Image.Resampling.NEAREST)
    panels = [("Original",None,None,None),("Corrected GT and original regions",gt,gl,"gt")]
    for name in ("unfiltered","predicted_exclusion","predicted_combined","predicted_minimum_two_signals"):
        keep = (s>=SIGNAL_CONF)&rules[name]
        panels.append((name,b[keep],c[keep],"pred"))
    canvas = Image.new("RGB",(2304,1680),"white")
    title = ImageDraw.Draw(canvas)
    for i,(name,bb,cc,kind) in enumerate(panels):
        x,y = (i%3)*768,(i//3)*840
        im = original.copy()
        if kind=="gt":
            draw_regions(im,record["regions"])
        elif kind=="pred":
            draw_predicted_regions(im,masks,classes)
        if bb is not None:
            d = ImageDraw.Draw(im)
            for box,cls in zip(bb,cc):
                color = SIGNAL_COLORS[int(cls)]
                d.rectangle(tuple(float(v)*3 for v in box),outline=color,width=2)
                cx,cy = (box[:2]+box[2:])*1.5
                d.ellipse((cx-2,cy-2,cx+2,cy+2),fill=color)
        canvas.paste(im,(x,y+72))
        title.text((x+8,y+5),name,fill="black")
        title.text((x+8,y+23),"Cyan HER2 | pink Chr17 | yellow Fusion",fill="black")
        legend = ("GT masks: green valid; orange excluded" if kind=="gt" else
                  "Pred masks: green candidate; orange stromal; red overlap; purple periphery")
        if kind is not None:
            title.text((x+8,y+41),legend,fill="black")
    canvas.save(path)


@torch.inference_mode()
def evaluate(model,records,device,split,gallery=None):
    model.eval()
    acc = {name:Sweep() for name in NAMES}
    raw_original = Sweep()
    seg = APAccumulator(MASK_CLASSES,fixed_conf=MASK_CONF)
    structural = APAccumulator(("Candidate nucleus","Structural exclusion"),fixed_conf=MASK_CONF)
    clinical = APAccumulator(("Nucleus","Excluded"),fixed_conf=MASK_CONF)
    chosen = random.Random(42).sample(range(len(records)),5) if gallery is not None else []
    indices = {idx:i+1 for i,idx in enumerate(chosen)}
    for i,r in enumerate(records):
        pred,sig,rules,masks,classes = infer(model,r,device)
        b,s,c = sig
        rules.update(oracle_rules(b,s,r["regions"]))
        gt,gl = r["eligible_gt"]
        for name,keep in rules.items():
            acc[name].update((b[keep],s[keep],c[keep]),gt,gl)
        og,ol = truth(r)
        raw_original.update(sig,og,ol)
        gm,gc = mask_targets(r)
        gm,gc = gm.to(device),gc.to(device)
        iou = pairwise_mask_iou(pred.nuclei.masks,gm)
        seg.update(pred.nuclei.scores,pred.nuclei.classes,gc,iou,track_dice=True)
        pooled_pred = (pred.nuclei.classes!=0).long()
        structural.update(pred.nuclei.scores,pooled_pred,(gc!=0).long(),iou,track_dice=True)
        # Apples-to-apples mask-stage diagnostic on the original clinical labels.
        # Candidate masks are treated as valid here, before the signal rules.
        clinical.update(pred.nuclei.scores,pooled_pred,original_clinical_mask_labels(r).to(device),iou,track_dice=True)
        if i in indices:
            overlay(r,sig,rules,masks,classes,gallery/f"{indices[i]:02d}.png")
        if (i+1)%60==0 or i+1==len(records):
            print(f"Final {split}: {i+1}/{len(records)}",flush=True)
    thresholds = dict.fromkeys(CLASS_NAMES,SIGNAL_CONF)
    rows = {name:report(a.finish(),thresholds) for name,a in acc.items()}
    for name,row in rows.items():
        print(f"{split} {name}: AP3={row['macro']['ap_full_ranking']:.4f} F1={row['macro']['f1']:.4f}",flush=True)
    original = report(raw_original.finish(),thresholds)
    for label,row in (("final minimum two signals",rows["predicted_minimum_two_signals"]),
                      ("raw detector original GT",original)):
        print(f"{split} {label} per-class detection (percent):",flush=True)
        for name in CLASS_NAMES:
            m = row[name]
            print(f"  {name}: P={100*m['precision']:.2f} R={100*m['recall']:.2f} "
                  f"F1={100*m['f1']:.2f} AP@3px={100*m['ap_full_ranking']:.2f}",flush=True)
    return {"corrected_gt":rows,"raw_detector_original_gt":original,
            "segmentation_four_class":seg.summarize(),
            "segmentation_candidate_vs_structural_exclusion":structural.summarize(),
            "segmentation_valid_vs_excluded":clinical.summarize(),
            "overlay_images":[records[i]["relative_path"] for i in chosen]}
