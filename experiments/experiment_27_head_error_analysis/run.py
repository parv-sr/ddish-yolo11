"""Experiment 27: frozen two-head diagnostic, no fine-tuning."""
import argparse
import gc
import importlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from experiments.experiment_14_full_patches.data import CLASS_NAMES
from experiments.experiment_14_full_patches.run import write_json
from experiments.experiment_16_p3_baseline.report import truth
from experiments.experiment_17_agnostic_nms.run import digest
from experiments.experiment_19_confidence_sweep.run import Sweep, report
from experiments.experiment_24_multiclass_segmentation.data import MASK_CLASSES as ORIGINAL_NAMES, mask_class
from src.evaluation.metrics import APAccumulator, pairwise_mask_iou

from .diagnostics import MaskAudit, SignalAudit, GateAudit

ROOTS = {24:"experiment_24_multiclass_segmentation",25:"experiment_25_binary_segmentation",
         26:"experiment_26_structural_segmentation"}
SCHEMAS = {24:"ddish_yolo11l_multiclass_segmentation_v2",25:"ddish_yolo11l_binary_segmentation_v1",
           26:"ddish_yolo11l_structural_segmentation_v1"}
CONF = .25
KEYS = ("precision","recall","f1","ap_full_ranking")


def modules(exp):
    prefix = "experiments."+ROOTS[exp]
    return tuple(importlib.import_module(prefix+"."+n) for n in ("data","model","evaluation"))


def delta_rows(current, baseline):
    return {name:{k:float(row[k]-baseline[name][k]) for k in KEYS}
            for name,row in current.items() if name in (*CLASS_NAMES,"macro")}


def mask_deltas(current,baseline):
    old = {r["class"]:r for r in baseline["classes"]}
    fields = ("precision","recall","f1","ap50","map50_95")
    return {r["class"]:{k:float(r[k]-old[r["class"]][k]) for k in fields}
            for r in current["classes"] if r["class"] in old}


def compare(current,baseline):
    return {"corrected_gt":{k:delta_rows(v,baseline["corrected_gt"][k]) for k,v in current["corrected_gt"].items()},
            "raw_detector_original_gt":delta_rows(current["raw_detector_original_gt"],baseline["raw_detector_original_gt"]),
            "original_clinical_mask_classes":mask_deltas(current["segmentation_valid_vs_excluded"],baseline["segmentation_valid_vs_excluded"])}


def diagnostic_overlay(record, sig, rules, masks, classes, evalmod, out):
    # Preserve standard comparison overlay for the same five test patches as Exp24.
    evalmod.overlay(record,sig,rules,masks,classes,out)


@torch.inference_mode()
def evaluate(model, records, device, split, datamod, evalmod, gallery):
    model.eval()
    names = datamod.MASK_CLASSES
    mask_audit = MaskAudit(names)
    # For all models the same human clinical labels, mapped only on prediction side.
    clinical_audit = MaskAudit(("Nucleus","Excluded"))
    # Original GT reasons as rows, model-specific training classes as columns
    # are also available through per-image class-independent matches below.
    original_cross = np.zeros((len(ORIGINAL_NAMES)+1,len(names)+1),np.int64)
    seg = APAccumulator(names,fixed_conf=CONF)
    clinical = APAccumulator(("Nucleus","Excluded"),fixed_conf=CONF)
    agnostic = APAccumulator(("Any annotated nucleus region",),fixed_conf=CONF)
    sweep = {name:Sweep() for name in evalmod.NAMES}
    raw = Sweep()
    audits = {stage:{target:SignalAudit(CLASS_NAMES) for target in ("original","corrected")}
              for stage in ("unfiltered","predicted_minimum_two_signals","oracle_minimum_two_signals")}
    gate = GateAudit(CLASS_NAMES,names)
    chosen = random.Random(42).sample(range(len(records)),min(5,len(records))) if gallery else []
    indices = {idx:i+1 for i,idx in enumerate(chosen)}
    from .diagnostics import match_any, confusion_dict
    for i,record in enumerate(records):
        pred,sig,rules,masks,classes = evalmod.infer(model,record,device)
        b,s,c = sig
        rules.update(evalmod.oracle_rules(b,s,record["regions"]))
        gt,gl = record["eligible_gt"]
        og,ol = truth(record)
        raw.update(sig,og,ol)
        for name,keep in rules.items():
            sweep[name].update((b[keep],s[keep],c[keep]),gt,gl)
        fixed = s>=CONF
        for stage,targets in audits.items():
            keep = fixed & rules[stage]
            ss = (b[keep],s[keep],c[keep])
            targets["original"].update(ss,og,ol)
            kinds = targets["corrected"].update(ss,gt,gl,original=(og,ol))
            if stage=="unfiltered":
                gate.update(ss[0],ss[2],kinds,{k:v[keep] for k,v in rules.items()},masks,classes)
        gm,gc = datamod.mask_targets(record)
        gm,gc = gm.to(device),gc.to(device)
        orig = torch.tensor([mask_class(r["name"]) for _,_,r in record["mask_instances"]],
                            device=device,dtype=torch.long)
        iou = pairwise_mask_iou(pred.nuclei.masks,gm)
        ps,pc = pred.nuclei.scores,pred.nuclei.classes
        seg.update(ps,pc,gc,iou,track_dice=True)
        clinical.update(ps,(pc!=0).long(),(orig!=0).long(),iou,track_dice=True)
        agnostic.update(ps,torch.zeros_like(pc),torch.zeros_like(gc),iou,track_dice=True)
        selected = ps>=CONF
        q = iou[selected].cpu().numpy()
        sc = ps[selected].cpu().numpy()
        cl = pc[selected].cpu().numpy().astype(int)
        labels = gc.cpu().numpy().astype(int)
        orig_labels = orig.cpu().numpy()
        mask_audit.update(q,sc,cl,labels)
        clinical_audit.update(q,sc,(cl!=0).astype(int),(orig_labels!=0).astype(int))
        pairs = match_any(q,.5,sc)
        used = np.zeros(len(orig_labels),bool)
        for k,j in enumerate(pairs):
            original_cross[orig_labels[j] if j>=0 else -1,cl[k]] += 1
            if j>=0:
                used[j] = True
        for label in orig_labels[~used]:
            original_cross[label,-1] += 1
        if i in indices:
            diagnostic_overlay(record,sig,rules,masks,classes,evalmod,gallery/f"{indices[i]:02d}.png")
        if (i+1)%60==0 or i+1==len(records):
            print(f"{split}: {i+1}/{len(records)}",flush=True)
    thresholds = dict.fromkeys(CLASS_NAMES,CONF)
    rows = {k:report(v.finish(),thresholds) for k,v in sweep.items()}
    original = report(raw.finish(),thresholds)
    sig_audits = {stage:{target:a.finish() for target,a in targets.items()} for stage,targets in audits.items()}
    # Exact reconciliation of the fixed-confidence detector FP taxonomy with standard metrics.
    for stage,targets in sig_audits.items():
        for target,a in targets.items():
            expected = rows[stage] if target=="corrected" else original if stage=="unfiltered" else None
            if expected is not None:
                for c in CLASS_NAMES:
                    if any(a["per_class"][c][k]!=expected[c][k] for k in ("gt","tp","fp","fn")):
                        raise RuntimeError(f"Signal audit mismatch: {split} {stage} {target} {c}")
    return {"corrected_gt":rows,"raw_detector_original_gt":original,
            "segmentation_training_classes":seg.summarize(),
            "segmentation_valid_vs_excluded":clinical.summarize(),
            "segmentation_class_agnostic":agnostic.summarize(),
            "mask_errors_training_labels":mask_audit.finish(),
            "mask_errors_original_clinical_pooled":clinical_audit.finish(),
            "original_mask_gt_rows_predicted_training_class_columns":confusion_dict(original_cross,(*ORIGINAL_NAMES,"unmatched_prediction"),(*names,"missed_gt")),
            "signal_errors":sig_audits,"gate_attribution":gate.finish(),
            "overlay_images":[records[i]["relative_path"] for i in chosen]}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root",type=Path,required=True)
    p.add_argument("--experiments",type=int,nargs="+",choices=tuple(ROOTS),default=[24])
    p.add_argument("--run-root",type=Path,default=Path("runs/experiment_27_head_error_analysis"))
    p.add_argument("--runs-dir",type=Path,default=Path("runs"))
    args = p.parse_args(argv)
    if len(set(args.experiments))!=len(args.experiments):
        p.error("Duplicate experiments")
    # Always use Exp24 as comparison, even if requested a different source.
    args.experiments = [24]+[e for e in args.experiments if e!=24]
    return args


def main(argv=None):
    args = parse(argv)
    if args.run_root.exists() and any(args.run_root.iterdir()):
        raise FileExistsError("Choose a fresh --run-root")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    for exp in args.experiments:
        if not (args.runs_dir/ROOTS[exp]/"best.pt").is_file():
            raise FileNotFoundError(args.runs_dir/ROOTS[exp]/"best.pt")
    device = torch.device("cuda")
    results = {}
    args.run_root.mkdir(parents=True,exist_ok=True)
    for exp in args.experiments:
        datamod,modelmod,evalmod = modules(exp)
        path = args.runs_dir/ROOTS[exp]/"best.pt"
        ckpt = torch.load(path,map_location="cpu",weights_only=True)
        meta = ckpt["protocol"]
        splits,manifest,audit = datamod.prepare(args.dataset_root)
        expected = {"schema":SCHEMAS[exp],"experiment":exp,"manifest":manifest,
                    "mask_classes":list(datamod.MASK_CLASSES),"mask_conf":CONF,"signal_conf":CONF,
                    "nms_iou":.7,"minimum_ap_conf":.001,"max_det":300}
        if any(meta.get(k)!=v for k,v in expected.items()):
            raise ValueError(f"Checkpoint/data protocol mismatch: Exp{exp}")
        if not np.isclose(ckpt["history"][-1][-1],ckpt["best_ap3"],rtol=0,atol=1e-12):
            raise ValueError("Use best.pt, not last.pt")
        info = {"checkpoint":str(path),"sha256":digest(path),"best_epoch":int(ckpt["epoch"]),
                "best_validation_ap3":float(ckpt["best_ap3"]),"mask_classes":list(datamod.MASK_CLASSES)}
        model = modelmod.build_model()
        model.load_state_dict(ckpt["model"],strict=True)
        del ckpt
        training = meta["training"]
        torch.backends.cudnn.benchmark = training["cudnn_benchmark"]
        torch.set_float32_matmul_precision("high" if training["tf32"] else "highest")
        torch.backends.cudnn.allow_tf32 = training["tf32"]
        model.to(device)
        if training["channels_last"]:
            model.to(memory_format=torch.channels_last)
        model.eval()
        gallery = args.run_root/"overlays"/f"exp{exp}"
        gallery.mkdir(parents=True,exist_ok=True)
        print(f"Frozen Exp{exp}, epoch {info['best_epoch']}",flush=True)
        res = {k:evaluate(model,splits[k],device,k,datamod,evalmod,gallery if k=="test" else None)
               for k in ("train","valid","test")}
        entry = {"checkpoint":info,"dataset_audit":audit,"splits":res}
        if exp!=24:
            entry["delta_vs_exp24"] = {k:compare(res[k],results["24"]["splits"][k]) for k in res}
        # Optional check against the original locally saved metrics, no invented baseline values.
        reference = path.parent/"metrics.json"
        if reference.is_file():
            prior = json.loads(reference.read_text(encoding="utf-8"))
            if (prior["protocol"]!=meta or prior["best_epoch"]!=info["best_epoch"]):
                raise ValueError(f"Saved metrics do not correspond to checkpoint Exp{exp}")
            entry["replay_delta_vs_saved_metrics"] = {k:compare(res[k],prior["splits"][k]) for k in res}
        results[str(exp)] = entry
        for split,row in res.items():
            final = row["corrected_gt"]["predicted_minimum_two_signals"]
            print(f"Exp{exp} {split}: final minimum-two rule",flush=True)
            for name in (*CLASS_NAMES,"macro"):
                m = final[name]
                print(f"  {name}: P={100*m['precision']:.2f} R={100*m['recall']:.2f} "
                      f"F1={100*m['f1']:.2f} AP3={100*m['ap_full_ranking']:.2f}",flush=True)
            print("  Fusion raw original GT:",row["signal_errors"]["unfiltered"]["original"]["per_class"]["Fusion"]["errors"],flush=True)
            print("  Mask localization:",row["mask_errors_training_labels"]["class_agnostic_localization"],flush=True)
        write_json(args.run_root/"metrics.json",{"experiment":27,"baseline":24,"complete":len(results)==len(args.experiments),
            "requested_experiments":args.experiments,"confidence":CONF,
            "mask_matching":"confidence descending, one-to-one max pixel IoU >=.5, class ignored for confusion; separate class-aware FP taxonomy; .1 <= IoU < .5 partial localization",
            "signal_matching":"Exp20: TP nearest unused same class <=3px, DUP same class already matched, CLASS_FP other class <=3px, BG_FP nearest >5px, AMBIG otherwise",
            "gate_attribution":"trace original corrected-GT raw TP/FP identities at .25, not rematched counts; exclusion class counts nonexclusive",
            "limitations":"Fixed thresholds, post-NMS only; background means far from annotated signal, not necessarily biological background; unmatched masks may reflect annotation omissions. No clinical counting validation, no test tuning, no gradient interference measurement.",
            "models":results})
        del model,splits
        gc.collect()
        torch.cuda.empty_cache()
    print(f"Saved {args.run_root/'metrics.json'}",flush=True)


if __name__=="__main__":
    main()
