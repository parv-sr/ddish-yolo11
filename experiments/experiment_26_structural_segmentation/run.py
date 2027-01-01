"""Experiment 26: joint structural segmentation and three-class signal detection."""
import argparse
import csv
import math
import time
from pathlib import Path
from itertools import islice

import torch

from experiments.experiment_14_full_patches.run import epoch, write_json
from experiments.fivefold.run import seed_all, atomic_checkpoint
from src.losses import DDishLoss
from src.early_stopping import EarlyStopping
from .data import prepare, loader, MASK_CLASSES
from .model import build_model
from .evaluation import validation, evaluate, MASK_CONF, SIGNAL_CONF


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root",type=Path,required=True)
    p.add_argument("--run-root",type=Path,default=Path("runs/experiment_26_structural_segmentation"))
    p.add_argument("--reference-manifest",type=Path)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--epochs",type=int,default=200)
    p.add_argument("--patience",type=int,default=30)
    p.add_argument("--min-delta",type=float,default=.001)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--precision",choices=("fp32","fp16","bf16"),default="bf16")
    for name in ("fused-adamw","cudnn-benchmark","tf32","channels-last","smoke-only","resume","skip-eval"):
        p.add_argument("--"+name,action="store_true")
    a = p.parse_args(argv)
    if min(a.batch_size,a.epochs,a.patience)<1 or a.workers<0 or not math.isfinite(a.lr) or a.lr<=0 or not math.isfinite(a.min_delta) or a.min_delta<0 or (a.resume and a.smoke_only):
        p.error("Invalid training options")
    return a


def publish_history(folder,rows):
    path = folder/"history.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("epoch","lr","train_joint_loss","val_joint_loss","seconds","peak_allocated_gib",
                    "peak_reserved_gib","train_seg_loss","train_det_loss","val_seg_loss","val_det_loss",
                    "val_raw_ap3","val_exclusion_ap3","val_combined_ap3"))
        w.writerows(rows)
    tmp.replace(path)


def main(argv=None):
    args = parse_args(argv)
    folder = args.run_root
    best,last = folder/"best.pt",folder/"last.pt"
    metrics = folder/"metrics.json"
    if args.resume:
        if not best.is_file() or not last.is_file():
            raise FileNotFoundError("Resume requires best.pt and last.pt")
    elif not args.smoke_only and folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Choose a fresh run root or --resume")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    if args.precision=="bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = args.cudnn_benchmark
    if args.tf32:
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
    seed_all(42)
    splits,manifest,audit = prepare(args.dataset_root,args.reference_manifest)
    meta = {"schema":"ddish_yolo11l_structural_segmentation_v1","experiment":26,
            "manifest":manifest,"dataset_audit":audit,"mask_classes":list(MASK_CLASSES),
            "init_source":"official_yolo11l_seg_and_detect_pretrained",
            "mask_classifier_init":"all four rows freshly initialized; no previous D-DISH checkpoint",
            "mask_training_policy":"Nucleus, single red, single black and overlapping red mapped to Candidate nucleus; stromal, overlapping cells and periphery retain individual classes; original masks and reasons preserved",
            "checkpoint_selection":"maximum validation predicted_combined corrected GT AP@3px",
            "signal_training_gt":"original signal boxes including excluded nuclei; incomplete visual annotations",
            "evaluation_gt":"clinical_exclusion_filtered_signal_gt_v1 (Experiment 23)",
            "joint_loss_weights":{"segmentation":1.,"detection":1.},
            "augmentation":"paired_d4","seed":42,"mask_conf":MASK_CONF,"signal_conf":SIGNAL_CONF,
            "nms_iou":.7,"minimum_ap_conf":.001,"max_det":300,
            "training":{k:getattr(args,k) for k in ("batch_size","workers","epochs","patience","min_delta","lr","precision",
                       "fused_adamw","cudnn_benchmark","tf32","channels_last")}}
    model = build_model().to(device)
    print("Fresh fine-tuning from official YOLO11l pretrained weights", flush=True)
    if args.channels_last:
        model.to(memory_format=torch.channels_last)
    criterion = DDishLoss(model)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr,
                    weight_decay=1e-4,fused=True if args.fused_adamw else None)
    scaler = torch.amp.GradScaler("cuda",enabled=args.precision=="fp16",init_scale=1024.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=args.lr*.1)
    train = loader(splits["train"],args,shuffle=True)
    val = loader(splits["valid"],args,shuffle=False)
    if args.smoke_only:
        loss = epoch(model,criterion,islice(train,1),device,args,optimizer,scaler)
        for head in (model.nucleus_head,model.signal_head):
            grads = [p.grad for p in head.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all().item() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads):
                raise RuntimeError("Joint head lacks finite nonzero gradients")
        vloss = epoch(model,criterion,islice(val,1),device,args)
        sample = next(r for r in splits["valid"] if len(r["eligible_gt"][0]))
        scores = validation(model,[sample],device)
        print(f"Smoke passed train={loss} val={vloss} AP3={scores} | GPU {torch.cuda.max_memory_allocated()/2**30:.2f} GiB",flush=True)
        return
    stopper = EarlyStopping(args.patience,args.min_delta)
    start,best_score,rows = 1,-math.inf,[]
    if args.resume:
        saved = torch.load(last,map_location="cpu",weights_only=True)
        if saved["protocol"]!=meta:
            raise ValueError("Resume protocol mismatch")
        if torch.load(best,map_location="cpu",weights_only=True)["protocol"]!=meta:
            raise ValueError("Best checkpoint protocol mismatch")
        if metrics.is_file():
            print(f"Already evaluated: {metrics}",flush=True)
            return
        model.load_state_dict(saved["model"],strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        scheduler.load_state_dict(saved["scheduler"])
        start = saved["epoch"]+1
        stopper.best,stopper.bad_epochs = saved["best_val"],saved["bad_epochs"]
        best_score,rows = saved["best_ap3"],saved["history"]
        if [r[0] for r in rows]!=list(range(1,start)):
            raise ValueError("Checkpoint history mismatch")
        del saved
    folder.mkdir(parents=True,exist_ok=True)
    publish_history(folder,rows)
    for n in range(start,args.epochs+1):
        if stopper.bad_epochs>=stopper.patience:
            break
        began = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        rate = optimizer.param_groups[0]["lr"]
        tl,ts,td = epoch(model,criterion,train,device,args,optimizer,scaler)
        vl,vs,vd = epoch(model,criterion,val,device,args)
        scheduler.step()
        ap = validation(model,splits["valid"],device)
        score = ap["predicted_combined"]
        _,stop = stopper.step(-score)
        improved = score>best_score
        if improved:
            best_score = score
        seconds = time.perf_counter()-began
        allocated,reserved = torch.cuda.max_memory_allocated()/2**30,torch.cuda.max_memory_reserved()/2**30
        rows.append([n,rate,tl,vl,seconds,allocated,reserved,ts,td,vs,vd,
                     ap["unfiltered"],ap["predicted_exclusion"],score])
        state = {"protocol":meta,"epoch":n,"model":model.state_dict(),"optimizer":optimizer.state_dict(),
                 "scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),"history":rows,
                 "best_ap3":best_score,"best_val":stopper.best,"bad_epochs":stopper.bad_epochs}
        if improved:
            atomic_checkpoint(state,best)
        atomic_checkpoint(state,last)
        publish_history(folder,rows)
        print(f"Epoch {n:03d}/{args.epochs} | train={tl:.4f} val={vl:.4f} | seg={ts:.3f}/{vs:.3f} "
              f"det={td:.3f}/{vd:.3f} | val combined AP@3px={score:.4f} best={best_score:.4f} "
              f"raw={ap['unfiltered']:.4f} exclusion={ap['predicted_exclusion']:.4f} "
              f"| GPU {allocated:.2f}/{reserved:.2f} GiB | {seconds:.1f}s | "
              f"{'NEW BEST' if improved else f'stale {stopper.bad_epochs}/{stopper.patience}'}",flush=True)
        if stop:
            print("Early stopping",flush=True)
            break
    if args.skip_eval:
        return
    saved = torch.load(best,map_location="cpu",weights_only=True)
    model.load_state_dict(saved["model"],strict=True)
    best_epoch,best_ap3 = saved["epoch"],saved["best_ap3"]
    del saved
    gallery = folder/"overlays"
    gallery.mkdir(exist_ok=True)
    results = {split:evaluate(model,splits[split],device,split,gallery if split=="test" else None)
               for split in ("train","valid","test")}
    write_json(metrics,{"protocol":meta,"best_epoch":best_epoch,"best_validation_ap3":best_ap3,
        "minimum_two_signals":"Unique candidate nucleus, not inside predicted structural exclusion, >=2 predicted objects at confidence .25 regardless of colour; Fusion is one object. AP conditional on fixed mask/support confidence.",
        "overlapping_red_signals":"No explicit overlap rejection yet; overlapping boxes cannot establish biological overlap. Original clinical GT continues to exclude these regions.",
        "segmentation_valid_vs_excluded":"Original clinical mask labels, treating candidate predictions as valid before signal rules, directly comparable to Exp24 mask-stage metric. Not a final nucleus eligibility metric.",
        "segmentation_candidate_vs_structural_exclusion":"Metrics against remapped four-class objective pooled to candidate vs structural exclusion; different target from Exp24.",
        "mask_conflict":"Any predicted exclusion mask at confidence >=.25 overrides valid mask membership.",
        "oracle":"Original human region masks and all six exclusion reasons; same trained detector; unchanged from Exp24 and not deployable.",
        "caveat":"Fresh joint fine-tuning from official pretrained weights; same protocol as Experiment 24 except structural mask label mapping and four classifier outputs. No explicit overlapping-red rule yet; clinical evaluation target unchanged. Single seed; not a clinical validation. No clinical counting validation, cluster estimation, or doublet merging. Test exploratory.",
        "splits":results})
    print(f"Saved {metrics}",flush=True)


if __name__=="__main__":
    main()
