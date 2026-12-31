"""Read-only Experiment 18 checkpoint and inference helpers."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.experiment_14_full_patches.data import CLASS_NAMES, load_partition
from experiments.experiment_14_full_patches.model import build_model
from experiments.experiment_14_full_patches.diagnostics_core import arrays
from experiments.experiment_17_agnostic_nms.run import digest
from src.inference.postprocess import non_max_suppression, EVAL_NMS_MAX_TIME_IMG


def arguments(description, run_root, argv=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("runs/experiment_18_pathologist_ap3/best.pt"))
    p.add_argument("--run-root", type=Path, default=Path(run_root))
    return p.parse_args(argv)


def setup(args):
    if args.run_root.exists() and any(args.run_root.iterdir()):
        raise FileExistsError("Output directory not empty; choose a new --run-root")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    splits, manifest = load_partition(args.dataset_root, pathologist_only=True)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    protocol = ckpt["protocol"]
    expected = {"schema": "ddish_yolo11l_p3_pathologist_ap3_baseline_v2",
                "checkpoint_selection": "max_validation_signal_ap3",
                "model": "yolo11l_p3_attention", "nms_iou": .7,
                "fixed_prf1_conf": .25, "minimum_ap_conf": .001, "max_det": 300}
    if any(protocol.get(k) != v for k, v in expected.items()) or protocol["manifest"] != manifest:
        raise ValueError("Expected Experiment 18 AP3 checkpoint and identical dataset")
    if not np.isclose(ckpt["history"][-1][-1], ckpt["best_ap3"], rtol=0, atol=1e-12):
        raise ValueError("Use Experiment 18 best.pt")
    device = torch.device("cuda")
    model = build_model().to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    meta = {"best_epoch": int(ckpt["epoch"]), "best_validation_ap3": ckpt["best_ap3"],
            "checkpoint_sha256": digest(args.weights), "source_sha256_by_subject": manifest["source_sha256_by_subject"],
            "subjects": {k: manifest[k]["subjects"] for k in ("valid", "test")},
            "images": {k: len(splits[k]) for k in ("valid", "test")},
            "classes": list(CLASS_NAMES), "nms": "class-aware", "nms_iou": .7,
            "minimum_ap_conf": .001, "max_det": 300, "seed": 42}
    print(f"Frozen Experiment 18 epoch {meta['best_epoch']}", flush=True)
    del ckpt
    return model, splits, device, meta


def pixels(record, device):
    with Image.open(record["path"]) as image:
        x = torch.from_numpy(np.array(image.convert("RGB"), copy=True))
    return x.permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)


def nms(decoded):
    return non_max_suppression(decoded.clone(), conf_thres=.001, iou_thres=.7,
                               nc=3, max_det=300, agnostic=False,
                               max_time_img=EVAL_NMS_MAX_TIME_IMG)[0]


def prediction(rows):
    return arrays(rows[:, :4].cpu().numpy(), rows[:, 4].cpu().numpy(),
                  rows[:, 5].long().cpu().numpy())
