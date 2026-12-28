"""Experiment zero: evaluate existing joint P3 YOLO signal head on reverse-site splits."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from src.inference.postprocess import non_max_suppression
from .data import load_partition
from .model import build_model
from experiments.experiment_14_full_patches.diagnostics_core import diagnose, CLASS_NAMES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("runs/experiment_15_reverse_site/503776_SNG/best.pt"))
    p.add_argument("--output-root", type=Path, default=Path("runs/reverse_site_diagnostics/yolo11l_p3_attention"))
    p.add_argument("--splits", nargs="+", choices=("train","valid","test"), default=["train","valid","test"])
    p.add_argument("--visualize", type=int, default=12)
    args = p.parse_args()
    splits, manifest = load_partition(args.dataset_root)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    if checkpoint["protocol"]["manifest"] != manifest or manifest["classes"] != list(CLASS_NAMES):
        raise ValueError("Checkpoint provenance mismatch")
    device = torch.device("cuda")
    model = build_model().to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    @torch.inference_mode()
    def predict(path):
        with Image.open(path) as image:
            x = torch.from_numpy(np.array(image.convert("RGB"), copy=True)).permute(2,0,1).float().div(255).unsqueeze(0).to(device)
        outputs = model(x)["signals"]
        rows = non_max_suppression(outputs[0], conf_thres=.001, iou_thres=.7,
                                   nc=len(CLASS_NAMES), max_det=300, agnostic=False, max_time_img=20.)[0]
        return rows[:, :4].cpu().numpy(), rows[:, 4].cpu().numpy(), rows[:, 5].long().cpu().numpy()

    for split in args.splits:
        print("SPLIT:", split, flush=True)
        report = diagnose(splits[split], predict, args.output_root/split, args.visualize)
        report.update(model="yolo11l_p3_attention", eval_split=split, dataset=manifest["dataset"],
                      source_sha256_by_subject=manifest["source_sha256_by_subject"])
        (args.output_root/split/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
