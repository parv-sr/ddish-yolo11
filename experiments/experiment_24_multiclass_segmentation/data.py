"""Seven original polygon classes; retain all original signal training boxes."""
import json
from collections import Counter

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from experiments.experiment_14_full_patches.data import (
    load_partition, resolve_filename, _box, decode_mask,
)
from experiments.experiment_16_p3_baseline.report import truth
from experiments.experiment_21_spatial_attribution.run import make_region
from experiments.experiment_22_oracle_eligibility.run import EXCLUSIONS, spatial_context
from experiments.experiment_23_corrected_gt_oracle.run import eligible_truth
from src.augment import GeometricAugment
from src.dataset import collate_ddish, normalized_xywh

MASK_CLASSES = ("Nucleus", *EXCLUSIONS)


def mask_class(name):
    if name in MASK_CLASSES:
        return MASK_CLASSES.index(name)
    if name.lower() in ("nucleus", "nuclei"):
        return 0
    raise ValueError(f"Unexpected mask class {name!r}")


def mask_array(region):
    if region["geometry"] == "polygon":
        return decode_mask(region["data"]).astype(bool)
    if region["geometry"] == "rle_mask":
        return region["data"].astype(bool)
    raise ValueError("All seven mask classes require segmentation, not boxes")


def attach_regions(root, records):
    by_path = {r["relative_path"]: r for r in records}
    for r in records:
        r["regions"] = []
        r["mask_instances"] = []
    for subject in sorted({r["slide"] for r in records}):
        by_name = {r["path"].name: r["relative_path"] for r in records if r["slide"] == subject}
        coco = json.loads((root / subject / "initial_annotations" / "instances_default.json").read_bytes())
        names = {c["id"]: c["name"] for c in coco["categories"]}
        image_map = {}
        for item in coco["images"]:
            name = item["file_name"].replace(chr(92), "/").rsplit("/", 1)[-1]
            image_map[item["id"]] = by_name[resolve_filename(name, by_name, subject)]
        if set(image_map.values()) != set(by_name.values()):
            raise ValueError("Region image mapping mismatch")
        for ann in coco["annotations"]:
            region = make_region(ann, names[ann["category_id"]])
            if region is None:
                continue
            r = by_path[image_map[ann["image_id"]]]
            r["regions"].append(region)
            if region["group"] == "cluster":
                continue
            if ann.get("iscrowd", 0):
                raise ValueError("Crowd mask requires explicit policy")
            cls = mask_class(region["name"])
            bbox, _ = _box(ann)
            mask_array(region)  # fail before training if invalid/empty
            r["mask_instances"].append((cls, bbox, region))


def prepare(root, reference_manifest=None):
    splits, manifest = load_partition(root, reference_manifest, pathologist_only=True)
    audit = {}
    for split, records in splits.items():
        attach_regions(root, records)
        masks, original, eligible = Counter(), Counter(), Counter()
        for r in records:
            gt, labels = truth(r)
            corrected = eligible_truth(gt, labels, spatial_context(gt, r["regions"]))
            r["eligible_gt"] = corrected
            masks.update(cls for cls, _, _ in r["mask_instances"])
            original.update(labels.tolist())
            eligible.update(corrected[1].tolist())
        audit[split] = {
            "mask_instances": {name: masks[i] for i, name in enumerate(MASK_CLASSES)},
            "original_signal_gt": [original[i] for i in range(3)],
            "eligible_signal_gt": [eligible[i] for i in range(3)],
            "removed_signal_gt": [original[i]-eligible[i] for i in range(3)],
        }
        if split == "train" and any(masks[i] == 0 for i in range(7)):
            raise ValueError("Missing training mask class")
        print(f"{split}: {audit[split]}", flush=True)
    return splits, manifest, audit


def mask_targets(record):
    instances = record["mask_instances"]
    masks = (np.stack([mask_array(region) for _, _, region in instances])
             if instances else np.zeros((0, 256, 256), dtype=bool))
    return torch.from_numpy(masks), torch.tensor([c for c, _, _ in instances], dtype=torch.long)


class MultiMaskDataset(Dataset):
    def __init__(self, records, augment=False):
        self.records = records
        self.augment = GeometricAugment() if augment else None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        with Image.open(r["path"]) as image:
            if image.size != (256, 256):
                raise ValueError("Patch size changed")
            pixels = torch.from_numpy(np.array(image.convert("RGB"), copy=True)).permute(2,0,1).float()/255
        masks, classes = mask_targets(r)
        def boxes(items):
            return torch.tensor([normalized_xywh(b,256,256) for b in items],dtype=torch.float32).reshape(-1,4)
        sample = {
            "image": pixels,
            "nucleus_masks": masks,
            "nucleus_boxes": boxes([b for _,b,_ in r["mask_instances"]]),
            "nucleus_classes": classes,
            "signal_boxes": boxes([a["bbox"] for a in r["annotations"]]),
            "signal_classes": torch.tensor([a["category_id"] for a in r["annotations"]],dtype=torch.long),
            "path": str(r["path"]), "source_group": r["slide"],
        }
        return self.augment(sample) if self.augment else sample


def loader(records, args, shuffle=False):
    return DataLoader(MultiMaskDataset(records, augment=shuffle),
        batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
        persistent_workers=args.workers>0, pin_memory=True, collate_fn=collate_ddish)
