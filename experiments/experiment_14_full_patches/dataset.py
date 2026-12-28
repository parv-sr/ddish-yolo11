"""Native 256px joint supervision from the canonical partition."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from .data import decode_mask
from src.augment import GeometricAugment
from src.dataset import collate_ddish, normalized_xywh


class FullPatchDataset(Dataset):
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
            pixels = torch.from_numpy(np.array(image.convert("RGB"), copy=True)).permute(2, 0, 1).float() / 255
        nuclei, signals = r["nuclei"], r["annotations"]
        def boxes(items):
            return torch.tensor([normalized_xywh(a["bbox"], 256, 256) for a in items],
                                dtype=torch.float32).reshape(-1, 4)
        masks = (torch.from_numpy(np.stack([decode_mask(a["segmentation"]) for a in nuclei])).bool()
                 if nuclei else torch.zeros((0, 256, 256), dtype=torch.bool))
        sample = {"image": pixels, "nucleus_masks": masks, "nucleus_boxes": boxes(nuclei),
                  "signal_boxes": boxes(signals),
                  "signal_classes": torch.tensor([a["category_id"] for a in signals], dtype=torch.long),
                  "path": str(r["path"]), "source_group": r["slide"]}
        return self.augment(sample) if self.augment else sample


def loader(records, args, shuffle=False):
    return DataLoader(FullPatchDataset(records, augment=shuffle),
                      batch_size=args.batch_size if shuffle else args.eval_batch_size,
                      shuffle=shuffle, num_workers=args.workers,
                      persistent_workers=args.workers > 0, pin_memory=True, collate_fn=collate_ddish)
