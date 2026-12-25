"""Strict reader for the five *pre-assigned* IIT Ropar YOLO label folds.

This is intentionally independent of src.dataset and the original COCO patches.
Images are nucleus crops with variable sizes. Labels are six-class YOLO xywh
boxes; ground-truth nucleus segmentation masks do not exist in this dataset.
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset

from src.augment import transform_boxes

FOLD_NAMES = ("50217_SK", "502452_SJ", "502459_SJ", "6291_SJ", "6888_SJ")
CLASS_NAMES = (
    "HER2_cluster3", "HER2_cluster6", "HER2_cluster12",
    "fusion(Her2+Chr17)", "pink(Chr17)", "black(Her2)",
)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@dataclass(frozen=True)
class Record:
    fold: str
    image: Path
    label: Path
    group: str
    boxes: tuple[tuple[float, float, float, float], ...]
    classes: tuple[int, ...]


def read_folds(root: Path) -> dict[str, list[Record]]:
    """Verify all five fixed folds and the original, unmodified six-class IDs."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root missing: {root}")

    found = {p.name for p in root.iterdir() if p.is_dir()}
    if found != set(FOLD_NAMES):
        raise ValueError(f"Expected folds {FOLD_NAMES}; found {sorted(found)}")

    folds: dict[str, list[Record]] = {}
    for fold in FOLD_NAMES:
        folder = root / fold
        config_path = folder / "data.yaml"
        config = yaml.safe_load(config_path.read_text())
        if not isinstance(config, dict) or int(config.get("nc", -1)) != 6 or tuple(config.get("names", [])) != CLASS_NAMES:
            raise ValueError(f"Unexpected class mapping in {config_path}")

        images_dir = folder / "images"
        labels_dir = folder / "labels"
        images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        label_files = {p.stem: p for p in labels_dir.glob("*.txt")}
        image_stems = {p.stem for p in images}
        if not images or len(image_stems) != len(images):
            raise ValueError(f"No images or duplicate image stems in {images_dir}")
        if image_stems != set(label_files):
            missing = image_stems - set(label_files)
            extras = set(label_files) - image_stems
            raise ValueError(f"{fold}: missing {len(missing)} labels, extra {len(extras)} labels")

        records: list[Record] = []
        for image in images:
            label = label_files[image.stem]
            boxes: list[tuple[float, float, float, float]] = []
            classes: list[int] = []
            for line_num, line in enumerate(label.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                tokens = line.split()
                if len(tokens) != 5:
                    raise ValueError(f"{label}:{line_num}: expected class x y w h")
                try:
                    cls = int(tokens[0])
                    x, y, w, h = map(float, tokens[1:])
                except ValueError as exc:
                    raise ValueError(f"Invalid YOLO label at {label}:{line_num}") from exc
                if not 0 <= cls < len(CLASS_NAMES):
                    raise ValueError(f"{label}:{line_num}: class {cls} outside [0, 5]")
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f"{label}:{line_num}: invalid normalized box")
                if x - w / 2 < -0.002 or x + w / 2 > 1.002 or y - h / 2 < -0.002 or y + h / 2 > 1.002:
                    raise ValueError(f"{label}:{line_num}: box outside image")
                classes.append(cls)
                boxes.append((x, y, w, h))

            # Crops from one parent field/patch stay together when forming the
            # *internal* model-selection validation split (held-out test stays fixed).
            group = image.stem.split("__nucleus_", 1)[0]
            records.append(Record(fold, image, label, group, tuple(boxes), tuple(classes)))

        folds[fold] = records
        counts = Counter(c for r in records for c in r.classes)
        print(
            f"{fold}: {len(records)} images, {sum(counts.values())} boxes, "
            f"{sum(not r.classes for r in records)} empty labels; "
            f"classes={dict(sorted(counts.items()))}",
            flush=True,
        )
    return folds


def select_partition(
    folds: dict[str, list[Record]],
    test_fold: str,
    *,
    seed: int = 42,
    val_fraction: float = 0.10,
) -> tuple[list[Record], list[Record], list[Record]]:
    """The designated folder is test. Split ONLY the other four into train/val."""
    if test_fold not in FOLD_NAMES or set(folds) != set(FOLD_NAMES):
        raise ValueError(f"Unrecognized five-fold partition: {test_fold}")
    if not 0 < val_fraction < 0.5:
        raise ValueError("val_fraction must be between 0 and 0.5")

    rng = random.Random(seed)
    train, validation = [], []
    for fold in FOLD_NAMES:
        if fold == test_fold:
            continue
        groups: dict[str, list[Record]] = defaultdict(list)
        for record in folds[fold]:
            groups[record.group].append(record)
        keys = sorted(groups)
        if len(keys) < 2:
            raise ValueError(f"Need two or more parent groups in {fold} for internal validation")
        rng.shuffle(keys)
        n_val = max(1, min(len(keys) - 1, round(len(keys) * val_fraction)))
        held = set(keys[:n_val])
        for group, members in groups.items():
            (validation if group in held else train).extend(members)

    test = list(folds[test_fold])
    if not train or not validation or not test:
        raise ValueError("Empty train/validation/test partition")
    train_paths = {r.image for r in train}
    val_paths = {r.image for r in validation}
    test_paths = {r.image for r in test}
    if train_paths & val_paths or train_paths & test_paths or val_paths & test_paths:
        raise AssertionError("Data leakage between train, validation and test")
    return train, validation, test


class NucleusCropDataset(Dataset):
    """RGB letterbox to a fixed square; remap normalized boxes to padded pixels."""

    def __init__(
        self, records: list[Record], image_size: int = 256, augment: bool = False
    ) -> None:
        if image_size < 32 or image_size % 32:
            raise ValueError("YOLO image_size must be >=32 and divisible by 32")
        self.records = list(records)
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        with Image.open(record.image) as source:
            original = source.convert("RGB")
            width, height = original.size
            if width < 1 or height < 1:
                raise ValueError(f"Invalid crop dimensions: {record.image}")
            scale = min(self.image_size / width, self.image_size / height)
            new_width = max(1, min(self.image_size, round(width * scale)))
            new_height = max(1, min(self.image_size, round(height * scale)))
            left = (self.image_size - new_width) // 2
            top = (self.image_size - new_height) // 2
            resized = original.resize((new_width, new_height), Image.Resampling.BILINEAR)
            padded = Image.new("RGB", (self.image_size, self.image_size), (114, 114, 114))
            padded.paste(resized, (left, top))
            image = torch.from_numpy(np.array(padded, copy=True)).permute(2, 0, 1).float().div_(255)

        boxes = [
            ((x * new_width + left) / self.image_size,
             (y * new_height + top) / self.image_size,
             w * new_width / self.image_size,
             h * new_height / self.image_size)
            for x, y, w, h in record.boxes
        ]
        signal_boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.augment:
            # Same color-preserving dihedral augmentations as the legacy
            # D-DISH training protocol; transform boxes and image together.
            k = int(torch.randint(0, 4, ()).item())
            flip = bool(torch.randint(0, 2, ()).item())
            if flip:
                image = torch.flip(image, (-1,))
            if k:
                image = torch.rot90(image, k=k, dims=(-2, -1))
            signal_boxes = transform_boxes(
                signal_boxes, quarter_turns=k, horizontal_flip=flip,
            )
        return {
            "image": image.contiguous(),
            "signal_boxes": signal_boxes,
            "signal_classes": torch.tensor(record.classes, dtype=torch.long),
            "path": str(record.image),
            "fold": record.fold,
        }


def collate_crops(samples: list[dict]) -> dict:
    return {
        "images": torch.stack([s["image"] for s in samples]),
        "targets": [{k: v for k, v in s.items() if k != "image"} for s in samples],
    }
