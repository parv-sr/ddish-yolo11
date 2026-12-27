"""Read the new subject-organized YOLO nucleus data without changing source files."""

import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

from PIL import Image



FOLD_NAMES = ("50217_SK", "502452_SJ", "502459_SJ", "6291_SJ", "6888_SJ")
CLASS_NAMES = ("HER2 (black)", "Chr17 (pink)", "Fusion", "HER2_cluster3")
CLASS_MAP = {5: 0, 4: 1, 3: 2, 0: 3}
OMIT_CLASSES = {1, 2}
SOURCE_NAMES = (
    "HER2_cluster3", "HER2_cluster6", "HER2_cluster12",
    "fusion(Her2+Chr17)", "pink(Chr17)", "black(Her2)",
)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
SOURCE_GROUP = re.compile(r"(.+)__nucleus_\d+$")


def load_nuclei(raw_root: str | Path) -> tuple[list[dict], dict]:
    """Load normalized YOLO boxes as pixel-space COCO xywh records.

    Empty label files and images with only omitted classes are retained.
    Nonpositive, nonfinite and invalid coordinates fail closed. Boxes that
    cross an image boundary are clipped and counted in the manifest.
    """
    import yaml

    root = Path(raw_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    records = []
    fingerprints = {}
    for subject in sorted(p for p in root.iterdir() if p.is_dir()):
        image_dir, label_dir = subject / "images", subject / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise ValueError(f"Expected images/ and labels/ in {subject}")
        cfg = yaml.safe_load((subject / "data.yaml").read_text(encoding="utf-8"))
        if tuple(cfg.get("names", [])) != SOURCE_NAMES or cfg.get("nc") != len(SOURCE_NAMES):
            raise ValueError(f"Unexpected original class mapping in {subject / 'data.yaml'}")
        images = sorted((p for p in image_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                        key=lambda p: p.name)
        labels = {p.stem: p for p in label_dir.glob("*.txt") if p.is_file()}
        stems = [p.stem for p in images]
        if not images or len(stems) != len(set(stems)) or set(stems) != set(labels):
            raise ValueError(f"Missing/orphan labels, duplicate stems or empty subject: {subject}")

        digest = hashlib.sha256()
        for path in images:
            match = SOURCE_GROUP.fullmatch(path.stem)
            if not match:
                raise ValueError(f"Cannot determine source field from {path.name}")
            relative = path.relative_to(root).as_posix()
            label = labels[path.stem]
            content = label.read_bytes()
            # Include both names and content hashes; independent of host paths.
            for value in (relative.encode(), hashlib.sha256(path.read_bytes()).digest(),
                          hashlib.sha256(content).digest()):
                digest.update(len(value).to_bytes(8, "big"))
                digest.update(value)
            with Image.open(path) as image:
                width, height = image.size
                image.verify()

            rows = [line for line in content.decode("utf-8").splitlines() if line.strip()]
            annotations = []
            omitted = Counter()
            clipped = 0
            for row_number, row in enumerate(rows, 1):
                fields = row.split()
                try:
                    if len(fields) != 5:
                        raise ValueError("expected five fields")
                    source_id = int(fields[0])
                    cx, cy, bw, bh = map(float, fields[1:])
                    if not all(math.isfinite(v) and 0 <= v <= 1
                               for v in (cx, cy, bw, bh)) or bw <= 0 or bh <= 0:
                        raise ValueError("invalid normalized coordinates")
                    if source_id not in CLASS_MAP and source_id not in OMIT_CLASSES:
                        raise ValueError(f"unknown class {source_id}")
                except ValueError as exc:
                    raise ValueError(f"{label}:{row_number}: {exc}") from exc

                if source_id in OMIT_CLASSES:
                    omitted[source_id] += 1
                    continue

                x1, y1 = (cx - bw / 2) * width, (cy - bh / 2) * height
                x2, y2 = (cx + bw / 2) * width, (cy + bh / 2) * height
                box = (max(0., x1), max(0., y1), min(float(width), x2),
                       min(float(height), y2))
                if box != (x1, y1, x2, y2):
                    clipped += 1
                x1, y1, x2, y2 = box
                if x2 <= x1 or y2 <= y1:
                    raise ValueError(f"{label}:{row_number}: empty clipped box")
                annotations.append({
                    "category_id": CLASS_MAP[source_id],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                })

            records.append({
                "path": path, "relative_path": relative,
                "slide": subject.name, "group": match.group(1),
                "width": width, "height": height, "annotations": annotations,
                "original_empty": not rows, "omitted": dict(omitted), "clipped": clipped,
            })
        fingerprints[subject.name] = digest.hexdigest()
    if not records:
        raise ValueError(f"No nucleus images found in {root}")
    return records, fingerprints


def split_loso(records: list[dict], held_out: str, seed: int = 42,
               val_fraction: float = 0.10) -> dict[str, list[dict]]:
    """Reserve one subject for test and source-field groups for validation.

    Select validation groups independently within each remaining subject.
    Sorting relative group names, not absolute paths, makes splits portable.
    A single RNG per partition matches ddish-yolo11 experiments.fivefold.data.
    """
    if not 0 < val_fraction < 0.5:
        raise ValueError("val_fraction must be between 0 and 0.5")
    subjects = sorted({r["slide"] for r in records})
    if held_out not in subjects or len(subjects) < 2:
        raise ValueError(f"Invalid held-out subject {held_out!r}; available: {subjects}")
    splits = {"train": [], "valid": [], "test": []}
    rng = random.Random(seed)
    for subject in subjects:
        subset = sorted((r for r in records if r["slide"] == subject),
                        key=lambda r: r["relative_path"])
        if subject == held_out:
            splits["test"].extend(subset)
            continue
        groups = sorted({r["group"] for r in subset})
        if len(groups) < 2:
            raise ValueError(f"Need at least two source fields for train/valid in {subject}")
        rng.shuffle(groups)
        n_val = min(len(groups) - 1, max(1, round(val_fraction * len(groups))))
        valid_groups = set(groups[:n_val])
        for record in subset:
            splits["valid" if record["group"] in valid_groups else "train"].append(record)
    if not all(splits.values()):
        raise ValueError("Empty train, validation or test split")
    return splits


def describe(records: list[dict]) -> dict:
    counts = Counter(ann["category_id"] for r in records for ann in r["annotations"])
    omitted = Counter()
    for record in records:
        omitted.update(record["omitted"])
    return {
        "images": [r["relative_path"] for r in records],
        "subjects": sorted({r["slide"] for r in records}),
        "groups": sorted({f"{r['slide']}/{r['group']}" for r in records}),
        "objects_per_class": [counts[i] for i in range(len(CLASS_NAMES))],
        "original_empty_images": sum(r["original_empty"] for r in records),
        "empty_images": sum(not r["annotations"] for r in records),
        "omitted_annotations": {str(i): omitted[i] for i in sorted(OMIT_CLASSES)},
        "clipped_boxes": sum(r["clipped"] for r in records),
    }



def make_partition(root, reference_manifest=None):
    from experiments.fivefold.data import Record

    root = Path(root).resolve()
    if {p.name for p in root.iterdir() if p.is_dir()} != set(FOLD_NAMES):
        raise ValueError("Expected exactly the five D-DISH subjects")
    records, fingerprints = load_nuclei(root)
    splits = split_loso(records, "50217_SK")
    manifest = {
        "dataset": "ddish_nucleus_crops_v1",
        "split": "loso_grouped",
        "held_out_subject": "50217_SK",
        "seed": 42,
        "val_fraction_groups_per_training_subject": 0.10,
        "split_algorithm": "yolo_fivefold_shared_rng_v1",
        "source_sha256_by_subject": fingerprints,
        "classes": list(CLASS_NAMES),
        "source_class_map": {str(k): v for k, v in sorted(CLASS_MAP.items())},
        "omitted_classes": sorted(OMIT_CLASSES),
        **{name: describe(items) for name, items in splits.items()},
    }
    if reference_manifest is not None:
        ref = json.loads(Path(reference_manifest).read_text(encoding="utf-8"))
        if ref != manifest:
            mismatch = [key for key in set(ref) | set(manifest)
                        if ref.get(key) != manifest.get(key)]
            raise ValueError(f"DETR manifest differs: {sorted(mismatch)}")
        print("DETR manifest matches exactly (source hashes, splits and class counts).")
    converted = {}
    for name, items in splits.items():
        converted[name] = []
        for r in items:
            boxes = []
            classes = []
            for ann in r["annotations"]:
                x, y, w, h = ann["bbox"]
                boxes.append(((x + w / 2) / r["width"], (y + h / 2) / r["height"],
                              w / r["width"], h / r["height"]))
                classes.append(ann["category_id"])
            converted[name].append(Record(
                r["slide"], r["path"], r["path"].parent.parent / "labels" / (r["path"].stem + ".txt"),
                r["group"], tuple(boxes), tuple(classes),
            ))
    return converted, manifest
