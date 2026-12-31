"""Canonical full-patch protocol. Identical source in both D-DISH repositories."""
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASS_NAMES = ("HER2 (black)", "Chr17 (pink)", "Fusion")
SUBJECTS = {
    "train": ("503610SL-SNG", "503674SL-SNG", "503763SL-SNG"),
    "valid": ("503776_SNG",),
    "test": ("6888_HBCH",),
}
EXPECTED_COUNTS = {"train": 900, "valid": 300, "test": 242}
PATHOLOGIST_SUBJECTS = {
    "train": ("502459_HBCH",),
    "valid": ("6888_HBCH",),
    "test": ("503776_SNG",),
}
PATHOLOGIST_COUNTS = {"train": 720, "valid": 242, "test": 300}
EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
ALIASES = {
    "blackher2": 0, "her2black": 0, "black": 0,
    "pinkchr17": 1, "chr17pink": 1, "pink": 1,
    "fusionher2chr17": 2, "fusion": 2,
    "nucleus": "nucleus", "nuclei": "nucleus",
    "exclude": "omit",
    "excludestromalcell": "omit",
    "excludeoverlappingcells": "omit",
    "excludeoverlappingredsignals": "omit",
    "excludesingleredsignal": "omit",
    "excludesingleblacksignal": "omit",
    "excludesignalonperiphery": "omit",
    "her2cluster3": "omit",
    "her2cluster6": "omit",
    "her2cluster12": "omit",
}


def category(name):
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    if key not in ALIASES:
        raise ValueError(f"Unknown COCO category {name!r}; review the mapping before training")
    return ALIASES[key]


def decode_mask(seg, width=256, height=256):
    """COCO polygons or uncompressed/compressed RLE; return instance mask."""
    if isinstance(seg, list):
        canvas = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(canvas)
        for polygon in seg:
            if len(polygon) < 6 or len(polygon) % 2 or not all(map(math.isfinite, polygon)):
                raise ValueError("Invalid nucleus polygon")
            draw.polygon(list(zip(polygon[::2], polygon[1::2])), fill=1)
        mask = np.asarray(canvas, dtype=np.uint8).copy()
    elif isinstance(seg, dict):
        if seg.get("size") != [height, width]:
            raise ValueError("RLE size differs from patch")
        counts = seg["counts"]
        if isinstance(counts, str):
            decoded, pos = [], 0
            while pos < len(counts):
                x, shift = 0, 0
                while True:
                    if pos >= len(counts):
                        raise ValueError("Truncated COCO RLE")
                    c = ord(counts[pos]) - 48
                    pos += 1
                    if not 0 <= c <= 63:
                        raise ValueError("Invalid COCO RLE character")
                    x |= (c & 31) << shift
                    shift += 5
                    if not c & 32:
                        if c & 16:
                            x |= -1 << shift
                        break
                if len(decoded) > 2:
                    x += decoded[-2]
                decoded.append(x)
            counts = decoded
        flat = np.zeros(width * height, dtype=np.uint8)
        pos = 0
        for i, count in enumerate(counts):
            if not isinstance(count, int) or count < 0 or pos + count > len(flat):
                raise ValueError("Invalid COCO RLE run")
            if i % 2:
                flat[pos:pos + count] = 1
            pos += count
        if pos != len(flat):
            raise ValueError("RLE does not cover full patch")
        mask = flat.reshape((height, width), order="F").copy()
    else:
        raise ValueError("Missing or unsupported nucleus segmentation")
    if not mask.any():
        raise ValueError("Empty nucleus instance mask")
    return mask


def _box(ann):
    x, y, w, h = map(float, ann["bbox"])
    if not all(map(math.isfinite, (x, y, w, h))) or w <= 0 or h <= 0:
        raise ValueError(f"Invalid box {ann['bbox']}")
    x1, y1 = max(0., x), max(0., y)
    x2, y2 = min(256., x + w), min(256., y + h)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Box outside patch {ann['bbox']}")
    return [x1, y1, x2 - x1, y2 - y1], (x1 != x or y1 != y or x2 != x + w or y2 != y + h)


def _unique(items, what):
    ids = [item["id"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate {what} IDs")


def resolve_filename(filename, files, subject):
    """Match exact basenames, or the known repeated HBCH COCO field prefix."""
    if filename in files:
        return filename
    if subject == "6888_HBCH":
        prefix, separator, suffix = filename.partition("__")
        if separator and prefix and suffix.startswith(prefix + "_patch_") and suffix in files:
            return suffix
    raise ValueError(f"Missing image in {subject}: {filename}")


def load_partition(root, reference_manifest=None, *, pathologist_only=False):
    root = Path(root).resolve()
    partition = PATHOLOGIST_SUBJECTS if pathologist_only else SUBJECTS
    expected_counts = PATHOLOGIST_COUNTS if pathologist_only else EXPECTED_COUNTS
    splits, fingerprints, audit = {}, {}, {}
    all_hashes = {}
    manifest = {
        "dataset": "ddish_full_patches_threeclass_v1", "split": "fixed_subject_cross_site",
        "seed": 42, "held_out_subject": "6888_HBCH", "classes": list(CLASS_NAMES),
        "image_size": 256, "reserved_subjects": ["502459_HBCH"],
        "source_sha256_by_subject": fingerprints, "subject_audit": audit,
        "omitted_categories": [
            "exclude",
            "exclude_stromal_cell",
            "exclude_overlapping_cells",
            "exclude_overlapping_red_signals",
            "exclude_single_red_signal",
            "exclude_single_black_signal",
            "exclude_signal_on_periphery",
            "HER2_cluster3",
            "HER2_cluster6",
            "HER2_cluster12",
        ],
    }
    if pathologist_only:
        manifest.update(
            dataset="ddish_full_patches_pathologist_threeclass_v1",
            split="fixed_pathologist_subject_cross_site",
            held_out_subject="503776_SNG",
            reserved_subjects=[],
            excluded_subjects=list(SUBJECTS["train"]),
            annotation_policy="original_pathologist_clinically_eligible_signals",
        )
    for split, subjects in partition.items():
        records = []
        for subject in subjects:
            folder = root / subject
            ann_path = folder / "initial_annotations" / "instances_default.json"
            raw = ann_path.read_bytes()
            coco = json.loads(raw)
            for key in ("images", "annotations", "categories"):
                _unique(coco[key], key)
            names = {c["id"]: c["name"] for c in coco["categories"]}
            mapping = {i: category(n) for i, n in names.items()}
            files = {}
            for path in sorted((folder / "patches").rglob("*")):
                if path.is_file() and path.suffix.lower() in EXTENSIONS:
                    if path.name in files:
                        raise ValueError(f"Ambiguous basename in {subject}: {path.name}")
                    files[path.name] = path
            by_image = defaultdict(list)
            image_ids = {item["id"] for item in coco["images"]}
            raw_counts = Counter()
            for ann in coco["annotations"]:
                if ann["image_id"] not in image_ids or ann["category_id"] not in names:
                    raise ValueError(f"Orphan annotation in {subject}: {ann['id']}")
                by_image[ann["image_id"]].append(ann)
                raw_counts[names[ann["category_id"]]] += 1
            digest = hashlib.sha256(raw)
            seen = set()
            resolved_prefixes = 0
            subject_records = []
            for item in sorted(coco["images"], key=lambda i: i["file_name"].replace(chr(92), "/")):
                filename = item["file_name"].replace(chr(92), "/").rsplit("/", 1)[-1]
                original = filename
                filename = resolve_filename(original, files, subject)
                resolved_prefixes += int(filename != original)
                if filename in seen:
                    raise ValueError(f"Multiple COCO entries resolve to {subject}/{filename}")
                seen.add(filename)
                path = files[filename]
                if (item["width"], item["height"]) != (256, 256):
                    raise ValueError(f"Non-256 COCO dimensions: {path}")
                with Image.open(path) as image:
                    if image.size != (256, 256):
                        raise ValueError(f"Non-256 image: {path}")
                    image.load()
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                prior = all_hashes.get(sha)
                if prior is not None and prior[0] != split:
                    raise ValueError(f"Identical image across splits: {prior[1]} and {path}")
                all_hashes[sha] = (split, str(path))
                relative = path.relative_to(root).as_posix()
                digest.update(relative.encode() + b"\\0" + bytes.fromhex(sha))
                signals, nuclei, clipped = [], [], 0
                for ann in by_image[item["id"]]:
                    mapped = mapping[ann["category_id"]]
                    if mapped == "omit":
                        continue
                    if ann.get("iscrowd", 0):
                        raise ValueError(f"Crowd annotation needs explicit policy: {subject}/{ann['id']}")
                    box, changed = _box(ann)
                    if mapped == "nucleus":
                        seg = ann.get("segmentation")
                        decode_mask(seg)
                        nuclei.append({"bbox": box, "segmentation": seg})
                    else:
                        signals.append({"category_id": mapped, "bbox": box})
                        clipped += int(changed)
                subject_records.append({
                    "path": path, "relative_path": relative, "slide": subject,
                    "width": 256, "height": 256, "annotations": signals,
                    "nuclei": nuclei, "clipped_boxes": clipped,
                })
            if seen != set(files):
                raise ValueError(f"Images missing from COCO in {subject}: {sorted(set(files)-seen)[:5]}")
            if not subject_records or not any(r["nuclei"] for r in subject_records):
                raise ValueError(f"No nucleus annotations in {subject}")
            fingerprints[subject] = digest.hexdigest()
            audit[subject] = {"images": len(subject_records), "resolved_filename_prefixes": resolved_prefixes,
                              "raw_categories": dict(sorted(raw_counts.items())),
                              "category_ids": {str(i): n for i, n in sorted(names.items())}}
            records.extend(subject_records)
        if len(records) != expected_counts[split]:
            raise ValueError(f"{split}: expected {expected_counts[split]} images, got {len(records)}")
        splits[split] = records
        counts = Counter(a["category_id"] for r in records for a in r["annotations"])
        manifest[split] = {
            "subjects": list(subjects), "images": [r["relative_path"] for r in records],
            "objects_per_class": [counts[i] for i in range(len(CLASS_NAMES))],
            "empty_images": sum(not r["annotations"] for r in records),
            "nucleus_instances": sum(len(r["nuclei"]) for r in records),
            "clipped_boxes": sum(r["clipped_boxes"] for r in records),
            "max_signals_per_image": max(len(r["annotations"]) for r in records),
        }
    if reference_manifest is not None:
        expected = json.loads(Path(reference_manifest).read_text(encoding="utf-8"))
        if manifest != expected:
            raise ValueError("Canonical manifest mismatch between machines")
    return splits, manifest


def print_audit(manifest):
    for subject, info in manifest["subject_audit"].items():
        print(subject, info, flush=True)
    for split in SUBJECTS:
        info = manifest[split]
        print(split, {k: v for k, v in info.items() if k != "images"}, flush=True)
        if info["max_signals_per_image"] > 300:
            print("WARNING: >300 signals in a patch; query/evaluation cap may limit recall", flush=True)
    print("Classes:", manifest["classes"], flush=True)
    print("Source fingerprints:", manifest["source_sha256_by_subject"], flush=True)
