"""Learn structural exclusions; retain signal-dependent masks as candidates."""
from experiments.experiment_24_multiclass_segmentation.data import (
    MASK_CLASSES as ORIGINAL_MASK_CLASSES, prepare as prepare_original,
    mask_targets, loader,
)
import torch

MASK_CLASSES = ("Candidate nucleus", "exclude_stromal_cell",
                "exclude_overlapping_cells", "exclude_signal_on_periphery")
CANDIDATE_NAMES = frozenset(("Nucleus", "exclude_single_black_signal",
                            "exclude_single_red_signal", "exclude_overlapping_red_signals"))
CLASS_MAP = {name: 0 for name in CANDIDATE_NAMES}
CLASS_MAP.update({name: i for i, name in enumerate(MASK_CLASSES) if i != 0})
if set(CLASS_MAP) != set(ORIGINAL_MASK_CLASSES):
    raise RuntimeError("Structural mask mapping does not cover all original classes")


def structural_class(cls):
    if not 0 <= cls < len(ORIGINAL_MASK_CLASSES):
        raise ValueError(f"Unexpected original mask class {cls}")
    return CLASS_MAP[ORIGINAL_MASK_CLASSES[cls]]


def remap_instances(instances):
    return [(structural_class(cls), bbox, region) for cls, bbox, region in instances]


def original_clinical_mask_labels(record):
    # Same geometry/order as mask_targets; original human eligibility for comparison.
    return torch.tensor([int(region["name"] not in ("Nucleus", "nucleus", "nuclei"))
                         for _, _, region in record["mask_instances"]], dtype=torch.long)


def prepare(root, reference_manifest=None):
    splits, manifest, audit = prepare_original(root, reference_manifest)
    for split, records in splits.items():
        counts = audit[split]["mask_instances"]
        audit[split]["original_mask_instances"] = dict(counts)
        mapped = dict.fromkeys(MASK_CLASSES, 0)
        for name, n in counts.items():
            mapped[MASK_CLASSES[CLASS_MAP[name]]] += n
        audit[split]["mask_instances"] = mapped
        for record in records:
            record["mask_instances"] = remap_instances(record["mask_instances"])
        if sum(mapped.values()) != sum(counts.values()):
            raise RuntimeError("Mask remapping changed instance count")
        if split == "train" and min(mapped.values()) == 0:
            raise ValueError("Missing structural training mask class")
        print(f"{split} structural masks: {mapped}", flush=True)
    return splits, manifest, audit
