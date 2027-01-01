"""Pool the six exclusion labels; preserve every original region and signal."""
from experiments.experiment_24_multiclass_segmentation.data import (
    MASK_CLASSES as ORIGINAL_MASK_CLASSES, prepare as prepare_original,
    mask_targets, loader,
)

MASK_CLASSES = ("Nucleus", "Excluded")


def binary_class(cls):
    if not 0 <= cls < len(ORIGINAL_MASK_CLASSES):
        raise ValueError(f"Unexpected original mask class {cls}")
    return int(cls != 0)


def pool_instances(instances):
    # Do not merge masks geometrically or change their boxes.
    return [(binary_class(cls), bbox, region) for cls, bbox, region in instances]


def prepare(root, reference_manifest=None):
    splits, manifest, audit = prepare_original(root, reference_manifest)
    for split, records in splits.items():
        counts = audit[split]["mask_instances"]
        audit[split]["original_mask_instances"] = dict(counts)
        pooled = {"Nucleus": counts["Nucleus"],
                  "Excluded": sum(counts[name] for name in ORIGINAL_MASK_CLASSES[1:])}
        audit[split]["mask_instances"] = pooled
        for record in records:
            record["mask_instances"] = pool_instances(record["mask_instances"])
        if split == "train" and min(pooled.values()) == 0:
            raise ValueError("Missing binary training mask class")
        print(f"{split} binary masks: {pooled}", flush=True)
    return splits, manifest, audit
