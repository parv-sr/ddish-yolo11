"""Synthetic audit and RLE regression tests; no private images needed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
from experiments.experiment_14_full_patches import data


class ProtocolTest(unittest.TestCase):
    def test_category_and_masks(self):
        self.assertEqual(data.category("black(Her2)"), 0)
        self.assertEqual(data.category("Nucleus"), "nucleus")
        for name in (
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
        ):
            self.assertEqual(data.category(name), "omit")
        with self.assertRaises(ValueError):
            data.category("unreviewed")
        self.assertEqual(int(data.decode_mask({"size": [2, 2], "counts": [1, 2, 1]}, 2, 2).sum()), 2)
        self.assertEqual(int(data.decode_mask({"size": [2, 2], "counts": "121"}, 2, 2).sum()), 2)

    def test_hbch_filename_resolution(self):
        field = "647_HER2_D-DISH-2"
        actual = field + "_patch_000_000.png"
        duplicated = field + "__" + actual
        files = {actual: Path(actual)}
        self.assertEqual(data.resolve_filename(duplicated, files, "6888_HBCH"), actual)
        self.assertEqual(data.resolve_filename(actual, files, "6888_HBCH"), actual)
        with self.assertRaises(ValueError):
            data.resolve_filename(duplicated, files, "503776_SNG")
        with self.assertRaises(ValueError):
            data.resolve_filename("other__" + actual, files, "6888_HBCH")
        self.assertEqual(data.resolve_filename(duplicated, {**files, duplicated: Path(duplicated)}, "6888_HBCH"), duplicated)

    def test_split_and_fingerprints(self):
        from unittest.mock import patch
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for j, subject in enumerate(s for group in data.SUBJECTS.values() for s in group):
                folder = root / subject
                (folder / "patches").mkdir(parents=True)
                (folder / "initial_annotations").mkdir()
                actual = "a_patch_000_000.png" if subject == "6888_HBCH" else "a.png"
                annotated = "a__" + actual if subject == "6888_HBCH" else actual
                Image.new("RGB", (256, 256), (j, 0, 0)).save(folder / "patches" / actual)
                coco = {"images": [{"id": 1, "file_name": annotated, "width": 256, "height": 256}],
                        "categories": [{"id": 17, "name": "Nucleus"}, {"id": 8, "name": "black(Her2)"}],
                        "annotations": [
                            {"id": 1, "image_id": 1, "category_id": 17, "bbox": [1, 1, 5, 5], "segmentation": [[1, 1, 6, 1, 6, 6, 1, 6]]},
                            {"id": 2, "image_id": 1, "category_id": 8, "bbox": [2, 2, 1, 1]}]}
                (folder / "initial_annotations" / "instances_default.json").write_text(json.dumps(coco))
            (root / "502459_HBCH").mkdir()
            with patch.object(data, "EXPECTED_COUNTS", {"train": 3, "valid": 1, "test": 1}):
                splits, manifest = data.load_partition(root)
                self.assertEqual([len(splits[k]) for k in data.SUBJECTS], [3, 1, 1])
                self.assertEqual(manifest["test"]["objects_per_class"], [1, 0, 0])
                self.assertEqual(manifest["test"]["nucleus_instances"], 1)
                self.assertEqual(manifest["subject_audit"]["6888_HBCH"]["resolved_filename_prefixes"], 1)
                self.assertEqual(splits["test"][0]["path"].name, "a_patch_000_000.png")
                reference = root / "reference.json"
                reference.write_text(json.dumps(manifest))
                data.load_partition(root, reference)
                Image.new("RGB", (256, 256), (0, 0, 0)).save(root / "6888_HBCH/patches/a_patch_000_000.png")
                with self.assertRaisesRegex(ValueError, "across splits"):
                    data.load_partition(root)
