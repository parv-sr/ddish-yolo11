import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.experiment_14_full_patches import data
from experiments.experiment_14_full_patches.run import parse_args, protocol, verify_protocol
from experiments.experiment_16_p3_baseline.report import Centre3AP, CentreAndIoUMetrics


class PathologistBaselineTests(unittest.TestCase):
    def test_protocol_isolation(self):
        old = parse_args(["--dataset-root", "data"], fresh_baseline=True)
        new = parse_args(["--dataset-root", "data"], fresh_baseline=True,
                         pathologist_only=True)
        self.assertNotEqual(old.run_root, new.run_root)
        self.assertNotEqual(protocol(old, {})["schema"], protocol(new, {})["schema"])
        self.assertEqual(protocol(new, {})["checkpoint_selection"],
                         "max_validation_signal_ap3")
        self.assertEqual(data.PATHOLOGIST_COUNTS, {"train": 720, "valid": 242, "test": 300})
        with self.assertRaises(ValueError):
            verify_protocol(protocol(old, {}), protocol(new, {}))

    def test_centre_selection_matches_report(self):
        pred = np.array([[0., 0., 10., 10.], [18., 18., 22., 22.], [0., 0., 10., 10.]])
        gt = np.array([[3., 3., 7., 7.], [18., 18., 22., 22.]])
        scores = np.array([.9, .8, .7])
        labels = np.array([0, 1, 2])
        gt_labels = np.array([0, 1])
        fast, full = Centre3AP(), CentreAndIoUMetrics()
        for acc in (fast, full):
            acc.update(pred, scores, labels, gt, gt_labels)
        self.assertEqual(fast.summarize(), full.summarize()["centre_3px"]["macro"]["ap"])
        self.assertEqual(fast.summarize(), 1.)

    def test_partition_only_reads_pathologist_subjects(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i, subjects in enumerate(data.PATHOLOGIST_SUBJECTS.values()):
                folder = root / subjects[0]
                (folder / "patches").mkdir(parents=True)
                (folder / "initial_annotations").mkdir()
                Image.new("RGB", (256, 256), (i, 0, 0)).save(folder / "patches" / "a.png")
                coco = {
                    "images": [{"id": 1, "file_name": "a.png", "width": 256, "height": 256}],
                    "categories": [{"id": 1, "name": "Black"}, {"id": 2, "name": "Nucleus"},
                                   {"id": 3, "name": "exclude_stromal_cell"}],
                    "annotations": [
                        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 5, 5]},
                        {"id": 2, "image_id": 1, "category_id": 2, "bbox": [0, 0, 50, 50],
                         "segmentation": [[0, 0, 50, 0, 50, 50, 0, 50]]},
                        {"id": 3, "image_id": 1, "category_id": 3, "bbox": [60, 60, 10, 10]},
                    ],
                }
                (folder / "initial_annotations" / "instances_default.json").write_text(json.dumps(coco))
            with patch.object(data, "PATHOLOGIST_COUNTS", {"train": 1, "valid": 1, "test": 1}):
                splits, manifest = data.load_partition(root, pathologist_only=True)
            for split, subjects in data.PATHOLOGIST_SUBJECTS.items():
                self.assertEqual(manifest[split]["subjects"], list(subjects))
                self.assertEqual(splits[split][0]["slide"], subjects[0])
                self.assertEqual(len(splits[split][0]["annotations"]), 1)
                self.assertEqual(len(splits[split][0]["nuclei"]), 1)
            self.assertEqual(manifest["held_out_subject"], "503776_SNG")
            self.assertEqual(set(manifest["source_sha256_by_subject"]),
                             {"502459_HBCH", "6888_HBCH", "503776_SNG"})
            self.assertEqual(set(manifest["excluded_subjects"]), set(data.SUBJECTS["train"]))


if __name__ == "__main__":
    unittest.main()
