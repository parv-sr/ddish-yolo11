import unittest
import numpy as np

from experiments.experiment_14_full_patches.run import parse_args, protocol
from experiments.experiment_16_p3_baseline.report import CentreAndIoUMetrics, truth, update_signal
from src.evaluation.metrics import APAccumulator
from experiments.experiment_14_full_patches.data import CLASS_NAMES


class FreshP3BaselineTests(unittest.TestCase):
    def test_protocol_isolated(self):
        old = parse_args(["--dataset-root", "data"])
        new = parse_args(["--dataset-root", "data"], fresh_baseline=True)
        self.assertNotEqual(old.run_root, new.run_root)
        self.assertNotIn("checkpoint_selection", protocol(old, {}))
        self.assertEqual(protocol(new, {})["checkpoint_selection"], "max_validation_signal_map50_95")

    def test_metrics(self):
        record = {"annotations": [{"bbox": [10, 10, 5, 5], "category_id": 0}]}
        gt, labels = truth(record)
        pred = np.array([[10., 10., 15., 15.]])
        scores = np.array([.9])
        matching = CentreAndIoUMetrics()
        matching.update(pred, scores, labels, gt, labels)
        report = matching.summarize()
        self.assertEqual(report["centre_3px"][CLASS_NAMES[0]]["tp"], 1)
        self.assertEqual(report["centre_3px"]["macro"]["ap"], 1.)
        acc = APAccumulator(CLASS_NAMES)
        update_signal(acc, pred, scores, labels, gt, labels)
        self.assertEqual(acc.summarize()["macro"]["map50_95"], 1.)

if __name__ == "__main__":
    unittest.main()
