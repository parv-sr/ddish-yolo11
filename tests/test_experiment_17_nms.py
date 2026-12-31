import unittest

import torch

from experiments.experiment_17_agnostic_nms.run import (
    BASELINE, SETTINGS, select_agnostic, suppress,
)


class NMSAblationTests(unittest.TestCase):
    def test_cross_class_overlap_and_input_preservation(self):
        # Two identical xywh boxes with distinct highest-scoring classes,
        # plus one isolated box. Shape [batch, 4+nc, anchors].
        decoded = torch.tensor([[
            [20., 20., 80.], [20., 20., 80.],
            [10., 10., 10.], [10., 10., 10.],
            [.9, .01, .8], [.01, .85, .01], [.01, .01, .01],
        ]])
        before = decoded.clone()
        aware = suppress(decoded, BASELINE)
        agnostic = suppress(decoded, "agnostic_0.50")
        self.assertTrue(torch.equal(decoded, before))
        self.assertEqual(len(aware[0]), 3)
        self.assertEqual(len(agnostic[0]), 2)
        self.assertEqual(agnostic[2].tolist(), [0, 0])

    def test_selection_excludes_controls_and_breaks_ties(self):
        results = {key: {"matching": {"centre_3px": {"macro": {
            "f1": .5 if agnostic else .99, "ap": .6
        }}}} for key, (agnostic, _) in SETTINGS.items()}
        self.assertEqual(select_agnostic(results), "agnostic_0.65")
        results["agnostic_0.55"]["matching"]["centre_3px"]["macro"]["f1"] = .51
        self.assertEqual(select_agnostic(results), "agnostic_0.55")


if __name__ == "__main__":
    unittest.main()
