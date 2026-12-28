import unittest
import numpy as np
from experiments.experiment_14_full_patches.diagnostics_core import geometry, match, summarize


class DiagnosticTest(unittest.TestCase):
    def test_centred_different_size(self):
        iou, distance = geometry(np.array([[0.,0.,12.,12.]]), np.array([[3.5,3.5,8.5,8.5]]))
        self.assertAlmostEqual(iou[0,0], 25/144)
        self.assertEqual(distance[0,0], 0.)
        self.assertFalse(match(iou,.5)[0])
        self.assertTrue(match(distance,1.,True)[0])

    def test_one_to_one(self):
        flags = match(np.array([[0.9],[0.8]]), .5)
        self.assertEqual(flags.tolist(), [True,False])
        result = summarize([np.array([.9,.8])], [flags], 1)
        self.assertEqual(result["tp"],1)
        self.assertEqual(result["fp"],1)
