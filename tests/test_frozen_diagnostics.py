import unittest
import numpy as np
from experiments.experiment_19_confidence_sweep.run import Sweep, choose, at_threshold
from experiments.experiment_20_spectral_probe.run import classify, auc, spectrum


class FrozenDiagnosticsTests(unittest.TestCase):
    def test_threshold(self):
        groups = [(np.array([.9,.8,.2]),np.array([True,False,True]),2)]*3
        selected, _ = choose(groups)
        for t in selected.values():
            self.assertEqual(t,.2)
            self.assertAlmostEqual(at_threshold(groups[0],t)["f1"],.8)
        self.assertEqual(at_threshold(groups[0],.25)["tp"],1)

    def test_error_labels(self):
        gt = np.array([[0.,0.,4.,4.],[10.,10.,14.,14.]])
        pred = np.array([[0.,0.,4.,4.],[0.,0.,4.,4.],[10.,10.,14.,14.],[50.,50.,54.,54.]])
        self.assertEqual(classify(pred,np.array([0,0,0,0]),gt,np.array([0,1])).tolist(),
                         ["TP","DUP","CLASS_FP","BG_FP"])

    def test_auc_and_spectrum(self):
        self.assertEqual(auc(np.array([0,1]),np.array([1.,1.])),.5)
        self.assertEqual(auc(np.array([0,1]),np.array([0.,1.])),1.)
        self.assertAlmostEqual(spectrum(np.array([[0.,0.],[1.,0.],[2.,0.]]))["top1"],1.)


if __name__ == "__main__":
    unittest.main()
