import unittest
import numpy as np

from experiments.experiment_27_head_error_analysis.diagnostics import match_any,MaskAudit,SignalAudit,GateAudit


class HeadAuditTests(unittest.TestCase):
    def test_match_empty_and_duplicate(self):
        self.assertEqual(match_any(np.zeros((2,0)),.5,[.9,.8]).tolist(),[-1,-1])
        self.assertEqual(match_any(np.array([[.9],[.8]]),.5,[.8,.9]).tolist(),[-1,0])

    def test_mask_confusion_and_taxonomy(self):
        a=MaskAudit(("valid","excluded"))
        a.update(np.array([[.9,0],[.8,0],[0,.3],[0,0]]),
                 np.array([.9,.8,.7,.6]),np.array([1,0,1,1]),np.array([0,1]))
        out=a.finish()
        m=out["confusion_gt_rows_prediction_columns"]
        self.assertEqual(m["valid"]["excluded"],1)
        self.assertEqual(m["excluded"]["missed_gt"],1)
        self.assertEqual(m["unmatched_prediction"]["valid"],1)
        self.assertEqual(out["per_prediction_class"]["excluded"]["errors"]["wrong_class_at_iou50"],1)
        self.assertEqual(out["per_prediction_class"]["excluded"]["errors"]["partial_overlap_iou10_to50"],1)
        self.assertEqual(out["class_agnostic_localization"]["matched"],1)

    def test_signal_error_types(self):
        a=SignalAudit(("black","pink","fusion"))
        gt=np.array([[0,0,2,2],[10,10,12,12]])
        b=np.array([[0,0,2,2],[0,0,2,2],[10,10,12,12],[50,50,52,52],[14,10,16,12]])
        k=a.update((b,np.array([.99,.98,.9,.8,.7]),np.array([0,0,2,2,2])),gt,np.array([0,1]))
        self.assertEqual(k.tolist(),["TP","DUP","CLASS_FP","BG_FP","AMBIG"])
        self.assertEqual(a.finish()["wrong_class_nearest_gt_rows_prediction_columns"]["pink"]["fusion"],1)

    def test_gate_attribution(self):
        a=GateAudit(("black","pink","fusion"),("valid","stromal"))
        b=np.array([[1,1,3,3],[10,10,12,12],[20,20,22,22],[30,30,32,32]])
        m=np.zeros((2,256,256),bool)
        m[0,:15,:15]=True
        m[0,30:34,30:34]=True
        m[1,:5,:5]=True
        a.update(b,np.array([0,0,0,0]),np.array(["TP","TP","BG_FP","TP"]),
            {"predicted_exclusion":np.array([False,True,True,True]),
             "predicted_combined":np.array([False,True,False,True]),
             "predicted_minimum_two_signals":np.array([False,False,False,True])},m,np.array([0,1]))
        out=a.finish()["original_prediction_fates"]["black"]
        self.assertEqual(out["TP"]["removed_by_exclusion"],1)
        self.assertEqual(out["TP"]["exclusion_also_inside_candidate"],1)
        self.assertEqual(out["TP"]["fewer_than_two_supported_signals"],1)
        self.assertEqual(out["TP"]["retained"],1)
        self.assertEqual(out["FP"]["outside_candidate"],1)


if __name__=="__main__":
    unittest.main()
