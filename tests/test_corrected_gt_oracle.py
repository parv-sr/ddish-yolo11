import unittest

import numpy as np

from experiments.experiment_19_confidence_sweep.run import Sweep, report
from experiments.experiment_14_full_patches.data import CLASS_NAMES
from experiments.experiment_22_oracle_eligibility.run import spatial_context, policies, GTAudit
from experiments.experiment_23_corrected_gt_oracle.run import eligible_truth, correction_summary


class CorrectedGTTests(unittest.TestCase):
    def test_only_exclusion_removes_gt_and_preserves_input(self):
        boxes = np.array([[1,1,3,3],[6,6,8,8],[20,20,22,22],[12,12,14,14]],float)
        labels = np.array([0,1,2,0])
        regions = [
            {"group":"nucleus","name":"Nucleus","geometry":"bbox","data":[0,0,10,10]},
            {"group":"exclusion","name":"exclude_stromal_cell","geometry":"polygon",
             "data":[[5,5,9,5,9,9,5,9]]},
            {"group":"cluster","name":"HER2_cluster3","geometry":"bbox","data":[11,11,5,5]},
        ]
        context = spatial_context(boxes, regions)
        b,c = eligible_truth(boxes,labels,context)
        np.testing.assert_array_equal(b,boxes[[0,2,3]])
        np.testing.assert_array_equal(c,labels[[0,2,3]])
        self.assertEqual(len(boxes),4)
        audit = GTAudit()
        audit.update(context,labels)
        stats = correction_summary(audit.finish([r["name"] for r in regions]))
        self.assertEqual(stats["all"]["retained"],3)
        self.assertEqual(stats["all"]["removed"],1)

    def test_rematching_same_corrected_gt(self):
        boxes = np.array([[1,1,3,3],[20,20,22,22]],float)
        labels = np.array([0,0])
        scores = np.array([.9,.8])
        regions = [{"group":"exclusion","name":"exclude_stromal_cell","geometry":"bbox","data":[0,0,5,5]}]
        ctx = spatial_context(boxes,regions)
        gt,gl = eligible_truth(boxes,labels,ctx)
        masks = policies(ctx,labels,scores>=.25)
        for name,expected_fp in (("baseline",1),("reject_any_exclusion",0)):
            acc = Sweep()
            keep = masks[name]
            acc.update((boxes[keep],scores[keep],labels[keep]),gt,gl)
            result = report(acc.finish(),dict.fromkeys(CLASS_NAMES,.25))
            self.assertEqual(result["totals"],{"gt":1,"tp":1,"fp":expected_fp,"fn":0})

    def test_empty(self):
        b,c = eligible_truth(np.empty((0,4)),np.empty(0,int),spatial_context(np.empty((0,4)),[]))
        self.assertEqual(b.shape,(0,4))
        self.assertEqual(c.shape,(0,))


if __name__ == "__main__":
    unittest.main()
