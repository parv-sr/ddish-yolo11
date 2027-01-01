import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiments.experiment_26_structural_segmentation.data import (
    ORIGINAL_MASK_CLASSES, MASK_CLASSES, CLASS_MAP, remap_instances, prepare,
    original_clinical_mask_labels,
)
from experiments.experiment_26_structural_segmentation.model import expand_mask_head
from experiments.experiment_26_structural_segmentation.evaluation import prediction_rules
from src.losses import prepare_targets


class StructuralSegmentationTests(unittest.TestCase):
    def test_remap_all_original_classes(self):
        expected = {"Nucleus":0,"exclude_stromal_cell":1,"exclude_overlapping_cells":2,
                    "exclude_signal_on_periphery":3,"exclude_single_red_signal":0,
                    "exclude_single_black_signal":0,"exclude_overlapping_red_signals":0}
        self.assertEqual(CLASS_MAP,expected)
        regions = [{"name":n} for n in ORIGINAL_MASK_CLASSES]
        boxes = [[i,0,10,10] for i in range(7)]
        original = list(zip(range(7),boxes,regions))
        mapped = remap_instances(original)
        self.assertEqual([c for c,_,_ in mapped],[expected[n] for n in ORIGINAL_MASK_CLASSES])
        self.assertEqual([c for c,_,_ in original],list(range(7)))
        for (_,b,r),(_,ob,ore) in zip(mapped,original,strict=True):
            self.assertIs(b,ob)
            self.assertIs(r,ore)
        self.assertEqual(original_clinical_mask_labels({"mask_instances":mapped}).tolist(),
                         [int(n!="Nucleus") for n in ORIGINAL_MASK_CLASSES])

    def test_prepare_keeps_corrected_gt(self):
        gt = (np.array([[1,1,2,2]]),np.array([0]))
        regions = [{"name":n} for n in ORIGINAL_MASK_CLASSES]
        record = {"eligible_gt":gt,"regions":regions,
                  "mask_instances":[(i,[0,0,5,5],r) for i,r in enumerate(regions)]}
        counts = dict.fromkeys(ORIGINAL_MASK_CLASSES,1)
        audit = {"train":{"mask_instances":counts,"eligible_signal_gt":[1,0,0]}}
        with patch("experiments.experiment_26_structural_segmentation.data.prepare_original",
                   return_value=({"train":[record]},{"fingerprint":"test"},audit)):
            splits,manifest,result = prepare(None)
        self.assertIs(splits["train"][0]["eligible_gt"],gt)
        self.assertIs(splits["train"][0]["regions"],regions)
        self.assertEqual(result["train"]["mask_instances"],dict(zip(MASK_CLASSES,[4,1,1,1])))
        self.assertEqual(result["train"]["original_mask_instances"],counts)
        self.assertEqual(result["train"]["eligible_signal_gt"],[1,0,0])
        self.assertEqual(manifest,{"fingerprint":"test"})

    def test_expand_four_classes(self):
        head = SimpleNamespace(nc=1,nl=3,reg_max=16,stride=torch.tensor([8.,16.,32.]),
                               cv3=nn.ModuleList(nn.Sequential(nn.Conv2d(4,1,1)) for _ in range(3)))
        expand_mask_head(head)
        self.assertEqual(head.nc,4)
        self.assertEqual(head.no,68)
        for branch,stride in zip(head.cv3,head.stride):
            self.assertEqual(branch[-1].out_channels,4)
            torch.testing.assert_close(branch[-1].bias,
                torch.full((4,),np.log(5./4./(256/float(stride))**2),dtype=branch[-1].bias.dtype))

    def test_targets_and_filtering(self):
        target={"nucleus_boxes":torch.zeros(4,4),"nucleus_masks":torch.zeros(4,4,4),
                "nucleus_classes":torch.tensor([0,1,2,3])}
        self.assertEqual(prepare_targets([target],"nuclei","cpu")["cls"].flatten().tolist(),[0.,1.,2.,3.])
        masks=np.zeros((5,256,256),bool)
        masks[0,:20,:20]=True
        masks[1,6:9,6:9]=True
        masks[2,10:13,10:13]=True
        masks[3,14:17,14:17]=True
        masks[4,30:40,30:40]=True
        boxes=np.array([[1,1,3,3],[3,3,5,5],[6,6,8,8],[10,10,12,12],
                        [14,14,16,16],[31,31,33,33],[50,50,52,52]],float)
        rules=prediction_rules(boxes,np.ones(len(boxes)),masks,np.array([0,1,2,3,0]))
        self.assertEqual(rules["predicted_exclusion"].tolist(),[True,True,False,False,False,True,True])
        self.assertEqual(rules["predicted_combined"].tolist(),[True,True,False,False,False,True,False])
        self.assertEqual(rules["predicted_minimum_two_signals"].tolist(),[True,True,False,False,False,False,False])


if __name__=="__main__":
    unittest.main()
