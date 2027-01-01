import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiments.experiment_25_binary_segmentation.data import (
    ORIGINAL_MASK_CLASSES, binary_class, pool_instances, prepare,
)
from experiments.experiment_25_binary_segmentation.model import expand_mask_head
from experiments.experiment_25_binary_segmentation.evaluation import prediction_rules
from src.losses import prepare_targets


class BinarySegmentationTests(unittest.TestCase):
    def test_pool_all_reasons_without_changing_geometry(self):
        regions = [{"name": name} for name in ORIGINAL_MASK_CLASSES]
        boxes = [[i, 0, 10, 10] for i in range(7)]
        original = list(zip(range(7), boxes, regions))
        pooled = pool_instances(original)
        self.assertEqual([c for c, _, _ in pooled], [0,1,1,1,1,1,1])
        self.assertEqual([c for c, _, _ in original], list(range(7)))
        for (_, b, r), (_, ob, ore) in zip(pooled, original, strict=True):
            self.assertIs(b, ob)
            self.assertIs(r, ore)
        with self.assertRaises(ValueError):
            binary_class(7)

    def test_prepare_preserves_gt_and_original_counts(self):
        gt = (np.array([[1,1,2,2]]), np.array([0]))
        regions = [{"name":name} for name in ORIGINAL_MASK_CLASSES]
        record = {"eligible_gt":gt, "regions":regions,
                  "mask_instances":[(i,[0,0,5,5],r) for i,r in enumerate(regions)]}
        counts = dict.fromkeys(ORIGINAL_MASK_CLASSES,1)
        original_audit = {"train":{"mask_instances":counts,"eligible_signal_gt":[1,0,0]}}
        with patch("experiments.experiment_25_binary_segmentation.data.prepare_original",
                   return_value=({"train":[record]},{"fingerprint":"test"},original_audit)):
            splits, manifest, audit = prepare(None)
        self.assertIs(splits["train"][0]["eligible_gt"],gt)
        self.assertIs(splits["train"][0]["regions"],regions)
        self.assertEqual(audit["train"]["mask_instances"],{"Nucleus":1,"Excluded":6})
        self.assertEqual(audit["train"]["original_mask_instances"],counts)
        self.assertEqual(audit["train"]["eligible_signal_gt"],[1,0,0])
        self.assertEqual(manifest,{"fingerprint":"test"})

    def test_expansion(self):
        head = SimpleNamespace(nc=1,nl=3,reg_max=16,stride=torch.tensor([8.,16.,32.]),
                               cv3=nn.ModuleList(nn.Sequential(nn.Conv2d(4,1,1)) for _ in range(3)))
        with torch.no_grad():
            for b in head.cv3:
                b[-1].weight.fill_(42.)
                b[-1].bias.fill_(42.)
        expand_mask_head(head)
        self.assertEqual(head.nc,2)
        self.assertEqual(head.no,66)
        for b,stride in zip(head.cv3,head.stride):
            self.assertEqual(b[-1].out_channels,2)
            self.assertFalse((b[-1].weight==42.).any())
            torch.testing.assert_close(b[-1].bias,torch.full((2,),np.log(5./2./(256/float(stride))**2)))

    def test_binary_targets_and_gate(self):
        target = {"nucleus_boxes":torch.zeros(2,4),"nucleus_masks":torch.zeros(2,4,4),
                  "nucleus_classes":torch.tensor([0,1])}
        self.assertEqual(prepare_targets([target],"nuclei","cpu")["cls"].flatten().tolist(),[0.,1.])
        masks = np.zeros((2,256,256),bool)
        masks[0,:10,:10] = True
        masks[1,7:10,7:10] = True
        b = np.array([[1,1,3,3],[3,3,5,5],[7,7,9,9],[20,20,22,22]],float)
        rules = prediction_rules(b,np.ones(4),masks,np.array([0,1]))
        self.assertEqual(rules["predicted_exclusion"].tolist(),[True,True,False,True])
        self.assertEqual(rules["predicted_combined"].tolist(),[True,True,False,False])
        self.assertEqual(rules["predicted_minimum_two_signals"].tolist(),[True,True,False,False])


if __name__=="__main__":
    unittest.main()
