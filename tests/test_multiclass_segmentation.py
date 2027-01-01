import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from experiments.experiment_24_multiclass_segmentation.model import expand_mask_head
from experiments.experiment_24_multiclass_segmentation.evaluation import prediction_rules
from src.losses import prepare_targets


class MulticlassTests(unittest.TestCase):
    def test_expansion_initializes_all_seven_rows(self):
        head = SimpleNamespace(nc=1,nl=3,reg_max=16,stride=torch.tensor([8.,16.,32.]),
                               cv3=nn.ModuleList(nn.Sequential(nn.Conv2d(4,1,1)) for _ in range(3)))
        with torch.no_grad():
            for branch in head.cv3:
                branch[-1].weight.fill_(42.)
                branch[-1].bias.fill_(42.)
        expand_mask_head(head)
        self.assertEqual(head.nc,7)
        self.assertEqual(head.no,71)
        for b,stride in zip(head.cv3,head.stride):
            self.assertEqual(b[-1].out_channels,7)
            self.assertTrue(torch.isfinite(b[-1].weight).all())
            self.assertFalse((b[-1].weight == 42.).any())
            expected = np.log(5./7./(256/float(stride))**2)
            torch.testing.assert_close(b[-1].bias,torch.full((7,),expected,dtype=b[-1].bias.dtype))

    def test_mask_labels_and_legacy_default(self):
        target = {"nucleus_boxes":torch.zeros(2,4),"nucleus_masks":torch.zeros(2,4,4),"nucleus_classes":torch.tensor([0,6])}
        self.assertEqual(prepare_targets([target],"nuclei","cpu")["cls"].flatten().tolist(),[0.,6.])
        del target["nucleus_classes"]
        self.assertEqual(prepare_targets([target],"nuclei","cpu")["cls"].flatten().tolist(),[0.,0.])

    def test_minimum_two_uses_objects_not_colours(self):
        masks = np.zeros((4,256,256),bool)
        masks[0,:10,:10] = True
        masks[1,20:30,20:30] = True
        masks[2,40:50,40:50] = True
        masks[3,7:10,7:10] = True
        b = np.array([[1,1,3,3],[3,3,5,5],[7,7,9,9],[21,21,23,23],[41,41,43,43],[44,44,46,46]],float)
        s = np.array([.9,.8,.9,.9,.9,.1])
        r = prediction_rules(b,s,masks,np.array([0,0,0,3]))
        self.assertEqual(r["predicted_combined"].tolist(),[True,True,False,True,True,True])
        self.assertEqual(r["predicted_minimum_two_signals"].tolist(),[True,True,False,False,False,False])

    def test_empty_masks(self):
        r = prediction_rules(np.array([[1,1,3,3]]),np.array([.9]),np.zeros((0,256,256),bool),np.empty(0,int))
        self.assertTrue(r["predicted_exclusion"][0])
        self.assertFalse(r["predicted_combined"][0])


if __name__=="__main__":
    unittest.main()
