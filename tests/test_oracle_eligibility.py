import unittest
import numpy as np
from experiments.experiment_22_oracle_eligibility.run import policies, spatial_context


def box(x,y):
    return [x-0.5,y-0.5,x+0.5,y+0.5]


def region(group,name,x,y,w,h):
    return {"group":group,"name":name,"geometry":"bbox","data":[x,y,w,h]}


class OracleTests(unittest.TestCase):
    def test_exclusion_and_two_colours(self):
        regions = [region("nucleus","Nucleus",0,0,10,10),
                   region("nucleus","Nucleus",20,20,10,10),
                   region("exclusion","exclude_stromal_cell",7,7,2,2)]
        boxes = np.array([box(2,2),box(3,3),box(8,8),box(22,22),box(40,40)])
        labels = np.array([0,1,0,2,1])
        masks = policies(spatial_context(boxes,regions),labels,np.ones(5,bool))
        self.assertEqual(masks["reject_any_exclusion"].tolist(),[True,True,False,True,True])
        self.assertEqual(masks["unique_nucleus_two_colours"].tolist(),[True,True,False,False,False])

    def test_low_confidence_cannot_activate_cell(self):
        regions = [region("nucleus","Nucleus",0,0,10,10)]
        boxes = np.array([box(2,2),box(3,3)])
        masks = policies(spatial_context(boxes,regions),np.array([0,1]),np.array([True,False]))
        self.assertFalse(masks["unique_nucleus_two_colours"].any())

    def test_overlapping_nuclei_and_empty(self):
        regions = [region("nucleus","Nucleus",0,0,10,10),
                   region("nucleus","Nucleus",0,0,10,10)]
        masks = policies(spatial_context(np.array([box(2,2)]),regions),np.array([0]),np.ones(1,bool))
        self.assertTrue(masks["inside_nucleus"][0])
        self.assertFalse(masks["unique_nucleus_no_exclusion"][0])
        masks = policies(spatial_context(np.empty((0,4)),[]),np.empty(0,int),np.empty(0,bool))
        self.assertTrue(all(len(v)==0 for v in masks.values()))


if __name__=="__main__":
    unittest.main()
