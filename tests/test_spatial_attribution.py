import unittest
import numpy as np
from experiments.experiment_21_spatial_attribution.run import (
    Attribution, make_region, memberships, polygon_contains, contains,
)


class SpatialAttributionTests(unittest.TestCase):
    def test_polygon_concavity_and_boundary(self):
        polygon = [0,0,10,0,10,3,3,3,3,10,0,10]
        p = np.array([[1,1],[8,8],[3,6],[10,3],[11,3]],float)
        self.assertEqual(polygon_contains(p,polygon).tolist(),[True,False,True,True,False])

    def test_intersections_and_no_double_count(self):
        regions = [
            make_region({"id":1,"segmentation":[[0,0,10,0,10,10,0,10]]},"Nucleus"),
            make_region({"id":2,"bbox":[5,5,10,10],"segmentation":[]},"exclude"),
            make_region({"id":3,"bbox":[6,6,1,1]},"HER2_cluster3"),
            make_region({"id":4,"bbox":[5,5,10,10]},"exclude"),
        ]
        flags,subtypes = memberships(np.array([[1,1],[6,6],[12,12],[20,20]]),regions)
        a = Attribution()
        a.update(flags,subtypes)
        r = a.summarize(["exclude","Nucleus","HER2_cluster3"])
        self.assertEqual(r["total"],4)
        self.assertEqual(r["marginal"]["exclusion"]["n"],2)
        self.assertEqual(r["raw_category_overlap"]["exclude"]["n"],2)
        self.assertEqual(r["exclusive_intersections"]["nucleus+exclusion+cluster"]["n"],1)
        self.assertEqual(r["exclusive_intersections"]["outside_all"]["n"],1)
        self.assertEqual(sum(v["n"] for v in r["exclusive_intersections"].values()),4)

    def test_rle_lookup(self):
        mask = np.zeros((256,256),bool)
        mask[2,3] = True
        r = {"geometry":"rle_mask","data":mask}
        self.assertEqual(contains(np.array([[3.9,2.1],[2,3],[256,2]]),r).tolist(),[True,False,False])

    def test_empty(self):
        a = Attribution()
        flags,subtypes = memberships(np.empty((0,2)),[])
        a.update(flags,subtypes)
        self.assertIsNone(a.summarize([])["marginal"]["nucleus"]["fraction"])


if __name__ == "__main__":
    unittest.main()
