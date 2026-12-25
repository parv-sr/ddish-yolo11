"""Ensure torchvision's compiled NMS operators work on the current torch build."""
import unittest

import torch
import torchvision


class CompiledNMSTests(unittest.TestCase):
    def test_torchvision_nms(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

        for device in devices:
            with self.subTest(device=device):
                boxes = torch.tensor(
                    [[0., 0., 10., 10.], [1., 1., 9., 9.], [20., 20., 25., 25.]],
                    device=device,
                )
                scores = torch.tensor([0.95, 0.90, 0.70], device=device)
                kept = torchvision.ops.nms(boxes, scores, 0.5)
                self.assertEqual(kept.tolist(), [0, 2])


if __name__ == "__main__":
    unittest.main()
