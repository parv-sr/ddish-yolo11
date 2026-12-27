"""No GPU or checkpoint downloads required; run via python -m unittest."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from ultralytics.nn.modules.head import Detect

from experiments.experiment_13_p3_heldout.data import (
    CLASS_NAMES, FOLD_NAMES, make_partition,
)
from experiments.experiment_13_p3_heldout.model import adapt_head
from experiments.experiment_13_p3_heldout.run import (
    content_bounds, parse_args, protocol, restore_boxes, verify_protocol,
)
from experiments.fivefold.data import NucleusCropDataset


class PartitionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "raw"
        for subject in FOLD_NAMES:
            folder = self.root / subject
            (folder / "images").mkdir(parents=True)
            (folder / "labels").mkdir()
            (folder / "data.yaml").write_text(
                "nc: 6\nnames: [HER2_cluster3, HER2_cluster6, HER2_cluster12, "
                "'fusion(Her2+Chr17)', 'pink(Chr17)', 'black(Her2)']\n", encoding="utf-8")
            for group, labels in (
                ("tile_a", "5 0.05 0.5 0.2 0.2\n4 0.5 0.5 0.2 0.2\n"
                 "3 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n"),
                ("tile_b", "1 0.5 0.5 0.2 0.2\n2 0.5 0.5 0.2 0.2\n"),
                ("tile_c", ""),
            ):
                stem = group + "__nucleus_001"
                Image.new("RGB", (80, 40), (100, 20, 80)).save(
                    folder / "images" / (stem + ".png"))
                (folder / "labels" / (stem + ".txt")).write_text(labels, encoding="utf-8")

    def test_remap_clip_and_preserve_background(self):
        splits, manifest = make_partition(self.root)
        self.assertEqual([len(splits[k]) for k in ("train", "valid", "test")], [8, 4, 3])
        self.assertEqual(manifest["classes"], list(CLASS_NAMES))
        test = splits["test"]
        self.assertEqual(test[0].classes, (0, 1, 2, 3))
        self.assertAlmostEqual(test[0].boxes[0][0], .075)
        self.assertAlmostEqual(test[0].boxes[0][2], .15)
        self.assertEqual(test[1].classes, ())
        self.assertEqual(test[2].classes, ())
        self.assertEqual(manifest["test"]["clipped_boxes"], 1)
        self.assertEqual(manifest["test"]["objects_per_class"], [1, 1, 1, 1])
        self.assertEqual(manifest["test"]["empty_images"], 2)
        self.assertEqual(manifest["test"]["omitted_annotations"], {"1": 1, "2": 1})
        self.assertTrue(all(r.fold == "50217_SK" for r in test))
        train_groups = {(r.fold, r.group) for r in splits["train"]}
        valid_groups = {(r.fold, r.group) for r in splits["valid"]}
        self.assertFalse(train_groups & valid_groups)
        self.assertFalse(any(r.fold == "50217_SK" for r in splits["train"] + splits["valid"]))

    def test_manifest_detects_changed_source_bytes(self):
        _, manifest = make_partition(self.root)
        reference = self.root.parent / "reference.json"
        reference.write_text(json.dumps(manifest), encoding="utf-8")
        make_partition(self.root, reference)
        label = self.root / "50217_SK/labels/tile_c__nucleus_001.txt"
        label.write_text("5 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest differs"):
            make_partition(self.root, reference)

    def test_letterbox_roundtrip(self):
        splits, _ = make_partition(self.root)
        record = splits["test"][0]
        sample = NucleusCropDataset([record], image_size=256)[0]
        box = sample["signal_boxes"][0] * 256
        xyxy = torch.cat((box[:2] - box[2:] / 2, box[:2] + box[2:] / 2)).reshape(1, 4)
        torch.testing.assert_close(
            restore_boxes(xyxy, content_bounds(record, 256)),
            torch.tensor([[0., 16., 12., 24.]]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            restore_boxes(torch.tensor([[-1., 0., 300., 256.]]), content_bounds(record, 256)),
            torch.tensor([[0., 0., 80., 40.]]))


class ModelAndProtocolTests(unittest.TestCase):
    def test_four_class_head(self):
        class Fake(nn.Module):
            def __init__(self):
                super().__init__()
                self.p2_detection = True
                self.signal_head = Detect(nc=3, ch=(64, 64, 128, 256))
                self.signal_head.stride = torch.tensor([4., 8., 16., 32.])
                self.nucleus_head = nn.Linear(2, 2)
        model = Fake()
        original = [branch[0] for branch in model.signal_head.cv3]
        adapt_head(model)
        self.assertEqual(model.signal_head.nc, 4)
        self.assertEqual(model.signal_head.no, 4 * model.signal_head.reg_max + 4)
        self.assertTrue(all(branch[-1].out_channels == 4 for branch in model.signal_head.cv3))
        self.assertEqual(original, [branch[0] for branch in model.signal_head.cv3])
        self.assertFalse(any(p.requires_grad for p in model.nucleus_head.parameters()))

    def test_protocol(self):
        a = parse_args(["--dataset-root", "data"])
        self.assertEqual(a.epochs, 200)
        self.assertEqual(a.patience, 30)
        self.assertEqual(a.imgsz, 256)
        b = parse_args(["--dataset-root", "data", "--batch-size", "4"])
        verify_protocol(protocol(a, {}), protocol(a, {}))
        with self.assertRaisesRegex(ValueError, "protocol"):
            verify_protocol(protocol(a, {}), protocol(b, {}))
        with self.assertRaises(SystemExit):
            parse_args(["--dataset-root", "data", "--benchmark-steps", "10", "--resume"])


if __name__ == "__main__":
    unittest.main()
