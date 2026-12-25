"""No-GPU tests for the standalone five-fold YOLO11l experiment."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from ultralytics.nn.modules.head import Detect

from experiments.fivefold.data import (
    CLASS_NAMES, FOLD_NAMES, NucleusCropDataset, read_folds,
    select_partition, collate_crops,
)
from experiments.fivefold.model import adapt_signal_head
from experiments.fivefold.run import checkpoint_meta, verify_resume, performance_options


class FoldDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for fold in FOLD_NAMES:
            folder = self.root / fold
            (folder / "images").mkdir(parents=True)
            (folder / "labels").mkdir()
            (folder / "data.yaml").write_text(
                "nc: 6\nnames: [HER2_cluster3, HER2_cluster6, HER2_cluster12, "
                "'fusion(Her2+Chr17)', 'pink(Chr17)', 'black(Her2)']\n"
            )
            for group, width, height in (("tile_a", 40, 80), ("tile_b", 80, 40), ("tile_c", 120, 60)):
                image = f"{group}__nucleus_0001.png"
                Image.new("RGB", (width, height), (120, 30, 100)).save(folder / "images" / image)
                (folder / "labels" / f"{Path(image).stem}.txt").write_text(
                    "3 0.5 0.5 0.25 0.5\n" if group != "tile_c" else ""
                )

    def test_fixed_subject_folds_and_no_overlap(self):
        folds = read_folds(self.root)
        self.assertEqual(set(folds), set(FOLD_NAMES))
        self.assertEqual(sum(map(len, folds.values())), 15)
        for test in FOLD_NAMES:
            train, val, heldout = select_partition(folds, test)
            self.assertEqual(len(heldout), 3)
            self.assertTrue(all(r.fold == test for r in heldout))
            self.assertTrue(all(r.fold != test for r in train + val))
            self.assertEqual(len(train) + len(val), 12)
            self.assertFalse({r.image for r in train} & {r.image for r in val})
            self.assertFalse(
                {(r.fold, r.group) for r in train}
                & {(r.fold, r.group) for r in val}
            )

    def test_letterbox_preserves_box_geometry_and_empty_labels(self):
        folds = read_folds(self.root)
        samples = NucleusCropDataset(folds[FOLD_NAMES[0]], image_size=256)
        first = samples[0]
        self.assertEqual(tuple(first["image"].shape), (3, 256, 256))
        self.assertEqual(first["signal_boxes"].shape, (1, 4))
        self.assertEqual(first["signal_classes"].tolist(), [3])
        self.assertTrue(torch.allclose(first["signal_boxes"][0, :2], torch.tensor([0.5, 0.5])))
        last = samples[2]
        self.assertEqual(last["signal_boxes"].shape, (0, 4))
        self.assertEqual(last["signal_classes"].shape, (0,))
        batch = collate_crops([first, last])
        self.assertEqual(tuple(batch["images"].shape), (2, 3, 256, 256))

    def test_rejects_incorrect_class_mapping(self):
        folder = self.root / FOLD_NAMES[0]
        (folder / "data.yaml").write_text("nc: 6\nnames: [bad, bad, bad, bad, bad, bad]\n")
        with self.assertRaises(ValueError):
            read_folds(self.root)


class SixClassHeadTests(unittest.TestCase):
    def test_preserves_pretrained_classifier_trunk_and_freezes_nucleus(self):
        class FakeUnified(nn.Module):
            def __init__(self):
                super().__init__()
                self.p2_detection = True
                self.signal_head = Detect(nc=3, ch=(64, 64, 128, 256))
                self.signal_head.stride = torch.tensor([4.0, 8.0, 16.0, 32.0])
                self.nucleus_head = nn.Linear(2, 2)

        model = FakeUnified()
        original_trunk = [id(branch[0]) for branch in model.signal_head.cv3]
        adapt_signal_head(model)
        self.assertEqual(model.signal_head.nc, len(CLASS_NAMES))
        self.assertEqual(model.signal_head.no, 4 * model.signal_head.reg_max + 6)
        self.assertTrue(all(branch[-1].out_channels == 6 for branch in model.signal_head.cv3))
        self.assertEqual([id(branch[0]) for branch in model.signal_head.cv3], original_trunk)
        self.assertFalse(any(p.requires_grad for p in model.nucleus_head.parameters()))

    def test_checkpoint_provenance_is_strict(self):
        class Args:
            dataset_root = Path("/data1/dataset")
            imgsz = 256
            epochs = 50
            batch_size = 8
            lr = 1e-4
            seed = 42
            val_fraction = 0.1

        meta = checkpoint_meta(Args(), FOLD_NAMES[0], "hash")
        self.assertEqual(meta["init_source"], "official_yolo11l_seg_and_detect_pretrained")
        verify_resume(dict(meta), meta)
        bad = {**meta, "fold": FOLD_NAMES[1]}
        with self.assertRaises(RuntimeError):
            verify_resume(bad, meta)

    def test_optional_fused_and_amp_protocol_is_resume_safe(self):
        class Args:
            dataset_root = Path("/data1/dataset")
            imgsz = 256
            epochs = 50
            batch_size = 8
            lr = 1e-4
            seed = 42
            val_fraction = 0.1
            amp_bf16 = False
            fused_adamw = False
            cudnn_benchmark = False
            tf32 = False

        args = Args()
        original = checkpoint_meta(args, FOLD_NAMES[0], "hash")
        self.assertNotIn("performance_options", original)
        verify_resume(dict(original), original)  # Existing old checkpoints.
        self.assertFalse(any(performance_options(args).values()))

        args.fused_adamw = True
        fast = checkpoint_meta(args, FOLD_NAMES[0], "hash")
        self.assertTrue(fast["performance_options"]["fused_adamw"])
        verify_resume(dict(fast), fast)

        with self.assertRaises(RuntimeError):
            verify_resume(dict(original), fast)
        with self.assertRaises(RuntimeError):
            verify_resume(dict(fast), original)


if __name__ == "__main__":
    unittest.main()
