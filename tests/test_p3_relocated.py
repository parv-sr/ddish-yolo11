"""Tests for actual P5 removal, P3 blocks, transfer and matched protocol."""
import unittest
from pathlib import Path

import torch
from torch import nn
from ultralytics.nn.modules.block import SPPF, C2PSA

from src.model_variants.registry import ModelConfig, MODEL_NAMES
from src.model_variants.p3_relocated import (
    load_from_classifier_transfer,
    remove_original_p5_blocks,
)
from scripts.run_p3_relocation import commands


class P3RelocationTests(unittest.TestCase):
    def test_registry_and_checkpoint_roundtrip(self):
        self.assertIn("p3_relocated", MODEL_NAMES)
        for size in ("s", "l"):
            with self.subTest(size=size):
                c = ModelConfig("p3_relocated", size, True)
                self.assertEqual(ModelConfig.from_checkpoint({"model_config": c.to_dict()}), c)
        with self.assertRaises(ValueError):
            ModelConfig("p3_relocated", "s", False)

    def test_removes_p5_and_preserves_routing(self):
        layers = [nn.Identity() for _ in range(11)]
        layers[9] = SPPF(64, 64, k=5)
        layers[10] = C2PSA(64, 64, n=1)
        for i, layer in enumerate(layers):
            layer.i = i
            layer.f = -1
        shared = nn.Sequential(*layers)
        remove_original_p5_blocks(shared)
        self.assertIsInstance(shared[9], nn.Identity)
        self.assertIsInstance(shared[10], nn.Identity)
        self.assertEqual((shared[9].i, shared[9].f), (9, -1))
        self.assertEqual((shared[10].i, shared[10].f), (10, -1))
        with self.assertRaises(ValueError):
            remove_original_p5_blocks(shared)

    def test_p3_blocks_are_differentiable(self):
        processor = nn.Sequential(SPPF(64, 64, k=5), C2PSA(64, 64, n=1))
        x = torch.randn(1, 64, 8, 8, requires_grad=True)
        y = processor(x)
        self.assertEqual(y.shape, x.shape)
        y.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_checkpoint_transfer_accepts_implicit_bn_tracking_buffers(self):
        class Dummy(nn.Module):
            def __init__(self):
                super().__init__()
                self.shared = nn.Sequential(*[nn.Identity() for _ in range(11)])
                self.other = nn.Linear(2, 2)
                self.p3_sppf = nn.BatchNorm2d(2)
                self.p3_attention = nn.BatchNorm2d(2)

        model = Dummy()
        new_keys = {
            key for key in model.state_dict()
            if key.startswith(("p3_sppf.", "p3_attention."))
        }
        self.assertTrue(any(key.endswith(".num_batches_tracked") for key in new_keys))
        source = {
            key: value.clone()
            for key, value in model.state_dict().items()
            if key not in new_keys
        }
        source["shared.9.cv1.weight"] = torch.ones(1)
        source["shared.10.cv1.weight"] = torch.ones(1)
        # The new BN counters are omitted without being reported missing.
        load_from_classifier_transfer(model, source)

        broken = dict(source)
        broken.pop("other.weight")
        with self.assertRaises(RuntimeError):
            load_from_classifier_transfer(model, broken)

    def test_checkpoint_transfer_only_drops_old_p5_and_adds_new_p3(self):
        class Dummy(nn.Module):
            def __init__(self):
                super().__init__()
                self.shared = nn.Sequential(*[nn.Identity() for _ in range(11)])
                self.other = nn.Linear(2, 2)
                self.p3_sppf = nn.Linear(2, 2)
                self.p3_attention = nn.Linear(2, 2)
        model = Dummy()
        source = {k: v.clone() for k, v in model.state_dict().items()
                  if not k.startswith(("p3_sppf.", "p3_attention."))}
        source["shared.9.cv1.weight"] = torch.ones(1)
        source["shared.10.cv1.weight"] = torch.ones(1)
        load_from_classifier_transfer(model, source)
        source["unexpected_elsewhere"] = torch.ones(1)
        with self.assertRaises(RuntimeError):
            load_from_classifier_transfer(model, source)


class PairedRunnerTests(unittest.TestCase):
    def test_matched_runs(self):
        source = Path("runs/experiment_06_yolo11s/best.pt")
        for size in ("s", "l"):
            control = commands(size, "control", source, Path("runs/control"))
            relocate = commands(size, "p3_relocated", source, Path("runs/relocate"))
            for flag in ("--epochs", "--batch-size", "--lr", "--split"):
                a = control["train"]
                b = relocate["train"]
                self.assertEqual(a[a.index(flag) + 1], b[b.index(flag) + 1])
            self.assertIn("--init-weights", control["train"])
            self.assertIn("--init-weights", relocate["train"])
            self.assertEqual(control["train"][-1], str(source))
            self.assertEqual(relocate["train"][-1], str(source))
            self.assertEqual(control["train"][control["train"].index("--model")+1], "classifier_transfer")
            self.assertEqual(relocate["train"][relocate["train"].index("--model")+1], "p3_relocated")
            for name in ("control", "p3_relocated"):
                eval_cmd = (control if name == "control" else relocate)["evaluate"]
                self.assertEqual(eval_cmd[eval_cmd.index("--batch-size")+1], "1")

    def test_unknown_arm(self):
        with self.assertRaises(ValueError):
            commands("s", "bad", Path("base.pt"), Path("out"))


if __name__ == "__main__":
    unittest.main()
