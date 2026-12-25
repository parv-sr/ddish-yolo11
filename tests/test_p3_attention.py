"""Tests for add-only P3 attention trained from official YOLO11 weights."""
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from ultralytics.nn.modules.block import C2PSA, SPPF

from src.model_variants.classifier_transfer import ClassifierTransferYOLO
from src.model_variants.p3_attention import P3AttentionYOLO
from src.model_variants.registry import MODEL_NAMES, ModelConfig
from scripts.run_p3_attention import ARMS, SIZES, commands


def lightweight_base_init(self, variant="s", p2_detection=True):
    """Synthetic lightweight YOLO11 neck; no downloads required."""
    nn.Module.__init__(self)
    self.shared = nn.Sequential(*[nn.Identity() for _ in range(23)])
    self.shared[9] = SPPF(64, 64, k=5)
    self.shared[10] = C2PSA(64, 64, n=1)
    self._p5_refs = (self.shared[9], self.shared[10])
    self.feature_indices = (16, 19, 22)

    conv_wrapper = nn.Module()
    conv_wrapper.conv = nn.Conv2d(64, 64, 1)
    head = nn.Module()
    head.cv2 = nn.ModuleList([nn.Sequential(conv_wrapper)])
    self.nucleus_head = head


class AddOnlyP3AttentionTests(unittest.TestCase):
    def test_model_config_roundtrip(self):
        self.assertIn("p3_attention", MODEL_NAMES)
        for size in ("s", "l"):
            with self.subTest(size=size):
                cfg = ModelConfig("p3_attention", size, True)
                self.assertEqual(ModelConfig.from_checkpoint({"model_config": cfg.to_dict()}), cfg)
        with self.assertRaises(ValueError):
            ModelConfig("p3_attention", "s", False)

    def test_preserves_original_p5_modules_and_p3_gradients(self):
        with patch.object(ClassifierTransferYOLO, "__init__", lightweight_base_init):
            model = P3AttentionYOLO("s", True)
        self.assertIs(model.shared[9], model._p5_refs[0])
        self.assertIs(model.shared[10], model._p5_refs[1])
        self.assertIsInstance(model.shared[9], SPPF)
        self.assertIsInstance(model.shared[10], C2PSA)
        self.assertIsInstance(model.p3_attention, C2PSA)
        x = torch.randn(1, 64, 8, 8, requires_grad=True)
        y = model.refine_p3(x)
        self.assertEqual(y.shape, x.shape)
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(any(p.grad is not None for p in model.p3_attention.parameters()))

    def test_fails_if_original_p5_is_missing(self):
        def wrong_base(self, variant="s", p2_detection=True):
            lightweight_base_init(self, variant, p2_detection)
            self.shared[9] = nn.Identity()
        with patch.object(ClassifierTransferYOLO, "__init__", wrong_base):
            with self.assertRaises(ValueError):
                P3AttentionYOLO("s", True)


class FreshPretrainedRunnerTests(unittest.TestCase):
    def test_comparison_is_matched_and_never_uses_ddish_best(self):
        self.assertEqual(SIZES, ("s", "l"))
        self.assertEqual(ARMS, ("control", "p3_attention"))
        for size in SIZES:
            control = commands(size, "control", Path("runs/control"))
            attention = commands(size, "p3_attention", Path("runs/attention"))
            for flag in (
                "--epochs", "--batch-size", "--lr", "--split",
                "--early-stop-patience", "--early-stop-min-delta",
            ):
                a, b = control["train"], attention["train"]
                self.assertEqual(a[a.index(flag) + 1], b[b.index(flag) + 1])
            self.assertEqual(
                attention["train"][attention["train"].index("--epochs") + 1], "200"
            )
            self.assertEqual(
                attention["train"][attention["train"].index("--early-stop-patience") + 1], "30"
            )
            self.assertEqual(
                attention["train"][attention["train"].index("--early-stop-min-delta") + 1], "0.001"
            )
            for arm in (control, attention):
                train = arm["train"]
                self.assertNotIn("--init-weights", train)
                self.assertNotIn("--resume", train)
                self.assertIn("--p2-detection", train)
                self.assertIn("--geom-augment", train)
                evaluation = arm["evaluate"]
                self.assertEqual(evaluation[evaluation.index("--batch-size") + 1], "1")
            self.assertEqual(
                control["train"][control["train"].index("--model") + 1], "classifier_transfer"
            )
            self.assertEqual(
                attention["train"][attention["train"].index("--model") + 1], "p3_attention"
            )

    def test_resume_is_own_checkpoint_only(self):
        cmd = commands("s", "p3_attention", Path("runs/attention"), resume=True)["train"]
        self.assertIn("--resume", cmd)
        self.assertNotIn("--init-weights", cmd)
        with self.assertRaises(ValueError):
            commands("x", "p3_attention", Path("runs/invalid"))


if __name__ == "__main__":
    unittest.main()
