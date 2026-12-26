"""Experiment 11 P2-only attention architecture and runner regressions."""
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from ultralytics.nn.modules.block import C2PSA, SPPF

from scripts.run_p2_attention import ARMS, commands
from scripts.run_p3_attention import commands as p3_commands
from src.model_variants.classifier_transfer import ClassifierTransferYOLO
from src.model_variants.p2_attention import P2AttentionYOLO
from src.model_variants.registry import MODEL_NAMES, ModelConfig, build_model


class Layer(nn.Module):
    def __init__(self, i: int):
        super().__init__()
        self.i = i
        self.f = -1

    def forward(self, x):
        return x


def lightweight_base_init(self, variant="l", p2_detection=True):
    """Synthetic graph: no pretrained downloads or dataset needed."""
    nn.Module.__init__(self)
    self.shared = nn.Sequential(*[Layer(i) for i in range(23)])
    self.shared[9] = SPPF(64, 64, k=5)
    self.shared[10] = C2PSA(64, 64, n=1)
    for i, layer in enumerate(self.shared):
        layer.i = i
        layer.f = -1
    self._p5_refs = (self.shared[9], self.shared[10])
    self.feature_indices = (16, 19, 22)
    self.save = {2, 16, 19, 22}
    self.p2_index = 2
    self.p2_detection = p2_detection
    self.p2_fusion = nn.Conv2d(128, 64, 1)

    conv_wrapper = nn.Module()
    conv_wrapper.conv = nn.Conv2d(64, 64, 1)
    head = nn.Module()
    head.cv2 = nn.ModuleList([nn.Sequential(conv_wrapper)])
    self.nucleus_head = head


class P2AttentionArchitectureTests(unittest.TestCase):
    def test_registers_and_serializes_distinct_variant(self):
        self.assertIn("p2_attention", MODEL_NAMES)
        cfg = ModelConfig(name="p2_attention", size="l", p2_detection=True)
        self.assertEqual(ModelConfig.from_checkpoint({"model_config": cfg.to_dict()}), cfg)
        with self.assertRaises(ValueError):
            ModelConfig("p2_attention", "l", False)
        with patch.object(ClassifierTransferYOLO, "__init__", lightweight_base_init):
            self.assertIsInstance(build_model(cfg), P2AttentionYOLO)

    def test_retains_p5_and_does_not_add_p3_attention(self):
        with patch.object(ClassifierTransferYOLO, "__init__", lightweight_base_init):
            model = P2AttentionYOLO("l", True)
        self.assertIs(model.shared[9], model._p5_refs[0])
        self.assertIs(model.shared[10], model._p5_refs[1])
        self.assertIsInstance(model.shared[9], SPPF)
        self.assertIsInstance(model.shared[10], C2PSA)
        self.assertIsInstance(model.p2_attention, C2PSA)
        self.assertFalse(hasattr(model, "p3_attention"))
        x = torch.randn(1, 64, 4, 4)
        self.assertIs(model.refine_p3(x), x)

    def test_p2_attention_occurs_after_fusion_and_preserves_p3_features(self):
        with patch.object(ClassifierTransferYOLO, "__init__", lightweight_base_init):
            model = P2AttentionYOLO("l", True)
        model.train()
        seen = {}
        hook_a = model.p2_fusion.register_forward_hook(
            lambda module, inputs, output: seen.update(fused=output.detach().clone())
        )
        hook_b = model.p2_attention.register_forward_pre_hook(
            lambda module, inputs: seen.update(attention_input=inputs[0].detach().clone())
        )
        try:
            nuclei, signals = model.extract_features(torch.randn(1, 64, 4, 4))
        finally:
            hook_a.remove()
            hook_b.remove()

        self.assertTrue(torch.equal(seen["fused"], seen["attention_input"]))
        self.assertEqual(len(nuclei), 3)
        self.assertEqual(len(signals), 4)
        self.assertIs(signals[1], nuclei[0])
        self.assertEqual(signals[0].shape, (1, 64, 4, 4))
        signals[0].square().mean().backward()
        gradients = [p.grad for p in model.p2_attention.parameters()]
        self.assertTrue(gradients and all(g is not None for g in gradients))
        self.assertTrue(all(torch.isfinite(g).all().item() for g in gradients))

    def test_fails_when_original_p5_is_changed(self):
        def wrong_base(self, variant="l", p2_detection=True):
            lightweight_base_init(self, variant, p2_detection)
            self.shared[9] = Layer(9)
        with patch.object(ClassifierTransferYOLO, "__init__", wrong_base):
            with self.assertRaises(ValueError):
                P2AttentionYOLO("l", True)


class P2AttentionRunnerTests(unittest.TestCase):
    def test_only_p2_is_default_arm_and_matches_p3_protocol(self):
        self.assertEqual(ARMS, ("control", "p2_attention"))
        p2 = commands("l", "p2_attention", Path("runs/p2"))
        p3 = p3_commands("l", "p3_attention", Path("runs/p3"))
        self.assertEqual(p2["train"][p2["train"].index("--model") + 1], "p2_attention")
        for flag in (
            "--epochs", "--batch-size", "--lr", "--split",
            "--early-stop-patience", "--early-stop-min-delta",
        ):
            self.assertEqual(
                p2["train"][p2["train"].index(flag) + 1],
                p3["train"][p3["train"].index(flag) + 1],
            )
        for arg in ("--p2-detection", "--geom-augment"):
            self.assertIn(arg, p2["train"])
        self.assertNotIn("--init-weights", p2["train"])
        self.assertNotIn("--resume", p2["train"])
        self.assertIn("--profile-vram", p2["smoke"])
        self.assertEqual(p2["evaluate"][p2["evaluate"].index("--batch-size") + 1], "1")

    def test_resume_is_same_run_only(self):
        cmd = commands("l", "p2_attention", Path("runs/p2"), resume=True)["train"]
        self.assertIn("--resume", cmd)
        self.assertNotIn("--init-weights", cmd)
        with self.assertRaises(ValueError):
            commands("x", "p2_attention", Path("runs/invalid"))


if __name__ == "__main__":
    unittest.main()
