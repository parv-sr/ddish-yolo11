"""Experiment 12: joint P2/P3 attention architecture and matched-run checks.

Synthetic backbone/neck tests avoid downloading official YOLO11 weights.
The real-data smoke test is run with:
    python -m scripts.run_p2_p3_attention --smoke-only
"""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from ultralytics.nn.modules.block import C2PSA, SPPF

from scripts.run_p2_p3_attention import ARMS, SIZES, commands
from scripts.run_p3_attention import commands as p3_commands
from scripts.run_p2_attention import commands as p2_commands
from src.model_variants.classifier_transfer import ClassifierTransferYOLO
from src.model_variants.p2_p3_attention import P2P3AttentionYOLO
from src.model_variants.registry import MODEL_NAMES, ModelConfig, build_model


class PassThrough(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.i = i
        self.f = -1

    def forward(self, x):
        return x


def synthetic_base_init(self, variant="l", p2_detection=True):
    nn.Module.__init__(self)
    self.shared = nn.Sequential(*[PassThrough(i) for i in range(23)])
    self.shared[9] = SPPF(128, 128, k=5)
    self.shared[10] = C2PSA(128, 128, n=1, e=0.5)
    for index, layer in enumerate(self.shared):
        layer.i = index
        layer.f = -1
    self._pretrained_p5_refs = (self.shared[9], self.shared[10])
    self.feature_indices = (16, 19, 22)
    self.p2_index = 2
    self.p2_detection = p2_detection
    self.save = {2, 16, 19, 22}
    self.p2_fusion = nn.Conv2d(256, 128, 1)

    conv_wrapper = nn.Module()
    conv_wrapper.conv = nn.Conv2d(128, 128, 1)
    head = nn.Module()
    head.cv2 = nn.ModuleList([nn.Sequential(conv_wrapper)])
    self.nucleus_head = head


class CombinedAttentionArchitectureTests(unittest.TestCase):
    def test_config_and_factory_roundtrip(self):
        self.assertIn("p2_p3_attention", MODEL_NAMES)
        for size in ("s", "l"):
            with self.subTest(size=size):
                config = ModelConfig("p2_p3_attention", size, True)
                self.assertEqual(ModelConfig.from_checkpoint({"model_config": config.to_dict()}), config)
        with self.assertRaises(ValueError):
            ModelConfig("p2_p3_attention", "l", False)
        with patch.object(ClassifierTransferYOLO, "__init__", synthetic_base_init):
            model = build_model(ModelConfig("p2_p3_attention", "l", True))
        self.assertIsInstance(model, P2P3AttentionYOLO)

    def test_both_attention_blocks_preserve_pretrained_p5(self):
        with patch.object(ClassifierTransferYOLO, "__init__", synthetic_base_init):
            model = P2P3AttentionYOLO("l", True)
        self.assertIs(model.shared[9], model._pretrained_p5_refs[0])
        self.assertIs(model.shared[10], model._pretrained_p5_refs[1])
        self.assertIsInstance(model.shared[9], SPPF)
        self.assertIsInstance(model.shared[10], C2PSA)
        self.assertIsInstance(model.p3_attention, C2PSA)
        self.assertIsInstance(model.p2_attention, C2PSA)
        self.assertIsNot(model.p3_attention, model.p2_attention)

    def test_refinement_order_multiscale_features_and_gradients(self):
        with patch.object(ClassifierTransferYOLO, "__init__", synthetic_base_init):
            model = P2P3AttentionYOLO("l", True)
        model.train()

        events = []
        captured = {}

        def capture_p3(module, inputs, output):
            events.append("p3")

        def capture_fusion(module, inputs, output):
            events.append("fusion")
            captured["fused"] = output.detach().clone()

        def capture_p2(module, inputs):
            events.append("p2")
            captured["attention_input"] = inputs[0].detach().clone()

        hooks = [
            model.p3_attention.register_forward_hook(capture_p3),
            model.p2_fusion.register_forward_hook(capture_fusion),
            model.p2_attention.register_forward_pre_hook(capture_p2),
        ]
        try:
            nucleus_features, signal_features = model.extract_features(torch.randn(1, 128, 4, 4))
        finally:
            for hook in hooks:
                hook.remove()

        self.assertEqual(events, ["p3", "fusion", "p2"])
        self.assertTrue(torch.equal(captured["fused"], captured["attention_input"]))
        self.assertEqual(len(nucleus_features), 3)
        self.assertEqual(len(signal_features), 4)
        self.assertIs(signal_features[1], nucleus_features[0])
        self.assertEqual(signal_features[0].shape, (1, 128, 4, 4))

        signal_features[0].square().mean().backward()
        for name in ("p3_attention", "p2_attention"):
            grads = [parameter.grad for parameter in getattr(model, name).parameters()]
            self.assertTrue(grads, name)
            self.assertTrue(all(grad is not None for grad in grads), name)
            self.assertTrue(all(torch.isfinite(grad).all().item() for grad in grads), name)

    def test_refuses_relocated_or_missing_pretrained_p5(self):
        def bad_base(self, variant="l", p2_detection=True):
            synthetic_base_init(self, variant, p2_detection)
            self.shared[10] = PassThrough(10)

        with patch.object(ClassifierTransferYOLO, "__init__", bad_base):
            with self.assertRaises(ValueError):
                P2P3AttentionYOLO("l", True)


class CombinedAttentionRunnerTests(unittest.TestCase):
    def test_trains_only_joint_arm_and_matches_prior_protocol(self):
        self.assertEqual(SIZES, ("s", "l"))
        self.assertEqual(ARMS, ("p2_p3_attention",))
        joint = commands("l", "p2_p3_attention", Path("runs/joint"))
        p3 = p3_commands("l", "p3_attention", Path("runs/p3"))
        p2 = p2_commands("l", "p2_attention", Path("runs/p2"))

        self.assertEqual(joint["train"][joint["train"].index("--model") + 1], "p2_p3_attention")
        for other in (p2, p3):
            for flag in (
                "--epochs", "--batch-size", "--lr", "--split",
                "--early-stop-patience", "--early-stop-min-delta",
            ):
                self.assertEqual(
                    joint["train"][joint["train"].index(flag) + 1],
                    other["train"][other["train"].index(flag) + 1],
                )
            for flag in ("--p2-detection", "--geom-augment"):
                self.assertIn(flag, joint["train"])
                self.assertIn(flag, other["train"])

        self.assertNotIn("--init-weights", joint["train"])
        self.assertNotIn("--resume", joint["train"])
        self.assertIn("--profile-vram", joint["smoke"])
        self.assertEqual(
            joint["train"][joint["train"].index("--log-every-batches") + 1], "10"
        )
        self.assertEqual(joint["evaluate"][joint["evaluate"].index("--fixed-conf") + 1], "0.25")
        self.assertEqual(float(joint["evaluate"][joint["evaluate"].index("--nms-iou") + 1]), 0.7)
        self.assertEqual(joint["evaluate"][joint["evaluate"].index("--batch-size") + 1], "1")

    def test_resume_never_uses_other_models_checkpoints(self):
        cmd = commands("l", "p2_p3_attention", Path("runs/joint"), resume=True)["train"]
        self.assertIn("--resume", cmd)
        self.assertNotIn("--init-weights", cmd)
        with self.assertRaises(ValueError):
            commands("l", "control", Path("runs/control"))
        with self.assertRaises(ValueError):
            commands("x", "p2_p3_attention", Path("runs/x"))


if __name__ == "__main__":
    unittest.main()
