"""Experiment 13: P4 attention architecture, gradients, and training protocol."""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from ultralytics.nn.modules.block import C2PSA, SPPF

from scripts.run_p4_attention import ARMS, SIZES, commands
from scripts.run_p3_attention import commands as p3_commands
from src.model_variants.classifier_transfer import ClassifierTransferYOLO
from src.model_variants.p4_attention import P4AttentionYOLO
from src.model_variants.registry import ModelConfig, build_model


class PassThrough(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.i = index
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

    self.original_p5 = (self.shared[9], self.shared[10])
    self.feature_indices = (16, 19, 22)
    self.p2_index = 2
    self.p2_detection = p2_detection
    self.save = {2, 16, 19, 22}
    self.p2_fusion = nn.Conv2d(256, 128, 1)

    head = nn.Module()
    head.cv2 = nn.ModuleList()
    for _ in range(3):
        wrapper = nn.Module()
        wrapper.conv = nn.Conv2d(128, 128, 1)
        head.cv2.append(nn.Sequential(wrapper))
    self.nucleus_head = head


class P4ArchitectureTests(unittest.TestCase):
    def make_model(self):
        with patch.object(ClassifierTransferYOLO, "__init__", synthetic_base_init):
            return P4AttentionYOLO("l", True)

    def test_registry_checkpoint_and_p2_requirement(self):
        config = ModelConfig("p4_attention", "l", True)
        self.assertEqual(ModelConfig.from_checkpoint({"model_config": config.to_dict()}), config)
        with self.assertRaises(ValueError):
            ModelConfig("p4_attention", "l", False)
        with patch.object(ClassifierTransferYOLO, "__init__", synthetic_base_init):
            self.assertIsInstance(build_model(config), P4AttentionYOLO)

    def test_new_block_does_not_replace_pretrained_p5(self):
        model = self.make_model()
        self.assertIs(model.shared[9], model.original_p5[0])
        self.assertIs(model.shared[10], model.original_p5[1])
        self.assertIsInstance(model.shared[9], SPPF)
        self.assertIsInstance(model.shared[10], C2PSA)
        self.assertIsInstance(model.p4_attention, C2PSA)
        self.assertFalse(hasattr(model, "p3_attention"))
        self.assertFalse(hasattr(model, "p2_attention"))

    def test_p4_hook_affects_bottom_up_p5_and_has_gradients(self):
        model = self.make_model()
        events = []
        tensors = {}

        def on_p4(module, inputs, output):
            events.append("p4")
            tensors["p4"] = output.detach().clone()

        def on_next_layer(module, inputs):
            events.append("next")
            tensors["next"] = inputs[0].detach().clone()

        hooks = [
            model.p4_attention.register_forward_hook(on_p4),
            model.shared[20].register_forward_pre_hook(on_next_layer),
        ]
        try:
            nuclei, signals = model.extract_features(torch.randn(1, 128, 4, 4))
        finally:
            for hook in hooks:
                hook.remove()

        self.assertEqual(events, ["p4", "next"])
        self.assertTrue(torch.equal(tensors["p4"], tensors["next"]))
        self.assertEqual(len(nuclei), 3)
        self.assertEqual(len(signals), 4)
        self.assertIs(signals[2], nuclei[1])
        self.assertIs(signals[3], nuclei[2])
        nuclei[1].square().mean().backward()

        grads = [parameter.grad for parameter in model.p4_attention.parameters()]
        self.assertTrue(grads)
        self.assertTrue(all(grad is not None for grad in grads))
        self.assertTrue(all(torch.isfinite(grad).all().item() for grad in grads))

    def test_missing_pretrained_p5_is_rejected(self):
        def bad_init(self, variant="l", p2_detection=True):
            synthetic_base_init(self, variant, p2_detection)
            self.shared[10] = PassThrough(10)

        with patch.object(ClassifierTransferYOLO, "__init__", bad_init):
            with self.assertRaises(ValueError):
                P4AttentionYOLO("l", True)


class P4RunnerTests(unittest.TestCase):
    def test_matches_p3_training_and_evaluation_protocol(self):
        self.assertEqual(SIZES, ("s", "l"))
        self.assertEqual(ARMS, ("p4_attention",))
        p4 = commands("l", "p4_attention", Path("runs/p4"))
        p3 = p3_commands("l", "p3_attention", Path("runs/p3"))

        for flag in ("--epochs", "--batch-size", "--lr", "--split",
                     "--early-stop-patience", "--early-stop-min-delta"):
            self.assertEqual(
                p4["train"][p4["train"].index(flag) + 1],
                p3["train"][p3["train"].index(flag) + 1],
            )

        for flag in ("--p2-detection", "--geom-augment"):
            self.assertIn(flag, p4["train"])
        self.assertNotIn("--init-weights", p4["train"])
        self.assertIn("--profile-vram", p4["smoke"])
        self.assertEqual(p4["train"][p4["train"].index("--log-every-batches") + 1], "90")
        self.assertEqual(p4["evaluate"][p4["evaluate"].index("--batch-size") + 1], "1")
        self.assertEqual(p4["evaluate"][p4["evaluate"].index("--fixed-conf") + 1], "0.25")
        self.assertEqual(float(p4["evaluate"][p4["evaluate"].index("--nms-iou") + 1]), 0.70)

    def test_resume_and_invalid_arm(self):
        command = commands("l", "p4_attention", Path("runs/p4"), resume=True)["train"]
        self.assertIn("--resume", command)
        with self.assertRaises(ValueError):
            commands("l", "control", Path("runs/control"))


if __name__ == "__main__":
    unittest.main()
