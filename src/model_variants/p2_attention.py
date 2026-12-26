"""Experiment 11: add C2PSA at fused P2/4, not at P3/8.

The original pretrained P5 SPPF/C2PSA stays in the shared backbone/neck.
The new attention operates on the P2 detection feature *after* P3/P2 fusion.
The nucleus segmentation features (P3/P4/P5) are not directly modified.
Each fresh run starts from official Ultralytics YOLO11 weights, never a
previous D-DISH checkpoint.
"""
from __future__ import annotations

from torch import Tensor
from ultralytics.nn.modules.block import C2PSA, SPPF

from src.model_variants.classifier_transfer import ClassifierTransferYOLO


class P2AttentionYOLO(ClassifierTransferYOLO):
    """P2-only added attention; retain existing P5 and leave P3 unchanged."""

    def __init__(self, variant: str = "l", p2_detection: bool = True) -> None:
        if not p2_detection:
            raise ValueError("P2 attention requires the P2 signal detection head")

        super().__init__(variant=variant, p2_detection=p2_detection)

        if self.feature_indices[0] != 16:
            raise ValueError(
                f"Expected pretrained P3 neck output at layer 16, got {self.feature_indices[0]}"
            )
        if not isinstance(self.shared[9], SPPF) or not isinstance(self.shared[10], C2PSA):
            raise ValueError("Expected original pretrained SPPF/C2PSA at P5 layers 9/10")

        # The existing P2 fusion module outputs the same channel width as P3.
        channels = int(self.nucleus_head.cv2[0][0].conv.in_channels)
        self.p2_attention = C2PSA(channels, channels, n=1, e=0.5)

        print(
            f"P2-only attention enabled ({channels} channels, stride 4); "
            "P3 unmodified; pretrained P5 SPPF/C2PSA retained"
        )

    def refine_p2(self, feature: Tensor) -> Tensor:
        # DDishYOLO.extract_features calls this immediately after p2_fusion,
        # before sending P2/P3/P4/P5 into the signal detection head.
        return self.p2_attention(feature)
