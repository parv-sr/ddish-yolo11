"""Add one high-resolution C2PSA module at P3 without removing P5 blocks.

The backbone/neck and both task heads initialize from the official pretrained
YOLO11 detection and segmentation checkpoints, not earlier D-DISH runs.
"""
from __future__ import annotations

from torch import Tensor
from ultralytics.nn.modules.block import C2PSA, SPPF

from src.model_variants.classifier_transfer import ClassifierTransferYOLO


class P3AttentionYOLO(ClassifierTransferYOLO):
    """Add-only P3/8 attention; preserve pretrained P5 SPPF and C2PSA."""

    def __init__(self, variant: str = "s", p2_detection: bool = True) -> None:
        if not p2_detection:
            raise ValueError("P3 attention experiment requires the P2 signal head")

        super().__init__(variant=variant, p2_detection=p2_detection)

        if self.feature_indices[0] != 16:
            raise ValueError(
                f"Expected YOLO11 P3 neck output at layer 16, got {self.feature_indices[0]}"
            )
        if not isinstance(self.shared[9], SPPF) or not isinstance(self.shared[10], C2PSA):
            raise ValueError("Expected pretrained SPPF/C2PSA at P5 layers 9/10")

        channels = int(self.nucleus_head.cv2[0][0].conv.in_channels)
        # Just one block to limit activation memory at stride 8 on the A4500.
        self.p3_attention = C2PSA(channels, channels, n=1, e=0.5)
        print(
            f"P3 attention enabled ({channels} channels, stride 8); "
            "pretrained P5 SPPF and C2PSA retained"
        )

    def refine_p3(self, feature: Tensor) -> Tensor:
        # Called immediately after neck P3 layer 16, before P2 fusion and
        # subsequent bottom-up neck processing (see DDishYOLO.extract_features).
        return self.p3_attention(feature)
