"""Experiment 13: add one C2PSA at neck P4/16, preserving pretrained P5.

The P4 output is refined immediately after YOLO11 neck layer 19 and before
the bottom-up P5 path. P3 and fused P2 are not directly refined. Every
fresh run initializes from official pretrained YOLO11 weights.
"""

from torch import Tensor
from ultralytics.nn.modules.block import C2PSA, SPPF

from src.model_variants.classifier_transfer import ClassifierTransferYOLO


class P4AttentionYOLO(ClassifierTransferYOLO):
    """P4-only C2PSA addition with the existing P2 detection branch."""

    def __init__(self, variant: str = "l", p2_detection: bool = True) -> None:
        if not p2_detection:
            raise ValueError("P4 attention experiment requires P2 signal detection")

        super().__init__(variant=variant, p2_detection=p2_detection)

        if self.feature_indices != (16, 19, 22):
            raise ValueError(
                f"Expected YOLO11 neck outputs (16, 19, 22), got {self.feature_indices}"
            )

        if not isinstance(self.shared[9], SPPF) or not isinstance(self.shared[10], C2PSA):
            raise ValueError("Expected pretrained P5 SPPF/C2PSA at layers 9/10")

        channels = int(self.nucleus_head.cv2[1][0].conv.in_channels)
        self.p4_attention = C2PSA(channels, channels, n=1, e=0.5)

        print(
            f"P4-only attention enabled ({channels} channels, stride 16); "
            "original pretrained P5 SPPF/C2PSA retained"
        )

    def refine_p4(self, feature: Tensor) -> Tensor:
        # DDishYOLO.extract_features calls this at neck layer 19.
        # The refined P4 is reused by the P5 bottom-up path.
        return self.p4_attention(feature)
