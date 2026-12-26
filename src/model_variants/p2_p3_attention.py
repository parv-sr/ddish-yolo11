"""Experiment 12: add C2PSA at both P3/8 and fused P2/4.

Keep the official pretrained P5 SPPF and C2PSA intact.
P3 attention is applied at neck layer 16, before downstream neck processing
and before P3 is upsampled and fused with backbone P2. P2 attention operates
on the resulting fused P2 feature before four-scale signal detection.

Unlike the P3/P2 individually trained checkpoints, this combined model
initializes both newly added blocks from scratch on every fresh training run;
the shared network and pretrained classifier trunks initialize exactly as
in Experiments 09 and 11, from official YOLO11 pretrained weights.
"""

from torch import Tensor
from ultralytics.nn.modules.block import C2PSA

from src.model_variants.p3_attention import P3AttentionYOLO


class P2P3AttentionYOLO(P3AttentionYOLO):
    """Joint high-resolution attention at P3 and P2, with P5 unchanged."""

    def __init__(self, variant: str = "l", p2_detection: bool = True) -> None:
        if not p2_detection:
            raise ValueError("Joint P2/P3 attention requires the P2 signal head")

        # This creates P3 C2PSA and validates that the original pretrained P5
        # SPPF/C2PSA remain at their expected positions.
        super().__init__(variant=variant, p2_detection=p2_detection)

        channels = int(self.nucleus_head.cv2[0][0].conv.in_channels)
        self.p2_attention = C2PSA(channels, channels, n=1, e=0.5)
        print(
            f"Joint P2+P3 attention enabled ({channels} channels; strides 4/8); "
            "pretrained P5 SPPF and C2PSA retained"
        )

    def refine_p2(self, feature: Tensor) -> Tensor:
        # Invoked by DDishYOLO.extract_features after p2_fusion, while the
        # inherited P3AttentionYOLO.refine_p3 handles neck layer 16.
        return self.p2_attention(feature)
