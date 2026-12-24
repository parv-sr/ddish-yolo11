"""Relocate YOLO11 P5 SPPF and C2PSA into the P3 neck stage.

At 256px input, P3 is stride 8 (32x32). The existing P2 detection
branch stays at stride 4, and consumes P3 features after refinement.
We intentionally do not put global self-attention on P2 (64x64).
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from ultralytics.nn.modules.block import C2PSA, SPPF

from src.model_variants.classifier_transfer import ClassifierTransferYOLO


def remove_original_p5_blocks(shared: nn.Sequential) -> None:
    """Replace P5 SPPF/C2PSA with metadata-preserving identity nodes.

    Ultralytics' custom graph executor uses .i and .f to route tensors.
    Check both identity and order before modifying an upstream model.
    """
    originals = ((9, SPPF), (10, C2PSA))
    for index, kind in originals:
        layer = shared[index]
        if not isinstance(layer, kind) or layer.i != index or layer.f != -1:
            raise ValueError(
                f"Expected {kind.__name__} at YOLO11 P5 layer {index}; "
                f"got {type(layer).__name__} (i={getattr(layer, 'i', None)}, "
                f"f={getattr(layer, 'f', None)})"
            )
    for index, _ in originals:
        old = shared[index]
        replacement = nn.Identity()
        replacement.i = old.i
        replacement.f = old.f
        shared[index] = replacement


class P3RelocatedYOLO(ClassifierTransferYOLO):
    """SPPF -> C2PSA at output of P3 neck node, NOT P5.

    P3 refinement runs *within* feature extraction, before later
    P4/P5 neck processing and P2 upsampling. All output strides and
    task heads are identical to the baseline.
    """

    def __init__(self, variant: str = "s", p2_detection: bool = True) -> None:
        if not p2_detection:
            raise ValueError("P3 relocation experiment requires P2 detection")

        super().__init__(variant=variant, p2_detection=p2_detection)
        if self.feature_indices[0] != 16:
            raise ValueError("Expected YOLO11 P3 neck output at layer 16")
        p3_channels = int(self.nucleus_head.cv2[0][0].conv.in_channels)
        remove_original_p5_blocks(self.shared)

        self.p3_sppf = SPPF(p3_channels, p3_channels, k=5)
        # n=1 deliberately limits P3 attention memory on RTX A4500.
        self.p3_attention = C2PSA(p3_channels, p3_channels, n=1, e=0.5)
        self.train()
        print(
            f"Relocated P5 SPPF/C2PSA to P3 (stride 8, "
            f"{p3_channels} channels, 1 attention block)"
        )

    def refine_p3(self, feature: Tensor) -> Tensor:
        return self.p3_attention(self.p3_sppf(feature))


def load_from_classifier_transfer(
    model: P3RelocatedYOLO, baseline_state: dict[str, Tensor]
) -> None:
    """Strict transfer contract: only old P5 and new P3 weights may differ."""
    current = model.state_dict()
    expected_missing = {k for k in current if k.startswith(("p3_sppf.", "p3_attention."))}
    expected_extra = {k for k in baseline_state if k.startswith(("shared.9.", "shared.10."))}
    if not expected_missing or not expected_extra:
        raise ValueError("Unexpected checkpoint architecture; cannot verify relocation")

    missing, unexpected = model.load_state_dict(baseline_state, strict=False)
    # PyTorch initializes missing BatchNorm num_batches_tracked buffers itself.
    # Unlike parameters and running statistics, these are not returned in
    # load_state_dict(..., strict=False). Keep every other key check strict.
    implicit_bn_counters = {
        key for key in expected_missing if key.endswith(".num_batches_tracked")
    }
    allowed_missing = expected_missing - implicit_bn_counters
    if set(missing) != allowed_missing or set(unexpected) != expected_extra:
        raise RuntimeError(
            f"Unexpected warm-start differences: missing={missing}, "
            f"unexpected={unexpected}"
        )
    print(
        f"Transferred {len(current) - len(missing)} checkpoint tensors; "
        f"initialized {len(missing)} new P3 tensors; "
        f"discarded {len(unexpected)} old P5 tensors"
    )
