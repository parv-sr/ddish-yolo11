"""Six-class signal-only training *on the existing unified YOLO11l backbone*.

The original segmentation head is retained (but is not trainable or evaluated):
these nucleus crops have no segmentation-mask labels. P2 signal detection,
pretrained shared P3/P4/P5 neck and classifier-transfer trunk are unchanged.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.model_variants.classifier_transfer import ClassifierTransferYOLO
from experiments.fivefold.data import CLASS_NAMES

MODEL_SCHEMA = "ddish_unified_sixclass_signal_cv_v1"


def adapt_signal_head(model: ClassifierTransferYOLO) -> ClassifierTransferYOLO:
    """Change only the class-specific 3-way signal logits to six-way outputs."""
    head = model.signal_head
    if not model.p2_detection or head.nc != 3 or head.nl != 4:
        raise ValueError("Expected existing unified P2/P3/P4/P5 three-class signal head")

    for branch, stride in zip(head.cv3, head.stride.tolist(), strict=True):
        output = branch[-1]
        if not isinstance(output, nn.Conv2d) or output.out_channels != 3:
            raise TypeError("Unexpected YOLO11 classifier output architecture")
        replacement = nn.Conv2d(output.in_channels, len(CLASS_NAMES), kernel_size=1)
        replacement.to(device=output.weight.device, dtype=output.weight.dtype)
        # Original pretrained classifier *trunk* stays intact. The new six
        # output logits are initialized from the official YOLO bias prior.
        nn.init.normal_(replacement.weight, mean=0.0, std=0.01)
        with torch.no_grad():
            replacement.bias.fill_(
                math.log(5.0 / len(CLASS_NAMES) / (640.0 / float(stride)) ** 2)
            )
        branch[-1] = replacement

    head.nc = len(CLASS_NAMES)
    head.no = head.reg_max * 4 + len(CLASS_NAMES)

    # No nucleus masks are present in these folders. Keep this head frozen and
    # do not run it in the detection-only training/evaluation forward pass.
    model.nucleus_head.requires_grad_(False)
    return model


def build_sixclass_unified_model(size: str = "l") -> ClassifierTransferYOLO:
    if size != "l":
        raise ValueError("This five-fold report is explicitly for YOLO11l")
    model = ClassifierTransferYOLO(variant=size, p2_detection=True)
    return adapt_signal_head(model)


def signal_forward(model: ClassifierTransferYOLO, images: torch.Tensor):
    _, signal_features = model.extract_features(images)
    return model.signal_head(signal_features)
