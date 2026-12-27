"""P3-only attention YOLO11l with four signal classes; no segmentation loss."""

import math

import torch
from torch import nn

from experiments.experiment_13_p3_heldout.data import CLASS_NAMES
from src.model_variants.p3_attention import P3AttentionYOLO


def adapt_head(model):
    head = model.signal_head
    if not model.p2_detection or head.nc != 3 or head.nl != 4:
        raise ValueError("Expected unified P2/P3/P4/P5 signal detection head")
    for branch, stride in zip(head.cv3, head.stride.tolist(), strict=True):
        old = branch[-1]
        if not isinstance(old, nn.Conv2d) or old.out_channels != 3:
            raise TypeError("Unexpected classifier output")
        replacement = nn.Conv2d(old.in_channels, len(CLASS_NAMES), 1).to(
            device=old.weight.device, dtype=old.weight.dtype)
        nn.init.normal_(replacement.weight, mean=0.0, std=0.01)
        with torch.no_grad():
            replacement.bias.fill_(math.log(5.0 / len(CLASS_NAMES) / (640 / stride) ** 2))
        branch[-1] = replacement
    head.nc = len(CLASS_NAMES)
    head.no = head.reg_max * 4 + head.nc
    model.nucleus_head.requires_grad_(False)
    return model


def build_model():
    return adapt_head(P3AttentionYOLO(variant="l", p2_detection=True))
