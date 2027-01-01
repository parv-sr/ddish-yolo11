"""Expand only the final segmentation classifiers; retain mask prototypes and detector."""
import math

import torch
from torch import nn

from experiments.experiment_14_full_patches.model import build_model as build_baseline


def expand_mask_head(head):
    if head.nc != 1 or head.nl != 3 or getattr(head, "end2end", False):
        raise ValueError("Expected standard one-class P3/P4/P5 segmentation head")
    for branch, stride in zip(head.cv3, head.stride.tolist(), strict=True):
        old = branch[-1]
        if not isinstance(old, nn.Conv2d) or old.out_channels != 1 or old.bias is None:
            raise ValueError("Unexpected segmentation classifier")
        new = nn.Conv2d(old.in_channels, 7, 1).to(old.weight)
        with torch.no_grad():
            nn.init.normal_(new.weight, mean=0., std=.01)
            new.bias.fill_(math.log(5./7./(256/stride)**2))
            new.weight[0].copy_(old.weight[0])
            new.bias[0].copy_(old.bias[0])
        branch[-1] = new
    head.nc = 7
    head.no = head.reg_max*4 + head.nc
    return head


def build_model(source_state):
    model = build_baseline()
    model.load_state_dict(source_state, strict=True)
    expand_mask_head(model.nucleus_head)
    return model
