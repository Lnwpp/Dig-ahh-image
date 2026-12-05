"""ResNet18 model builder and architecture summary for Slide Part 4."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights

from .config import CLASSES


def build_resnet18(num_classes: int = len(CLASSES), pretrained: bool = True) -> nn.Module:
    """Build ResNet18 (`IMAGENET1K_V1`) with `fc` replaced from 512 -> `num_classes`."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def get_architecture_summary(model: nn.Module) -> str:
    """Return a concise layer-by-layer shape and parameter count summary."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    out_classes = model.fc.out_features if hasattr(model, "fc") else len(CLASSES)
    return (
        "ResNet18 Quality Classifier Architecture:\n"
        "  Input:      (B, 3, 224, 224)  [Grayscale -> 3ch RGB, ImageNet normalized]\n"
        "  conv1+pool: (B, 64, 56, 56)   [7x7 conv s=2, BN, ReLU, 3x3 maxpool s=2]\n"
        "  layer1:     (B, 64, 56, 56)   [2x BasicBlock]\n"
        "  layer2:     (B, 128, 28, 28)  [2x BasicBlock, stride=2]\n"
        "  layer3:     (B, 256, 14, 14)  [2x BasicBlock, stride=2]\n"
        "  layer4:     (B, 512, 7, 7)    [2x BasicBlock, stride=2]\n"
        "  avgpool:    (B, 512)          [AdaptiveAvgPool2d(1,1) + Flatten]\n"
        f"  fc:         (B, {out_classes})            [Linear(512 -> {out_classes})]\n"
        f"  Parameters: {total_params:,} total | {trainable_params:,} trainable"
    )
