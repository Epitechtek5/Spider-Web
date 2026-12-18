"""Neural cell classifiers: a small CNN from scratch and two fine-tuned backbones."""

from __future__ import annotations

import torch
from torch import nn

from ..classes import NUM_CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SmallCNN(nn.Module):
    """~0.3M parameters, 32x32 input: enough for a dozen fairly regular glyphs."""

    def __init__(self, num_classes: int = NUM_CLASSES, width: int = 32, dropout: float = 0.2):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            _block(3, w), _block(w, w), nn.MaxPool2d(2),
            _block(w, 2 * w), _block(2 * w, 2 * w), nn.MaxPool2d(2),
            _block(2 * w, 4 * w), _block(4 * w, 4 * w), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(4 * w, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_model(arch: str, pretrained: bool = True, num_classes: int = NUM_CLASSES) -> nn.Module:
    import torchvision.models as tvm

    if arch == "small_cnn":
        return SmallCNN(num_classes)
    if arch == "mobilenet_v3_small":
        m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if arch == "mobilenet_v3_large":
        m = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if arch == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    raise ValueError(f"unknown arch {arch!r}")


ARCH_DEFAULTS = {
    # input size, normalisation, learning rate
    "small_cnn": {"input_px": 32, "mean": (0.5, 0.5, 0.5), "std": (0.25, 0.25, 0.25), "lr": 3e-3},
    "mobilenet_v3_small": {"input_px": 64, "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "lr": 1e-3},
    "mobilenet_v3_large": {"input_px": 64, "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "lr": 1e-3},
    "efficientnet_b0": {"input_px": 64, "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "lr": 1e-3},
}
