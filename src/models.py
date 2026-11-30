"""Model definitions for MediaPipe Hands + MLP and MobileNetV3-Small."""

from typing import Sequence, Tuple

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V3_Small_Weights

from .config import NUM_CLASSES


class LandmarkMLP(nn.Module):
    """MLP classifier operating on 63 normalized 3D hand landmark features.

    Default architecture (Section 6.1):
        63 -> 128 (Linear, BatchNorm, ReLU, Dropout 0.3)
           ->  64 (Linear, BatchNorm, ReLU, Dropout 0.3)
           ->  29 (Linear)
    """

    def __init__(
        self,
        input_dim: int = 63,
        hidden_dims: Sequence[int] = (128, 64),
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.num_classes = num_classes
        self.dropout_p = dropout

        layers = []
        in_features = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_features, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(p=dropout))
            in_features = h
        layers.append(nn.Linear(in_features, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_mobilenetv3_small(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """Build MobileNetV3-Small with custom classification head (Section 6.2)."""
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def freeze_mobilenet_backbone(model: nn.Module) -> None:
    """Phase 1 fine-tuning: freeze all layers except the final linear output layer."""
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier[-1].parameters():
        param.requires_grad = True


def unfreeze_mobilenet_all(model: nn.Module) -> None:
    """Phase 2 fine-tuning: unfreeze the entire network."""
    for param in model.parameters():
        param.requires_grad = True


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
