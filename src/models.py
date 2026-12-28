"""Model architectures for direct lumbar lordosis angle regression.

1. NguyenCNN: compact 2D CNN from Nguyen et al. 2022 (Table 3, Slide 10),
   adapted to predict a single continuous angle (L1-S1 in degrees).
2. ResNet18Regressor: pretrained ResNet18 backbone with a 1-neuron regression head.
"""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    from torchvision import models as tv_models
except ImportError:  # pragma: no cover
    tv_models = None


class NguyenCNN(nn.Module):
    """Exact reimplementation of Nguyen et al. 2022 Table 3 (150x150 -> 1 angle).

    Shape trace for default 150x150 input:
      Input:   (B,  1, 150, 150)
      Conv1:   8 x 9x9 -> (B,  8, 142, 142) -> MaxPool2 -> (B,  8, 71, 71)
      Conv2:   8 x 7x7 -> (B,  8,  65,  65) -> MaxPool2 -> (B,  8, 32, 32)
      Conv3:  16 x 5x5 -> (B, 16,  28,  28) -> MaxPool2 -> (B, 16, 14, 14)
      Conv4:  16 x 3x3 -> (B, 16,  12,  12) -> MaxPool2 -> (B, 16,  6,  6)
      Conv5:  32 x 1x1 -> (B, 32,   6,   6) -> Dropout(0.5) + ReLU
      FC:     1152 -> 256 -> 90 -> 1
    """

    def __init__(self, img_size: int = 150, dropout: float = 0.5) -> None:
        super().__init__()
        self.img_size = img_size

        self.conv1 = nn.Conv2d(1, 8, kernel_size=9, stride=1, padding=0)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(8, 8, kernel_size=7, stride=1, padding=0)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(8, 16, kernel_size=5, stride=1, padding=0)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv4 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=0)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv5 = nn.Conv2d(16, 32, kernel_size=1, stride=1, padding=0)
        self.drop = nn.Dropout(p=dropout)
        self.relu = nn.ReLU(inplace=False)

        flat_dim = self._infer_flat_dim(img_size)
        self.fc1 = nn.Linear(flat_dim, 256)
        self.fc2 = nn.Linear(256, 90)
        self.out = nn.Linear(90, 1)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu(self.conv1(x)))
        x = self.pool2(self.relu(self.conv2(x)))
        x = self.pool3(self.relu(self.conv3(x)))
        x = self.pool4(self.relu(self.conv4(x)))
        x = self.relu(self.drop(self.conv5(x)))
        return x

    def _infer_flat_dim(self, img_size: int) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, 1, img_size, img_size)
            feat = self._forward_features(dummy)
            return int(feat.numel())

    @property
    def gradcam_target_layer(self) -> nn.Module:
        return self.conv5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._forward_features(x)
        x = torch.flatten(x, 1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.out(x).squeeze(-1)


class ResNet18Regressor(nn.Module):
    """Pretrained ResNet18 adapted for 1-channel sagittal MRI angle regression."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.3) -> None:
        super().__init__()
        if tv_models is None:
            raise ImportError("torchvision is required for ResNet18Regressor.")
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = tv_models.resnet18(weights=weights)
        # Disable in-place ReLU so Grad-CAM full backward hooks do not fail on views.
        for m in self.backbone.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
        )

    def set_backbone_trainable(self, trainable: bool) -> None:
        for name, param in self.backbone.named_parameters():
            if not name.startswith("fc."):
                param.requires_grad = trainable

    @property
    def gradcam_target_layer(self) -> nn.Module:
        return self.backbone.layer4[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.backbone(x).squeeze(-1)


def build_model(
    name: str,
    img_size: int = 150,
    dropout: float = 0.5,
    pretrained: bool = True,
) -> nn.Module:
    """Create a model by name: `'nguyen'` or `'resnet18'`."""
    key = name.strip().lower()
    if key in {"nguyen", "nguyen_cnn", "nguyencnn"}:
        return NguyenCNN(img_size=img_size, dropout=dropout)
    if key in {"resnet18", "resnet"}:
        return ResNet18Regressor(pretrained=pretrained, dropout=dropout)
    raise ValueError(f"Unknown model {name!r}. Choose 'nguyen' or 'resnet18'.")
