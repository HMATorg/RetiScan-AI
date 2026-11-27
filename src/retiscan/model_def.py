"""Exact RetiScan-AI model architecture matching trained checkpoints.

Preserves the exact architecture from deploy/model_def.py without altering
encoder structure, classifier heads, or Grad-CAM target layers.
"""

from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    efficientnet_b0,
    resnet50,
)

from retiscan.config import GRADE_NAMES  # noqa: F401


class RetinaNet(nn.Module):
    """Dual-head retinal classification network (5-grade ICDR + binary DR)."""

    def __init__(self, backbone: str = "resnet50", pretrained: bool = False):
        super().__init__()
        self.backbone_name = backbone
        if backbone == "efficientnet_b0":
            weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.encoder = efficientnet_b0(weights=weights)
            feat = self.encoder.classifier[1].in_features
            self.encoder.classifier = nn.Identity()
        elif backbone == "resnet50":
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            self.encoder = resnet50(weights=weights)
            feat = self.encoder.fc.in_features
            self.encoder.fc = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        self.grade5 = nn.Linear(feat, 5)
        self.binary = nn.Linear(feat, 1)

    @property
    def cam_layer(self) -> nn.Module:
        """Target convolutional block for Grad-CAM attribution."""
        if self.backbone_name == "efficientnet_b0":
            return self.encoder.features[-1]
        return self.encoder.layer4[-1]

    def forward(self, x):
        v = self.encoder(x)
        return {
            "grade5": self.grade5(v),
            "binary": self.binary(v).flatten(),
        }


class GradeHeadView(nn.Module):
    """Wrapper exposing only the 5-grade logits tensor for Grad-CAM."""

    def __init__(self, net: RetinaNet):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)["grade5"]
