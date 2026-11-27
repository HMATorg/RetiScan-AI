"""RetiScan-AI v8: five-grade APTOS/EyePACS + binary screening.

Messidor-1 is held out entirely for external binary evaluation and is not
used to fit the encoder, classifiers, or tune a threshold.
"""
import torch
from torch import nn
from torchvision.models import (
    efficientnet_b0, resnet50, EfficientNet_B0_Weights, ResNet50_Weights
)

GRADE_NAMES=['No DR','Mild','Moderate','Severe','Proliferative DR']

class RetinaNet(nn.Module):
    def __init__(self, backbone='efficientnet_b0', pretrained=False):
        super().__init__()
        self.backbone_name=backbone
        if backbone=='efficientnet_b0':
            self.encoder=efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            feat=self.encoder.classifier[1].in_features
            self.encoder.classifier=nn.Identity()
        elif backbone=='resnet50':
            self.encoder=resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
            feat=self.encoder.fc.in_features
            self.encoder.fc=nn.Identity()
        else:
            raise ValueError(f'Unknown backbone {backbone}')
        self.grade5=nn.Linear(feat,5)
        self.binary=nn.Linear(feat,1)
    @property
    def cam_layer(self):
        return self.encoder.features[-1] if self.backbone_name=='efficientnet_b0' else self.encoder.layer4[-1]
    def forward(self,x):
        v=self.encoder(x)
        return {'grade5':self.grade5(v),'binary':self.binary(v).flatten()}

class GradeHeadView(nn.Module):
    def __init__(self,net):
        super().__init__();self.net=net
    def forward(self,x):return self.net(x)['grade5']
