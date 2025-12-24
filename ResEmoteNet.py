
import torch
import torch.nn as nn
from torchvision import models

class ResEmoteNet(nn.Module):
    def __init__(self, backbone='resnet50', num_classes=8, pretrained=False):
        super(ResEmoteNet, self).__init__()
        # Tạo một mạng ResNet cơ bản để thay thế
        self.backbone = models.resnet18(weights=None) 
        self.backbone.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.backbone(x)
