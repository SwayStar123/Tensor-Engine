"""A small pre-activation ResNet for 32x32 images (CIFAR-10): stem convolution at full resolution, 2x2 average pool,
then a stack of pre-activation residual blocks x + conv(relu(bn(conv(relu(bn(x)))))) at constant width (He et al.
2016, "Identity Mappings"); final BN + ReLU, global average pool, linear head."""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F


class PreActBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(width)
        self.conv1 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)

    def forward(self, x):
        return x + self.conv2(F.relu(self.bn2(self.conv1(F.relu(self.bn1(x))))))


class ResNet(nn.Module):
    def __init__(self, width: int, n_layer: int = 4, classes: int = 10, channels: int = 3):
        super().__init__()
        self.stem = nn.Conv2d(channels, width, 3, padding=1, bias=False)
        self.down = nn.AvgPool2d(2)
        self.blocks = nn.ModuleList([PreActBlock(width) for _ in range(n_layer)])
        self.bn_f = nn.BatchNorm2d(width)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flat = nn.Flatten()
        self.head = nn.Linear(width, classes)

    def forward(self, x):
        x = self.down(self.stem(x))
        for block in self.blocks:
            x = block(x)
        return self.head(self.flat(self.pool(F.relu(self.bn_f(x)))))
