"""The p08 bottleneck model."""
import torch
from torch import nn

class Bneck(nn.Module):
    def __init__(self, w, outer=16):
        super().__init__()
        self.stem = nn.Conv2d(3, outer, 3, padding=1, bias=False)
        self.bn0 = nn.BatchNorm2d(outer)
        self.conv1 = nn.Conv2d(outer, w, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(w)
        self.conv2 = nn.Conv2d(w, w, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(w)
        self.conv3 = nn.Conv2d(w, outer, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(outer)
        self.fc = nn.Linear(outer, 3)
    def forward(self, x):
        x = torch.relu(self.bn0(self.stem(x)))
        y = torch.relu(self.bn1(self.conv1(x)))
        y = torch.relu(self.bn2(self.conv2(y)))
        x = torch.relu(x + self.bn3(self.conv3(y)))
        return self.fc(x.mean((2, 3)))
