import math

import torch
from torch import nn
import torch.nn.functional as F

CHANNELS = 3
IMAGE = 8
CLASSES = 10
STAGE_MULTIPLIERS = (1, 2, 4)
STAGE_STRIDES = (1, 2, 2)


def conv3x3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = conv3x3(cin, cout, stride)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = conv3x3(cout, cout)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = None
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        identity = x if self.shortcut is None else self.shortcut(x)
        return F.relu(out + identity)


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.conv1 = conv3x3(CHANNELS, width)
        self.bn1 = nn.BatchNorm2d(width)
        transitions, stages = [], []
        cin = width
        for multiplier, stride in zip(STAGE_MULTIPLIERS, STAGE_STRIDES):
            cout = width * multiplier
            if stride != 1 or cin != cout:
                transitions.append(BasicBlock(cin, cout, stride))
            stages.append(nn.Sequential(*[BasicBlock(cout, cout, 1) for _ in range(depth)]))
            cin = cout
        self.transitions = nn.ModuleList(transitions)
        self.stages = nn.ModuleList(stages)
        self.fc = nn.Linear(cin, CLASSES)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                fan_out = module.out_channels * module.kernel_size[0] * module.kernel_size[1]
                nn.init.normal_(module.weight, 0.0, math.sqrt(2.0 / fan_out))
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                bound = 1.0 / math.sqrt(module.in_features)
                nn.init.uniform_(module.weight, -bound, bound)
                nn.init.uniform_(module.bias, -bound, bound)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.stages[0](x)
        for transition, stage in zip(self.transitions, self.stages[1:]):
            x = stage(transition(x))
        return self.fc(x.mean((2, 3)))


if __name__ == "__main__":
    model = Model(width=32, depth=2)
    images = torch.randn(4, CHANNELS, IMAGE, IMAGE)
    labels = torch.randint(0, CLASSES, (4,))
    loss = F.cross_entropy(model(images), labels)
    loss.backward()
    print(loss.item(), sum(p.numel() for p in model.parameters()))
