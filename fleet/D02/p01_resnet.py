import torch, sys
from torch import nn
from harness import *
from torchvision.models import resnet

def tv(width, block=resnet.Bottleneck):
    return resnet.ResNet(block, [1, 1, 1, 1], num_classes=3, width_per_group=width)

r = run(tv, IMG(32))
report("tv bottleneck train", r)
