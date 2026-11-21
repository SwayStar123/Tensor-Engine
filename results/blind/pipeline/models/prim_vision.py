"""Three small convolutional classifiers of 8x8 RGB images isolating a spatial operation. Each applies a 3x3 stem
convolution (3 -> n channels, `stem`), a 3x3 convolution `a` (n -> n), the operation under study, a hidden layer `b`, a
global average pool over the spatial positions and a linear head (10 classes). All 3x3 convolutions pad by 1 (the
spatial size is kept). ProbeMaxPool: 2x2 max pooling with stride 2 (8x8 -> 4x4), then `b` a 3x3 convolution.
ProbeUpsample: nearest-neighbour upsampling by 2 (8x8 -> 16x16: each entry copied into a 2x2 block), then `b` a 3x3
convolution. ProbeUnfold: the 2x2 patches (stride 2) of the n-channel map gathered into vectors of 4n entries (16 patch
positions), then `b` a linear map 4n -> n on each patch."""
import torch.nn as nn
import torch.nn.functional as F

CLASSES = 10


def conv(c_in: int, c_out: int) -> nn.Conv2d:
    return nn.Conv2d(c_in, c_out, 3, padding=1)


class ProbeMaxPool(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.stem, self.a = conv(3, width), conv(width, width)
        self.pool = nn.MaxPool2d(2)
        self.b = conv(width, width)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, CLASSES))

    def forward(self, x):
        h = self.a(self.stem(x))                            # [t1]
        p = self.pool(h)                                    # [t2]
        return self.head(self.b(p))                         # b's output: [t3]


class ProbeUpsample(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.stem, self.a = conv(3, width), conv(width, width)
        self.b = conv(width, width)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, CLASSES))

    def forward(self, x):
        h = self.a(self.stem(x))                            # [t1]
        u = F.interpolate(h, scale_factor=2, mode="nearest")    # [t2]
        return self.head(self.b(u))                         # b's output: [t3]


class ProbeUnfold(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.stem, self.a = conv(3, width), conv(width, width)
        self.patches = nn.Unfold(kernel_size=2, stride=2)
        self.b = nn.Linear(4 * width, width)
        self.head = nn.Linear(width, CLASSES)

    def forward(self, x):
        h = self.a(self.stem(x))                            # [t1]
        u = self.patches(h).transpose(1, 2)                 # [t2] (B, 16, 4n)
        return self.head(self.b(u).mean(dim=1))             # b's output: [t3]
