import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE = 32              # image side (pixels)
CHANNELS = 3
CLASSES = 10
STEM_PATCH = 2          # stem: STEM_PATCH x STEM_PATCH conv, stride STEM_PATCH (32x32 -> 16x16)
STAGES = 3              # stage resolutions 16x16, 8x8, 4x4; stage s has width * 2**s channels
KERNEL = 7              # depthwise kernel side, padding KERNEL // 2
MLP_RATIO = 4           # block MLP hidden size = MLP_RATIO x stage channels
LN_EPS = 1e-6
INIT_STD = 0.02         # truncated-normal std of every conv / linear weight
LAYER_SCALE_INIT = 1e-6  # initial value of every LayerScale entry


class ChannelsFirstLayerNorm(nn.Module):
    """LayerNorm over the channel dimension of an N x C x H x W tensor."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)                    # (N, C, H, W) -> (N, H, W, C)
        x = F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, LN_EPS)
        return x.permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, KERNEL, padding=KERNEL // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=LN_EPS)
        self.pwconv1 = nn.Linear(dim, MLP_RATIO * dim)
        self.pwconv2 = nn.Linear(MLP_RATIO * dim, dim)
        self.gamma = nn.Parameter(torch.full((dim,), LAYER_SCALE_INIT))

    def forward(self, x):
        h = self.dwconv(x)
        h = h.permute(0, 2, 3, 1)                    # (N, C, H, W) -> (N, H, W, C)
        h = self.pwconv2(F.gelu(self.pwconv1(self.norm(h))))
        h = self.gamma * h
        return x + h.permute(0, 3, 1, 2)


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        dims = [width * 2 ** s for s in range(STAGES)]
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(nn.Sequential(
            nn.Conv2d(CHANNELS, dims[0], STEM_PATCH, stride=STEM_PATCH), ChannelsFirstLayerNorm(dims[0])))
        for s in range(STAGES - 1):
            self.downsample_layers.append(nn.Sequential(
                ChannelsFirstLayerNorm(dims[s]), nn.Conv2d(dims[s], dims[s + 1], 2, stride=2)))
        self.stages = nn.ModuleList(nn.Sequential(*(Block(dims[s]) for _ in range(depth))) for s in range(STAGES))
        self.norm = nn.LayerNorm(dims[-1], eps=LN_EPS)
        self.head = nn.Linear(dims[-1], CLASSES)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(module.weight, std=INIT_STD)
                nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.LayerNorm, ChannelsFirstLayerNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, Block):
                nn.init.constant_(module.gamma, LAYER_SCALE_INIT)

    def forward(self, image):
        x = image
        for downsample, stage in zip(self.downsample_layers, self.stages):
            x = stage(downsample(x))
        return self.head(self.norm(x.mean([-2, -1])))


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2)
    image = torch.randn(4, CHANNELS, IMAGE, IMAGE)
    logits = model(image)
    assert logits.shape == (4, CLASSES)
    F.cross_entropy(logits, torch.tensor([1, 2, 3, 4])).backward()
    for name, p in model.named_parameters():
        print(f"{name:36s} {tuple(p.shape)!s:18s} std={p.detach().std().item():.4f} grad={p.grad.norm().item():.2e}")
