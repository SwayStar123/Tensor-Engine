import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE = 8          # image side (pixels)
PATCH = 2          # patch side: (IMAGE // PATCH) ** 2 = 16 patches
CHANNELS = 3
CLASSES = 10
BATCH = 2          # images per training step
TOKEN_RATIO = 0.5  # token-mixing hidden size = TOKEN_RATIO * width
CHANNEL_RATIO = 4  # channel-mixing hidden size = CHANNEL_RATIO * width
LN_EPS = 1e-6
PATCHES = (IMAGE // PATCH) ** 2


def _normal(weight, std):
    with torch.no_grad():
        weight.normal_(0.0, std)


class MlpBlock(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class MixerBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=LN_EPS)
        self.token_mixing = MlpBlock(PATCHES, int(TOKEN_RATIO * width))
        self.norm2 = nn.LayerNorm(width, eps=LN_EPS)
        self.channel_mixing = MlpBlock(width, CHANNEL_RATIO * width)

    def forward(self, x):                                  # x: (batch, patches, width)
        y = self.norm1(x).transpose(1, 2)                  # (batch, width, patches)
        y = self.token_mixing(y).transpose(1, 2)           # mixes across patches, per channel
        x = x + y
        return x + self.channel_mixing(self.norm2(x))


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.stem = nn.Conv2d(CHANNELS, width, PATCH, stride=PATCH)
        self.blocks = nn.ModuleList(MixerBlock(width) for _ in range(depth))
        self.pre_head_norm = nn.LayerNorm(width, eps=LN_EPS)
        self.head = nn.Linear(width, CLASSES)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):               # std 1/sqrt(fan_in), zero bias
                _normal(module.weight, 1.0 / math.sqrt(module.weight[0].numel()))
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, image):
        x = self.stem(image).flatten(2).transpose(1, 2)    # (batch, patches, width)
        for block in self.blocks:
            x = block(x)
        x = self.pre_head_norm(x).mean(dim=1)              # global average pool over patches
        return self.head(x)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2)
    image = torch.randn(BATCH, CHANNELS, IMAGE, IMAGE)
    logits = model(image)
    assert logits.shape == (BATCH, CLASSES)
    F.cross_entropy(logits, torch.tensor([1, 2])).backward()
    for name, p in model.named_parameters():
        print(f"{name:40s} {tuple(p.shape)!s:16s} std={p.detach().std().item():.4f} grad={p.grad.norm().item():.2e}")
