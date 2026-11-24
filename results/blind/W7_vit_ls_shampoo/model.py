import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE = 8              # image side (pixels)
PATCH = 4              # patch side: (IMAGE // PATCH) ** 2 = 4 patches, plus one class token
CHANNELS = 3
CLASSES = 10
BATCH = 4              # images per training step
HEADS = 2              # attention heads (fixed); head dim = width // HEADS
MLP_RATIO = 4          # MLP hidden size = MLP_RATIO * width
LN_EPS = 1e-6
INIT_STD = 0.02        # base std of every linear / conv weight, the class token and the position embedding
LAYERSCALE_INIT = 0.1  # base value of every LayerScale entry


def _normal(weight, std):
    with torch.no_grad():
        weight.normal_(0.0, std)


class LayerScale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(width))

    def forward(self, x):
        return x * self.gamma


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        b, t, d = x.shape
        qkv = self.qkv(x).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)          # softmax(q k^T / sqrt(head_dim)) v
        return self.proj(y.transpose(1, 2).reshape(b, t, d))


class Mlp(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, MLP_RATIO * width)
        self.fc2 = nn.Linear(MLP_RATIO * width, width)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=LN_EPS)
        self.attn = Attention(width)
        self.ls1 = LayerScale(width)
        self.norm2 = nn.LayerNorm(width, eps=LN_EPS)
        self.mlp = Mlp(width)
        self.ls2 = LayerScale(width)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class Model(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        patches = (IMAGE // PATCH) ** 2
        self.patch_embed = nn.Conv2d(CHANNELS, width, PATCH, stride=PATCH)
        self.cls_token = nn.Parameter(torch.empty(1, 1, width))
        self.pos_embed = nn.Parameter(torch.empty(1, patches + 1, width))
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width, eps=LN_EPS)
        self.head = nn.Linear(width, CLASSES)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                _normal(module.weight, INIT_STD)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, LayerScale):
                nn.init.constant_(module.gamma, LAYERSCALE_INIT)
        _normal(self.cls_token, INIT_STD)
        _normal(self.pos_embed, INIT_STD)

    def forward(self, image):
        x = self.patch_embed(image).flatten(2).transpose(1, 2)            # (batch, patches, width)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x)[:, 0])


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2)
    image = torch.randn(BATCH, CHANNELS, IMAGE, IMAGE)
    logits = model(image)
    assert logits.shape == (BATCH, CLASSES)
    F.cross_entropy(logits, torch.arange(BATCH)).backward()
    for name, p in model.named_parameters():
        print(f"{name:28s} {tuple(p.shape)!s:16s} std={p.detach().std().item():.4f} grad={p.grad.norm().item():.2e}")
    print("params:", sum(p.numel() for p in model.parameters()), "init std", INIT_STD, math.sqrt(1 / 32))
