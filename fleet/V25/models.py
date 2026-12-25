"""The four plant targets, traced along width only (depth held at 2)."""
import torch
import torch.nn.functional as F
from torch import nn

from experiments.models.vit import ViT
from tensor_engine.model_zoo.torch_models import GPT
from tests.test_frontend_moe import _MoE


def gpt(width):
    model = GPT(width, n_layer=2, block_size=8)
    for module in model.modules():
        if getattr(module, "bias", None) is not None:
            module.register_parameter("bias", None)
    return model


class MixerBlock(nn.Module):
    def __init__(self, width, tokens, token_hidden=8):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.t1, self.t2 = nn.Linear(tokens, token_hidden), nn.Linear(token_hidden, tokens)
        self.c1, self.c2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x):
        y = self.n1(x).transpose(1, 2)
        x = x + self.t2(F.gelu(self.t1(y))).transpose(1, 2)
        return x + self.c2(F.gelu(self.c1(self.n2(x))))


class Mixer(nn.Module):
    """MLP-Mixer on pre-flattened patches (B, tokens, patch_dim)."""

    def __init__(self, width, tokens=4, patch_dim=12, classes=10, depth=2):
        super().__init__()
        self.stem = nn.Linear(patch_dim, width)
        self.blocks = nn.ModuleList(MixerBlock(width, tokens) for _ in range(depth))
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, classes)

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x).mean(dim=1))


def vit(width):
    return ViT(width, n_layer=2, head_dim=8, patch=4, image=8, classes=10)


MODELS = {
    "gpt2": (gpt, lambda m: (torch.randint(0, 64, (2, 8)),), {"idx": "BT"}),
    "vit": (vit, lambda m: (torch.randn(2, 3, 8, 8),), {"x": "BCHW"}),
    "mixer": (Mixer, lambda m: (torch.randn(2, 4, 12),), {"x": "BTF"}),
    "moe": (_MoE, lambda m: (torch.randint(0, 32, (2, 4)),), {"tokens": "BT"}),
}
