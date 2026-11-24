"""Smallest MLP-Mixer token mixing: an nn.Linear over the patch (position) axis of a transposed (batch, patches, width) tensor."""
import torch
import torch.nn as nn

from tensor_engine import SHAMPOO, derive_for, trace


class TokenMix(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 2, stride=2)
        self.mix = nn.Linear(16, 16)
        self.head = nn.Linear(width, 10)

    def forward(self, image):
        x = self.stem(image).flatten(2).transpose(1, 2)            # (batch, 16 patches, width)
        x = x + self.mix(x.transpose(1, 2)).transpose(1, 2)        # learned map across patches
        return self.head(x.mean(dim=1))


traced = trace(lambda width: TokenMix(width), lambda model: (torch.randn(2, 3, 8, 8),), None, {"image": "BCHW"},
               axes={"width": (32, 64)})
print(derive_for(traced.graph, SHAMPOO).params.keys())
