"""Probe: which DiT pieces trace (trace only, no derivation). Variants isolate each refusal in one job."""
import math
import traceback

import torch
import torch.nn.functional as F

import model as M
from tensor_engine import trace

AXES = {"width": (32, 64), "depth": (1, 2), "heads": (2, 4)}


def batch():
    torch.manual_seed(0)
    return M.training_batch(M.BATCH)[0]


class Tokens(M.Model):            # no unpatchify: the per-token output
    def forward(self, x, t, y):
        x = self.x_embedder(x).flatten(2).transpose(1, 2) + self.pos_embed
        c = self.t_embedder(t) + self.y_embedder(y)
        for block in self.blocks:
            x = block(x, c)
        return self.final_layer(x, c)


class PermuteUnpatchify(M.Model):  # unpatchify with permute instead of einsum
    def unpatchify(self, x):
        h = w = M.IMAGE // M.PATCH
        x = x.reshape(x.shape[0], h, w, M.PATCH, M.PATCH, M.CHANNELS).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(x.shape[0], M.CHANNELS, h * M.PATCH, w * M.PATCH)


class Features(Tokens):           # the sinusoidal timestep features given as an input
    def forward(self, x, tf, y):
        x = self.x_embedder(x).flatten(2).transpose(1, 2) + self.pos_embed
        c = self.t_embedder.mlp(tf) + self.y_embedder(y)
        for block in self.blocks:
            x = block(x, c)
        return self.final_layer(x, c)


def features(t):
    half = M.FREQ // 2
    freqs = torch.exp(-math.log(M.MAX_PERIOD) * torch.arange(0, half, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


VARIANTS = {
    "faithful": (M.Model, lambda: batch(), {"x": "BCHW", "t": "B", "y": "B"}),
    "permute_unpatchify": (PermuteUnpatchify, lambda: batch(), {"x": "BCHW", "t": "B", "y": "B"}),
    "tokens_out": (Tokens, lambda: batch(), {"x": "BCHW", "t": "B", "y": "B"}),
    "tokens_out_float_t": (Tokens, lambda: (lambda b: (b[0], b[1].float(), b[2]))(batch()),
                           {"x": "BCHW", "t": "B", "y": "B"}),
    "tokens_out_t_features": (Features, lambda: (lambda b: (b[0], features(b[1]), b[2]))(batch()),
                              {"x": "BCHW", "tf": "BF", "y": "B"}),
}

for name, (cls, inputs, layouts) in VARIANTS.items():
    try:
        trace(lambda width, depth, heads: cls(width=width, depth=depth, heads=heads), lambda _m: inputs(), None,
              layouts, axes=AXES)
        print(f"== {name}: TRACED")
    except Exception as error:
        print(f"== {name}: {type(error).__name__}: {error}")
        traceback.print_exc(limit=-3)
