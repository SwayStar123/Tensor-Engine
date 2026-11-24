"""Probe 3: attention as nn.MultiheadAttention (fused in-projection + out-projection, the same function as model.py's
Attention), with each output form and timestep dtype; trace only."""
import torch
import torch.nn as nn

import model as M
from tensor_engine import trace

AXES = {"width": (32, 64), "depth": (1, 2), "heads": (2, 4)}
G = M.IMAGE // M.PATCH


def batch():
    torch.manual_seed(0)
    return M.training_batch(M.BATCH)[0]


class MHA(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.mha = nn.MultiheadAttention(width, heads, batch_first=True)

    def forward(self, x):
        return self.mha(x, x, x, need_weights=False)[0]


class Variant(M.Model):
    OUT = "einsum"

    def __init__(self, width=32, depth=1, heads=2):
        super().__init__(width=width, depth=depth, heads=heads)
        for block in self.blocks:
            block.attn = MHA(width, heads)
        self.reset_parameters()

    def unpatchify(self, x):
        if self.OUT == "tokens":
            return x
        if self.OUT == "permute":
            x = x.reshape(x.shape[0], G, G, M.PATCH, M.PATCH, M.CHANNELS).permute(0, 5, 1, 3, 2, 4)
            return x.reshape(x.shape[0], M.CHANNELS, G * M.PATCH, G * M.PATCH)
        return super().unpatchify(x)


if __name__ == "__main__":
  for out in ("einsum", "permute", "tokens"):
    for t_kind in ("long", "float"):
        cls = type(out, (Variant,), {"OUT": out})
        inputs = (lambda b: (b[0], b[1].float() if t_kind == "float" else b[1], b[2]))(batch())
        try:
            trace(lambda width, depth, heads: cls(width=width, depth=depth, heads=heads), lambda _m: inputs, None,
                  {"x": "BCHW", "t": "B", "y": "B"}, axes=AXES)
            print(f"== {out}/{t_kind}_t: TRACED")
        except Exception as error:
            print(f"== {out}/{t_kind}_t: {type(error).__name__}: {error}")
