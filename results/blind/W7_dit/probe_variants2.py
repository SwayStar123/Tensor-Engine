"""Probe 2: patch embedding as a Linear on patchified input (in-model reshape, or patchified outside), each with the
three output forms; trace only."""
import traceback

import torch

import model as M
from tensor_engine import trace

AXES = {"width": (32, 64), "depth": (1, 2), "heads": (2, 4)}
G = M.IMAGE // M.PATCH


def batch():
    torch.manual_seed(0)
    return M.training_batch(M.BATCH)[0]


def patchify(x):
    x = x.reshape(x.shape[0], M.CHANNELS, G, M.PATCH, G, M.PATCH)
    return torch.einsum("nchpwq->nhwpqc", x).reshape(x.shape[0], G * G, M.PATCH * M.PATCH * M.CHANNELS)


class LinearPatch(M.Model):
    """x_embedder as a Linear over each patch's (p, q, c) values; INPUT: 'image' patchifies in the model."""
    INPUT, OUT = "image", "einsum"

    def __init__(self, width=32, depth=1, heads=2):
        super().__init__(width=width, depth=depth, heads=heads)
        self.x_embedder = torch.nn.Linear(M.PATCH * M.PATCH * M.CHANNELS, width)
        self.reset_parameters()

    def unpatchify(self, x):
        if self.OUT == "tokens":
            return x
        if self.OUT == "permute":
            x = x.reshape(x.shape[0], G, G, M.PATCH, M.PATCH, M.CHANNELS).permute(0, 5, 1, 3, 2, 4)
            return x.reshape(x.shape[0], M.CHANNELS, G * M.PATCH, G * M.PATCH)
        return super().unpatchify(x)

    def forward(self, x, t, y):
        if self.INPUT == "image":
            x = patchify(x)
        x = self.x_embedder(x) + self.pos_embed
        c = self.t_embedder(t) + self.y_embedder(y)
        for block in self.blocks:
            x = block(x, c)
        return self.unpatchify(self.final_layer(x, c))


def variant(input_form, out):
    return type(f"V_{input_form}_{out}", (LinearPatch,), {"INPUT": input_form, "OUT": out})


RUNS = []
for out in ("einsum", "permute", "tokens"):
    RUNS.append((f"image_in/{out}", variant("image", out), batch, {"x": "BCHW", "t": "B", "y": "B"}))
    RUNS.append((f"patches_in/{out}", variant("patches", out),
                 lambda: (lambda b: (patchify(b[0]), b[1], b[2]))(batch()), {"x": "BTF", "t": "B", "y": "B"}))
RUNS.append(("patches_in/tokens/float_t", variant("patches", "tokens"),
             lambda: (lambda b: (patchify(b[0]), b[1].float(), b[2]))(batch()), {"x": "BTF", "t": "B", "y": "B"}))

for name, cls, inputs, layouts in RUNS:
    try:
        trace(lambda width, depth, heads: cls(width=width, depth=depth, heads=heads), lambda _m: inputs(), None,
              layouts, axes=AXES)
        print(f"== {name}: TRACED")
    except Exception as error:
        print(f"== {name}: {type(error).__name__}: {error}")
        traceback.print_exc(limit=-2)
