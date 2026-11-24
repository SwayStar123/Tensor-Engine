"""Probe: equivalent writings of DiT's unpatchify on the MHA variant (probe_variants3); trace only."""
import torch
import torch.nn.functional as F

import model as M
import probe_variants3 as P
from tensor_engine import trace

G = M.IMAGE // M.PATCH


def fold(x):            # rows ordered (c, p, q): F.fold's channel x kernel order
    return F.fold(x.transpose(1, 2), (M.IMAGE, M.IMAGE), M.PATCH, stride=M.PATCH)


def pixel_shuffle(x):   # rows ordered (c, p, q)
    return F.pixel_shuffle(x.transpose(1, 2).reshape(x.shape[0], -1, G, G), M.PATCH)


def unflatten(x):
    x = x.unflatten(1, (G, G)).unflatten(3, (M.PATCH, M.PATCH, M.CHANNELS))
    return x.permute(0, 5, 1, 3, 2, 4).flatten(4, 5).flatten(2, 3)


for name, fn in (("fold", fold), ("pixel_shuffle", pixel_shuffle), ("unflatten", unflatten)):
    cls = type(name, (P.Variant,), {"unpatchify": lambda self, x, fn=fn: fn(x)})
    try:
        trace(lambda width, depth, heads: cls(width=width, depth=depth, heads=heads), lambda _m: P.batch(), None,
              {"x": "BCHW", "t": "B", "y": "B"}, axes=P.AXES)
        print(f"== {name}: TRACED")
    except Exception as error:
        print(f"== {name}: {type(error).__name__}: {error}")
