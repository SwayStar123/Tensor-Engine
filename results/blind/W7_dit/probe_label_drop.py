"""Probe: DiT's classifier-free-guidance label dropout (labels replaced by a null class with probability 0.1 in
training, an extra embedding row) on the MHA / token-output variant; trace only."""
import torch
import torch.nn as nn

import probe_variants3 as P
from tensor_engine import trace

DROP = 0.1


class Drop(P.Variant):
    OUT = "tokens"

    def __init__(self, width=32, depth=1, heads=2):
        super().__init__(width=width, depth=depth, heads=heads)
        self.y_embedder = nn.Embedding(P.M.CLASSES + 1, width)
        self.reset_parameters()

    def forward(self, x, t, y):
        drop = torch.rand(y.shape[0]) < DROP
        y = torch.where(drop, P.M.CLASSES, y)
        return super().forward(x, t, y)


try:
    trace(lambda width, depth, heads: Drop(width=width, depth=depth, heads=heads), lambda _m: P.batch(), None,
          {"x": "BCHW", "t": "B", "y": "B"}, axes=P.AXES)
    print("== label_drop: TRACED")
except Exception as error:
    print(f"== label_drop: {type(error).__name__}: {error}")
