"""A one-mixer LM around the engine's `delta_rule` op: a gated-DeltaNet read with projection order and key depth as data."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.torch_ops import delta_rule  # bare name: fx autowrap sees module globals only

V, T, HEADS = 32, 4, 2
LAYOUTS = {"tokens": "BT"}
BASE = 64


class Mixer(nn.Module):
    """``order``: the order the projections run in; ``deep_key``: the key through two projections."""

    def __init__(self, w, erase=True, decay=True, normalize=True, order="qvk", deep_key=False):
        super().__init__()
        self.erase, self.normalize, self.order = erase, normalize, order
        self.q, self.k, self.v, self.o = (nn.Linear(w, w, bias=False) for _ in range(4))
        if deep_key:
            self.k = nn.Sequential(nn.Linear(w, w, bias=False), nn.Linear(w, w, bias=False))
        self.b = nn.Linear(w, HEADS, bias=False) if erase else None
        self.g = nn.Linear(w, w, bias=False) if decay else None

    def forward(self, x):
        b, t, w = x.shape
        shape = (b, t, HEADS, w // HEADS)
        projected = {name: getattr(self, name)(x).view(shape) for name in self.order}
        q, k, v = projected["q"], projected["k"], projected["v"]
        if self.normalize:
            k = F.normalize(k, dim=-1)
        beta = None if self.b is None else torch.sigmoid(self.b(x))
        decay = None if self.g is None else torch.sigmoid(self.g(x)).view(shape)
        return self.o(delta_rule(q, k, v, decay, beta, erase=self.erase).reshape(b, t, w))


class LM(nn.Module):
    def __init__(self, w, **mixer):
        super().__init__()
        self.emb, self.norm, self.head = nn.Embedding(V, w), nn.LayerNorm(w), nn.Linear(w, V, bias=False)
        self.mixer = Mixer(w, **mixer)

    def forward(self, tokens):
        h = self.emb(tokens)
        return self.head(h + self.mixer(self.norm(h)))


def example(_model):
    return (torch.randint(0, V, (1, T)),)
