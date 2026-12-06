"""A parameter read through a value-changing map of its fixed initial constant (`Graph.fixed_inits`): CLIP's
learned log-temperature ``logits = cos(i, t) * exp(s)`` and a ``(1 + g)`` residual gain."""
import copy
import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, LION, MUON, SGD, Mono, derive_for, trace
from tensor_engine.errors import DerivationError

pytestmark = pytest.mark.on_change("tensor_engine/solve.py", "tensor_engine/rules.py", "tensor_engine/onset.py",
                                   "tensor_engine/calculus.py", "tensor_engine/primitives/",
                                   "tensor_engine/graph.py")

V, T, B = 32, 4, 64


class ClipPaired(nn.Module):
    """Two towers, paired logits with a learned log-temperature (probe case 12b); ``frozen``: towers not trained."""

    def __init__(self, width, frozen=False):
        super().__init__()
        self.i = nn.Sequential(nn.Linear(6, width), nn.GELU(), nn.Linear(width, width))
        self.emb = nn.Embedding(V, width)
        self.t = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        for tower in (self.i, self.emb, self.t):
            tower.requires_grad_(not frozen)

    def forward(self, image, tokens):
        i = F.normalize(self.i(image), dim=-1)
        t = F.normalize(self.t(self.emb(tokens).mean(1)), dim=-1)
        return (i * t).sum(-1, keepdim=True) * self.logit_scale.exp()


class GatedBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.f = nn.Linear(width, width)
        self.g = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return x + self.f(x) * (1 + self.g)


class GatedStack(nn.Module):
    def __init__(self, depth, width=32):
        super().__init__()
        self.inp, self.out = nn.Linear(6, width), nn.Linear(width, 3)
        self.blocks = nn.ModuleList(GatedBlock(width) for _ in range(depth))

    def forward(self, x):
        x = self.inp(x)
        for block in self.blocks:
            x = block(x)
        return self.out(x)


@pytest.fixture(autouse=True)
def float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def clip_example(_model):
    return torch.randn(B, 6), torch.randint(0, V, (B, T))


def clip(frozen):
    build = lambda width: ClipPaired(width, frozen)      # noqa: E731
    return build, trace(build, clip_example, (8, 16), {"image": "BF", "tokens": "BT"})


def test_log_temperature_is_a_fixed_constant_of_the_graph():
    _, traced = clip(False)
    assert traced.graph.fixed_inits == {"logit_scale"}
    assert "regular map of a constant parameter" in [s.name for s in derive_for(traced.graph, ADAM).stated]
    with pytest.raises(DerivationError, match="fixed constant: \\['logit_scale'\\]"):
        derive_for(traced.graph, ADAM, init={"logit_scale": Mono.of(width=1)})
    with pytest.raises(DerivationError, match="effective init cannot be zero"):
        derive_for(traced.graph, ADAM, init={"logit_scale": "zero"})
    zeroed = copy.deepcopy(traced.graph)
    zeroed.params["logit_scale"].zero_init = True
    with pytest.raises(DerivationError, match="effective init cannot be zero"):
        derive_for(zeroed, ADAM)


def test_pretrained_log_temperature_keeps_its_fixed_constant():
    """Its pretraining derivation pins the same init, so the pin and the pretrained init agree."""
    _, traced = clip(False)
    graph = copy.deepcopy(traced.graph)
    graph.freeze("logit_scale", pretrained=True)
    d = derive_for(graph, ADAM)
    assert d.params["logit_scale"].sigma == Mono() and d.pretraining["logit_scale"][0] == Mono()


@pytest.mark.parametrize("optimizer", [ADAM, SGD, LION, MUON], ids=["adam", "sgd", "lion", "muon"])
def test_a_stacked_mapped_gain_is_pinned_under_every_step(optimizer):
    """Inside a depth stack the (1 + g) gain keeps its init at its constant and its step at most O(1) along width and
    depth, whatever the optimizer's step law; the branch's 1/L goes to f."""
    traced = trace(GatedStack, lambda _m: (torch.randn(B, 6),), None, {"x": "BF"},
                   axes={"width": (16, 32), "depth": (1, 2)})
    (gate,) = traced.graph.fixed_inits
    d = derive_for(traced.graph, optimizer)
    assert d.params[gate].sigma == Mono() and d.params[gate].mu.le(Mono())
    assert d.params["blocks.0.f.weight"].sigma.get("depth") < 0
