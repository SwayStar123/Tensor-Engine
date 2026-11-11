"""A gain that is zero at init cuts the gradient upstream of it. Fixed (`F.layer_norm` / `F.rms_norm` with a zeros
weight buffer, traced to ``constant_gain=0``): a structural zero (`Norm.backward_zero`), the parameter upstream not
stepped. Learned (a norm's weight, a broadcast multiplier): the rules read a gain at its init scale, so the frontend
refuses it rather than read it as Theta(1) with the upstream gradient live at step 1. Found by the break-it pass on the
centred norm backward."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, derive_for, trace
from tensor_engine.errors import FrontendError

V, T = 16, 4
WIDTHS = (64, 256, 1024)
NORMS = {"layer": F.layer_norm, "rms": F.rms_norm}


class FrozenZeroGainNorm(nn.Module):
    """head(z + norm(lin(z)) * 0): lin's only path to the loss runs through the zero-gain norm; the head still trains."""

    def __init__(self, w, kind):
        super().__init__()
        self.w, self.kind = w, kind
        self.emb, self.lin, self.head = nn.Embedding(V, w), nn.Linear(w, w, bias=False), nn.Linear(w, V, bias=False)
        self.register_buffer("frozen_gain", torch.zeros(w))

    def forward(self, tokens):
        z = self.emb(tokens)
        return self.head(z + NORMS[self.kind](self.lin(z), (self.w,), self.frozen_gain))


def example(_model):
    return (torch.randint(0, V, (2, T)),)


@pytest.mark.parametrize("kind", sorted(NORMS))
@pytest.mark.parametrize("width", WIDTHS)
def test_the_executed_gradient_through_a_zero_gain_norm_is_identically_zero(kind, width):
    torch.manual_seed(0)
    model = FrozenZeroGainNorm(width, kind).double()
    out = model(*example(model))
    (out * torch.randn_like(out)).sum().backward()
    assert torch.count_nonzero(model.lin.weight.grad) == 0
    assert torch.count_nonzero(model.head.weight.grad) > 0


@pytest.mark.parametrize("kind", sorted(NORMS))
def test_a_zero_gain_norm_cuts_the_gradient_upstream(kind):
    traced = trace(lambda w: FrozenZeroGainNorm(w, kind), example, (32, 64), {"tokens": "BT"})
    norm = next(op for op in traced.graph.ops if op.kind == "norm")
    assert norm.attrs["constant_gain"] == 0.0 and norm.attrs["norm_kind"] == kind
    assert "lin.weight" in derive_for(traced.graph, ADAM).unstepped


LEARNED = {"layer_norm": lambda w: nn.LayerNorm(w, bias=False), "rms_norm": nn.RMSNorm,
           "multiplier": lambda w: Multiplier(w)}


class Multiplier(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(w))

    def forward(self, x):
        return x * self.weight


class ZeroStartGain(nn.Module):
    """head(z + gain(lin(z))) with the learned gain's weight zeroed (``offset``: read as 1 + weight, Gemma's form)."""

    def __init__(self, w, kind, offset=False):
        super().__init__()
        self.offset = offset
        self.emb, self.lin, self.head = nn.Embedding(V, w), nn.Linear(w, w, bias=False), nn.Linear(w, V, bias=False)
        self.gain = LEARNED[kind](w) if not offset else Multiplier(w)
        nn.init.zeros_(self.gain.weight)

    def forward(self, tokens):
        z = self.emb(tokens)
        h = self.lin(z)
        return self.head(z + (h * (1 + self.gain.weight) if self.offset else self.gain(h)))


@pytest.mark.parametrize("kind", sorted(LEARNED))
def test_a_learned_gain_starting_at_zero_cuts_the_first_gradient_and_is_refused(kind):
    torch.manual_seed(0)
    model = ZeroStartGain(64, kind).double()
    out = model(*example(model))
    (out * torch.randn_like(out)).sum().backward()
    assert torch.count_nonzero(model.lin.weight.grad) == 0 and torch.count_nonzero(model.gain.weight.grad) > 0
    with pytest.raises(FrontendError, match="is zero at init"):
        trace(lambda w: ZeroStartGain(w, kind), example, (32, 64), {"tokens": "BT"})


def test_a_zero_weight_read_as_one_plus_weight_is_not_refused():
    traced = trace(lambda w: ZeroStartGain(w, "multiplier", offset=True), example, (32, 64), {"tokens": "BT"})
    assert "lin.weight" not in derive_for(traced.graph, ADAM).unstepped
