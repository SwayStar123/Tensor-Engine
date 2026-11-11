"""A norm with a fixed zero gain (`F.layer_norm` / `F.rms_norm` with a zeros weight buffer, traced to
``constant_gain=0``) has an identically zero input gradient, on every draw and at every step. The norm's backward rule
reads its gain as Θ(1) (`GAIN` ignores ``constant_gain``) and the gradient as attained, and no stated premise is
violated (the share premises are vacuous for u = gain * dy = 0): the parameter upstream of it is stepped as if its
gradient were n^-1. Found by the break-it pass on the centred norm backward (commit 12d1d38a5)."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, SGD, derive_for, trace
from tensor_engine.solve import unattained_gradients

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


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize("kind", sorted(NORMS))
def test_a_zero_gain_norm_backward_is_not_read_as_attained(kind, optimizer):
    traced = trace(lambda w: FrozenZeroGainNorm(w, kind), example, (32, 64), {"tokens": "BT"})
    norm = next(op for op in traced.graph.ops if op.kind == "norm")
    assert norm.attrs["constant_gain"] == 0.0 and norm.attrs["norm_kind"] == kind
    derivation = derive_for(traced.graph, optimizer)
    _, unattained = unattained_gradients(traced.graph, derivation.assumptions, set())
    x = norm.inputs[0]
    assert x.name not in derivation.grad or x in unattained or "lin.weight" in derivation.unstepped
