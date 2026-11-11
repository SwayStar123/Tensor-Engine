"""A gain that is zero at init (in any entry, any traced build, at its use) cuts the gradient of what it multiplies.
Fixed (`F.layer_norm` / `F.rms_norm` with a zeros weight buffer, traced to ``constant_gain=0``): a structural zero
(`Norm.backward_zero`) that never changes. Learned (a norm's weight, a broadcast multiplier, a selection of either): the
rules read a gain at its init scale, so the frontend refuses it rather than read the gated gradient as live at step 1.
Found by the break-it pass and the reviews of the centred norm backward."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, Graph, derive_for, parameterize, trace
from tensor_engine.errors import FrontendError
from tensor_engine.nondegeneracy import onset_of
from tensor_engine.torch_model import GraphModel, Shape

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
    with pytest.raises(FrontendError, match="zero at init"):
        trace(lambda w: ZeroStartGain(w, kind), example, (32, 64), {"tokens": "BT"})


def test_a_zero_weight_read_as_one_plus_weight_is_not_refused():
    traced = trace(lambda w: ZeroStartGain(w, "multiplier", offset=True), example, (32, 64), {"tokens": "BT"})
    assert "lin.weight" not in derive_for(traced.graph, ADAM).unstepped


class SlicedGain(nn.Module):
    """head(z + layer_norm(lin(z), gamma[row])): the stored gain is not zero, the selected row can be."""

    def __init__(self, w, row):
        super().__init__()
        self.w, self.row = w, row
        self.emb, self.lin, self.head = nn.Embedding(V, w), nn.Linear(w, w, bias=False), nn.Linear(w, V, bias=False)
        self.gamma = nn.Parameter(torch.stack([torch.zeros(w), torch.ones(w)]))

    def forward(self, tokens):
        z = self.emb(tokens)
        return self.head(z + F.layer_norm(self.lin(z), (self.w,), self.gamma[self.row]))


def test_a_zero_selection_of_a_nonzero_gain_is_refused():
    torch.manual_seed(0)
    model = SlicedGain(64, 0).double()
    out = model(*example(model))
    (out * torch.randn_like(out)).sum().backward()
    assert torch.count_nonzero(model.lin.weight.grad) == 0
    with pytest.raises(FrontendError, match="zero at init"):
        trace(lambda w: SlicedGain(w, 0), example, (32, 64), {"tokens": "BT"})
    traced = trace(lambda w: SlicedGain(w, 1), example, (32, 64), {"tokens": "BT"})
    assert "lin.weight" not in derive_for(traced.graph, ADAM).unstepped


def dead_branch():
    """head(h + norm(h) * 0) with h = W x: the trained h feeds a fixed-zero-gain norm (`constant_gain=0`)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("din", base_size=8), encoding="dense"), d, "W")
    dead = g.norm(h, "dead", gain=False, constant_gain=0.0)
    g.loss(g.linear(g.add(h, dead, "sum"), g.dim("v", base_size=4), "head"))
    return g


def test_a_fixed_zero_gain_norm_never_changes():
    g = dead_branch()
    derivation = derive_for(g, ADAM)
    assert onset_of(derivation).change.get("dead") is None and derivation.delta.get("dead") is None
    torch.manual_seed(0)
    model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape({"din": 8, "d": 64, "v": 4}, {"width": 1.0},
                                                                         {})).double()
    x = {"x": torch.randn(2, 4, 8).double()}
    before = model(None, record=True, inputs=x)[1]["dead"][0].detach()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model(None, inputs=x)[0][0].sum().backward()
    optimizer.step()
    after = model(None, record=True, inputs=x)[1]["dead"][0]
    assert torch.count_nonzero(model.params[model.key("W", 0)].grad) > 0
    assert torch.count_nonzero(before) == 0 and torch.count_nonzero(after) == 0


class WidthZeroGain(nn.Module):
    """head(z + layer_norm(lin(z))) with the norm's weight zero only at width ``zero_at``."""

    def __init__(self, w, zero_at):
        super().__init__()
        self.emb, self.lin, self.head = nn.Embedding(V, w), nn.Linear(w, w, bias=False), nn.Linear(w, V, bias=False)
        self.norm = nn.LayerNorm(w, bias=False)
        nn.init.constant_(self.norm.weight, float(w != zero_at))

    def forward(self, tokens):
        z = self.emb(tokens)
        return self.head(z + self.norm(self.lin(z)))


@pytest.mark.parametrize("zero_at", [32, 64])
def test_a_gain_zero_in_one_traced_build_is_refused(zero_at):
    torch.manual_seed(0)
    model = WidthZeroGain(zero_at, zero_at).double()
    out = model(*example(model))
    (out * torch.randn_like(out)).sum().backward()
    assert torch.count_nonzero(model.lin.weight.grad) == 0
    with pytest.raises(FrontendError, match="zero at init"):
        trace(lambda w: WidthZeroGain(w, zero_at), example, (32, 64), {"tokens": "BT"})


class ConcatGain(nn.Module):
    """head(cat([a(z), b(z)]) * gain), gain zero over a's half: a's whole branch is gated off at init."""

    def __init__(self, w):
        super().__init__()
        self.emb, self.a, self.b = nn.Embedding(V, w), nn.Linear(w, w, bias=False), nn.Linear(w, w, bias=False)
        self.head = nn.Linear(2 * w, V, bias=False)
        self.gain = nn.Parameter(torch.cat([torch.zeros(w), torch.ones(w)]))

    def forward(self, tokens):
        z = self.emb(tokens)
        return self.head(torch.cat([self.a(z), self.b(z)], dim=-1) * self.gain)


class GroupGain(nn.Module):
    """head(z + group_norm(lin(z)) over two groups, the first group's gains zero: lin's first half is gated off."""

    def __init__(self, w):
        super().__init__()
        self.emb, self.lin, self.head = nn.Embedding(V, w), nn.Linear(w, 2 * w, bias=False), nn.Linear(2 * w, V)
        self.norm = nn.GroupNorm(2, 2 * w)
        with torch.no_grad():
            self.norm.weight[:w] = 0.0

    def forward(self, tokens):
        h = self.lin(self.emb(tokens))
        self.normed = h.transpose(1, 2)
        return self.head(h + self.norm(self.normed).transpose(1, 2))


def gated_gradients(make, w=64):
    """The executed gradient into what the zero entries gate: a's weight (concat), the first group's norm input."""
    torch.manual_seed(0)
    model = make(w).double()
    if make is GroupGain:
        model.register_forward_hook(lambda module, args, out: module.normed.retain_grad())
    out = model(*example(model))
    (out * torch.randn_like(out)).sum().backward()
    return (model.a.weight.grad, model.b.weight.grad) if make is ConcatGain else \
        (model.normed.grad[:, :w], model.normed.grad[:, w:])


@pytest.mark.parametrize("make", [ConcatGain, GroupGain], ids=["concat", "group_norm"])
def test_a_gain_with_a_zero_entry_is_refused(make):
    gated, kept = gated_gradients(make)
    assert torch.count_nonzero(gated) == 0 and torch.count_nonzero(kept) > 0
    with pytest.raises(FrontendError, match="zero at init"):
        trace(make, example, (32, 64), {"tokens": "BT"})
