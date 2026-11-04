"""A parameter whose parts reach the loss on their own paths (`parts`): a fused q / k / v projection.
With an exchange for every part (q against k through their product, v against the output projection) the fused rule is
the separate one's gauge image and every part binds; without one (no output projection) the shared rule starves the
value slice, which the derivation reports. Measured on the user's module (`slope_null`)."""
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tests.slope_null import band, slopes
from tensor_engine import ADAM, MUON, SGD, derive_for, parameterize, trace
from tensor_engine.parts import split, starved

T, V, HEADS = 4, 32, 2
RATIOS = (2, 4, 8, 16)          # widths 16 to 128: the delta slopes' finite-width bias stays inside the band


class Attention(nn.Module):
    """Embedding, pre-norm attention added to the stream, norm, head. ``slicing``: "separate" q / k / v projections,
    or one fused projection cut by "chunk" or by a head-major "unbind" (with a bias, as timm and GPT-2 have)."""

    def __init__(self, width, slicing="chunk", out_proj=True):
        super().__init__()
        self.slicing, self.out_proj = slicing, out_proj
        self.emb, self.norm1, self.norm2 = nn.Embedding(V, width), nn.LayerNorm(width), nn.LayerNorm(width)
        if slicing == "separate":
            self.q, self.k, self.v = (nn.Linear(width, width, bias=False) for _ in range(3))
        else:
            self.qkv = nn.Linear(width, 3 * width, bias=slicing == "unbind")
        self.o = nn.Linear(width, width, bias=False) if out_proj else None
        self.head = nn.Linear(width, V, bias=False)

    def forward(self, tokens):
        x = self.emb(tokens)
        h = self.norm1(x)
        b = x.shape[0]
        if self.slicing == "unbind":
            q, k, v = self.qkv(h).view(b, T, 3, HEADS, -1).permute(2, 0, 3, 1, 4).unbind(0)
        else:
            if self.slicing == "chunk":
                q, k, v = self.qkv(h).chunk(3, -1)
            else:
                q, k, v = self.q(h), self.k(h), self.v(h)
            q, k, v = (t.view(b, T, HEADS, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, T, -1)
        return self.head(self.norm2(x + (self.o(a) if self.out_proj else a)))


def example(_model):
    return (torch.randint(0, V, (2, T)),)


def derived(build, optimizer=ADAM):
    traced = trace(build, example, (8, 16), {"tokens": "BT"})
    return traced, derive_for(traced.graph, optimizer)


def slices(derivation):
    """The fused projection's q, k, v slices, in graph order."""
    readers = {p.reader for p in split(derivation.graph)[1].values() if p.param == "qkv.weight"}
    return [op.output.name for op in derivation.graph.ops if op.output.name in readers]


def outputs(derivation, projections):
    """The q, k, v tensors of the separate model: its projections' outputs."""
    return [next(op.output.name for op in derivation.graph.ops if op.param is not None and op.param.name == f"{p}.weight")
            for p in projections]


def branch(derivation):
    """The attention branch the stream adds: the stream add's input that is not the embedding."""
    add = next(op for op in derivation.graph.ops if op.kind == "add")
    return next(t.name for t in add.inputs if t.name != "emb.weight")


@pytest.mark.parametrize("optimizer", [ADAM, SGD, MUON], ids=["adam", "sgd", "muon"])
@pytest.mark.parametrize("slicing", ["chunk", "unbind"])
def test_value_slice_without_exchange_is_reported_with_its_separate_rule(slicing, optimizer):
    """Without an output projection the value slice has nothing to trade scale with: the fused rule (bound by the
    scores) starves it, and its maximum alone is the separate model's value rule; with one, every slice binds."""
    _, fused = derived(lambda w: Attention(w, slicing, out_proj=False), optimizer)
    _, separate = derived(lambda w: Attention(w, "separate", out_proj=False), optimizer)
    value = slices(fused)[2]
    found = {(s.part.reader, s.kind): s.alone for s in starved(fused) if s.part.param == "qkv.weight"}
    v = separate.params["v.weight"]
    assert found == {(value, "sigma"): v.sigma.get("width"), (value, "mu"): v.mu.get("width")}
    assert any("qkv.weight" in issue.params and value in issue for issue in fused.issues)
    _, exchanged = derived(lambda w: Attention(w, slicing), optimizer)
    assert not starved(exchanged)


def measured(build):
    traced, d = derived(build)
    return d, slopes(build, example, traced, d, parameterize(d, ADAM), ADAM, ratios=RATIOS, allow_unobservable=True)


@pytest.fixture
def float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def differential(fused, separate, pairs):
    """Per (quantity, fused tensor, separate tensor): the engine's slope difference, the measured one and its band,
    both models' nulls combined (the seed sets draw the same normals, but the models' base constants differ, e.g.
    the q and k inits' product, which moves the scores' softmax at finite width: the paired spread is not their
    null)."""
    out = {}
    for quantity in ("forward", "delta"):
        for f, s in pairs:
            (ef, mf), (es, ms) = fused[quantity, f], separate[quantity, s]
            out[quantity, f, s] = (ef - es, mf.mean() - ms.mean(), math.hypot(band(mf), band(ms)))
    return out


def test_fused_projection_is_the_separate_rule_up_to_exchanges(float64):
    """Fused q / k / v with an output projection: each slice moves at the engine's exponents, and against the separate
    model the slices differ by the exchange (q, v down and k up by the same power) while the attention branch and the
    stream do not; the slices' alternative (no exchange: the separate exponents) lies outside the band."""
    d, fused = measured(lambda w: Attention(w))
    e, separate = measured(lambda w: Attention(w, "separate"))
    for name in slices(d):
        engine, slope = fused["forward", name]
        assert abs(slope.mean() - engine) <= band(slope), name
    shared = [("o.weight", "o.weight"), ("add", "add")]
    pairs = list(zip(slices(d), outputs(e, "qkv"))) + shared
    for (quantity, f, s), (engine, diff, null) in differential(fused, separate, pairs).items():
        assert abs(diff - engine) <= null, (quantity, f, s)
        if (f, s) in shared:
            assert engine == 0
        else:
            assert engine != 0 and abs(diff) > null, (quantity, f, s)


def test_starved_value_slice_moves_the_stream_less_than_the_separate_one(float64):
    """Without an output projection the fused rule's attention branch (the value slice's write to the stream) is
    measured below the separate model's at init and per step, by the engine's gap; the gap is not zero."""
    d, fused = measured(lambda w: Attention(w, out_proj=False))
    e, separate = measured(lambda w: Attention(w, "separate", out_proj=False))
    for (quantity, f, s), (engine, diff, null) in differential(fused, separate, [(branch(d), branch(e))]).items():
        assert engine < 0
        assert abs(diff - engine) <= null, quantity
        assert abs(diff) > null, quantity
