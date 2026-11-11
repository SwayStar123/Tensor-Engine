"""Second break-it round on `executed_axes`: recorded axes executed outside the resolver, each attempt run through
`GraphModel` in float64. A grouped `feature_softmax` executes its nonnegative recorded position axis at any rank
(copy facts read it on the recorded layout); `Rope.demand` (liveness) reads positions at axis 1 while `Rope.run`
reads the recorded ``position_axis``; a `Reduction` built without `Reduction.of` carries explicit axes but no rank."""
from fractions import Fraction as F

import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Propagation, derive_for
from tensor_engine.graph import Reduction
from tensor_engine.liveness import liveness
from tensor_engine.onset import onset
from tensor_engine.parameterization import parameterize
from tensor_engine.torch_model import GraphModel, Shape

INIT = Assumptions(gradient_scale="init", propagation=Propagation(default=None))
WITH, WITHOUT = (2, 3, 6), (2, 6)            # x with and without its position axis (of extent 3)


def model_of(g: Graph, base: dict) -> GraphModel:
    d = derive_for(g, ADAM, INIT)
    torch.manual_seed(0)
    return GraphModel(g, d, parameterize(d, ADAM), Shape(base, {"width": 1}, {})).double()


def gradient(g: Graph, base: dict, name: str, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``name``'s executed loss gradient at init and the loss input."""
    model = model_of(g, base)
    weight = model.params[model.key(name, 0)]
    (out,), _ = model(None, record=True, inputs={"x": x})
    gw, = torch.autograd.grad((out * torch.randn_like(out)).sum(), (weight,))
    return gw, out.detach()


# ----- a grouped softmax's nonnegative position axis ------------------------------------------------------------------
GROUPED = {"in": 6, "k": 3, "v": 4}


def grouped_copies() -> Graph:
    """Values t = expand(U x), copies along k, through a softmax grouped (0, 0, 1) over recorded axis 1 (the position
    axis of t's layout (batch, 1, k, v)), mixed over k by a gainless LayerNorm of W x."""
    g = Graph()
    k, v = g.dim("k", base_size=3), g.dim("v", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    t = g.expand(g.linear(x, (v,), "U"), (k, v), "t", new=(0,))
    s = g.group_softmax(t, 1, (0, 0, 1), "s")
    g.loss(g.mix(g.norm(g.linear(x, (k,), "W"), "z", gain=False, kind="layer"), s, k, "m"))
    return g


def test_grouped_copies_at_the_recorded_rank_are_null_executed():
    """Control: at the recorded rank axis 1 is the position axis, the values stay copies along k, W's gradient is 0."""
    g = grouped_copies()
    assert "W" in onset(g).block_null
    assert "exact cancellation" in {s.name for s in derive_for(g, ADAM, INIT).param_stated["W"]}
    gw, out = gradient(g, GROUPED, "W", torch.randn(*WITH, dtype=torch.double))
    assert float(gw.abs().max()) < 1e-12 and float(out.abs().max()) < 1e-12


@pytest.mark.xfail(strict=True, reason="bypass: FeatureSoftmax.run / _in_groups execute a grouped softmax's recorded "
                   "nonnegative `axis` (stored `axis % len(layout)`) at any rank, not through `executed_axes.at_layout`;"
                   " position-less, axis 1 is k, the groups (0, 0, 1) break the copies `copy_flow` keeps, and W's "
                   "certified-null gradient (block_null, `exact cancellation`) is O(1)")
def test_grouped_copies_position_less_are_null_or_refused():
    g = grouped_copies()
    assert "W" in onset(g).block_null
    try:
        gw, out = gradient(g, GROUPED, "W", torch.randn(*WITHOUT, dtype=torch.double))
    except ValueError:
        return
    assert float(gw.abs().max()) < 1e-12 and float(out.abs().max()) < 1e-12, float(gw.abs().max())


# ----- rope's recorded position axis and its liveness -----------------------------------------------------------------
ROPED = {"in": 6, "h": 2, "d": 4, "e": 2, "out": 2}


def roped(permuted: bool) -> Graph:
    """W x on (h, d), (``permuted``: laid out (batch, h, position, d), rope's ``position_axis`` 2), rotated over d,
    laid back, and read on d's first half [0, 1/2) only."""
    g = Graph()
    h, d = g.dim("h", base_size=2), g.dim("d", base_size=4)
    y = g.linear(g.input("x", g.dim("in"), encoding="dense"), (h, d), "W")
    if permuted:
        y = g.reshape(y, (h, d), "p", order=(0, 2, 1, 3))
    r = g.rope(y, "r", d)
    if permuted:
        assert r.producer.attrs["position_axis"] == 2
        r = g.reshape(r, (h, d), "q", order=(0, 2, 1, 3))
    s = g.slice(r, (h, g.dim("e", base_size=2)), "s", select={1: (F(0), F(1, 2))})
    g.loss(g.linear(s, g.dim("out"), "R"))
    return g


def live_and_moved(permuted: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """W's live entries (`liveness`) and the entries its executed gradient moves, at one input."""
    g = roped(permuted)
    x = torch.randn(2, 5, 6, dtype=torch.double)
    model = model_of(g, ROPED)
    live = liveness(model, inputs={"x": x}).params[model.key("W", 0)]
    gw, _ = gradient(g, ROPED, "W", x)
    return live, gw.abs() > 1e-12


def test_rope_liveness_matches_execution_on_the_canonical_layout():
    """Control: positions at axis 1, every entry of W live and moved (the rotation mixes d's halves)."""
    live, moved = live_and_moved(False)
    assert bool(live.all()) and torch.equal(live, moved)


@pytest.mark.xfail(strict=True, reason="bypass: Rope.demand reads positions at executed axis 1 (`shape[1]`) while "
                   "Rope.run moves the recorded `position_axis` (2 on a permuted layout): liveness takes h as the "
                   "position, finds sin = 0 at h = 0 and reports W's (h = 0, second half of d) entries dead, which the "
                   "executed gradient moves")
def test_rope_liveness_matches_execution_on_a_permuted_layout():
    live, moved = live_and_moved(True)
    assert torch.equal(live, moved), (live.int(), moved.int())


# ----- a Reduction built without `Reduction.of` ------------------------------------------------------------------------
@pytest.mark.xfail(strict=True, reason="`Reduction(extents, axes)` without `Reduction.of` carries nonnegative axes and "
                   "rank None, which `Graph.norm` accepts: `Reduction.executed` refuses no rank, so position-less the "
                   "norm over recorded axis 2 (k) silently normalises v")
def test_a_reduction_without_a_rank_is_refused_at_another_rank():
    g = Graph()
    k, v = g.dim("k", base_size=3), g.dim("v", base_size=4)
    y = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, v), "W")
    g.loss(g.norm(y, "z", gain=False, over=Reduction((k,), axes=(2,)), kind="layer"))
    model = model_of(g, {"in": 6, "k": 3, "v": 4})
    model(None, inputs={"x": torch.randn(*WITH, dtype=torch.double)})
    with pytest.raises(ValueError):
        model(None, inputs={"x": torch.randn(*WITHOUT, dtype=torch.double)})
