"""Break-it regressions for the TP limit's normaliser tail (`norm._tail_guard`, `Primitive.vanishing_order`).

Each case is a normaliser over a fixed statistic of 8 entries whose input vanishes with order <= 4 (measured on the
executed model: P(||x|| <= rho) ~ rho^k, `order`) behind a producer that is not the delta rule
(a gated product, a sum, a reshape, an act): the order is derived along the producers, so at eps 0 (eps-free in the
limit) the gradient through the normaliser is refused; at a positive eps (kept by the limit at order 0) it is read
under `FIXED_EPS_PARTICLES`. The control (a plain projection, Gaussian over 8 entries) stays stated only."""

import math
from tensor_engine.objectives import CROSS_ENTROPY
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.graph import Dim, Reduction
from tensor_engine.primitives import of
from tensor_engine.assumptions import ACT_ZEROS_IN_RANGE, FIXED_EPS_PARTICLES, NORMALISER_TAIL
from tensor_engine.primitives import norm as norm_module
from tensor_engine.primitives.norm import Orders, _degenerate, _reach
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.series import Series
from tensor_engine.validate import _ratios_of

from .tp_checks import data

BASE = {"in": 16, "d": 16, "heads": 4, "dk": 8, "dv": 8, "dv2": 8, "hv": 32, "out": 8}
ROWS = 100_000


def order(norms: torch.Tensor, quantile: float, shrink: float) -> tuple[float, float]:
    """(k, its standard error) from the counts below rho and rho / shrink, rho the norms' ``quantile`` (so the outer
    count is fixed and the inner one binomial: Var log = 1 / inner - 1 / outer)."""
    rho = norms.quantile(quantile).item()
    near, nearer = (norms <= rho).sum().item(), (norms <= rho / shrink).sum().item()
    return math.log(near / nearer) / math.log(shrink), math.sqrt(1 / nearer - 1 / near) / math.log(shrink)


def _stages(variant: str):
    g = Graph()
    heads, dk, dv, d = g.dim("heads", width=1), g.dim("dk"), g.dim("dv"), g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")

    def gated(tag: str):
        s = g.linear(h, (heads,), f"W_s{tag}")
        return g.mul(g.linear(h, (heads, dv), f"W_v{tag}"), g.expand(s, (heads, dv), f"se{tag}", new=(1,)), f"m{tag}")

    def delta():
        q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
        return g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o")
    match variant:
        case "gated":
            x = gated("")
        case "gated_reshape":
            x = g.reshape(gated(""), (heads, dv), "xn")
        case "gated_sum":
            x = g.add(gated("1"), gated("2"), "xn")
        case "delta_act":
            x = g.act(delta(), "tanh", name="xn")
        case "delta_linear":
            x = g.linear(delta(), (heads, g.dim("dv2")), "xn")
        case "delta_reshape":
            x = g.reshape(g.reshape(delta(), (g.dim("hv", width=1),), "merge0"), (heads, dv), "xn")
        case "control":
            x = g.linear(h, (heads, dv), "xn")
        case "control_act":
            x = g.act(g.linear(h, (heads, dv), "xa"), "tanh", name="xn")
    return g, x


def build(variant: str, kind: str = "rms", clamp: bool = False, eps: float = 0.0) -> tuple[Graph, str]:
    g, x = _stages(variant)
    o = g.norm(x, "on", gain=False, over=(x.dims[-1],), kind=kind, clamp=clamp, eps=eps)
    g.loss(g.linear(g.reshape(o, (g.dim("hv_out", width=1),), "merge"), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g, x.name


@torch.no_grad()
def measured_order(graph: Graph, name: str, d) -> tuple[float, float]:
    """The executed model's order of the normaliser's input (positions = 1: the delta rule's first read)."""
    net = _executed(graph, {**BASE, "hv_out": 32}, d)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(ROWS, 1, BASE["in"], generator=gen, dtype=torch.float64)
    _, recorded = net(None, record=True, inputs={"x": x})
    return order(recorded[name][0].norm(dim=-1).flatten(), 0.1, 2.0)


def _executed(graph: Graph, base: dict, d) -> GraphModel:
    """The engine-rendered model at ``base`` in float64."""
    return GraphModel(graph, d, parameterize(d, ADAM), Shape(base, _ratios_of({"width": 1.0}), {})).double()


def limit_of(graph: Graph, d=None) -> LimitModel:
    if d is None:
        d = derive_for(graph, ADAM)
    limit = LimitModel(graph, d, parameterize(d, ADAM), ADAM, {**BASE, "hv_out": 32}, virtual=8, sample=32, seed=0)
    tokens, _, inputs = data(positions=4, dense=8)
    limit.forward(tokens, inputs=inputs)
    return limit


CASES = [("gated", "rms", False), ("gated", "l2", False), ("gated", "l2", True), ("gated_sum", "rms", False),
         ("gated_reshape", "rms", False),
         ("delta_act", "rms", False), ("delta_linear", "rms", False), ("delta_reshape", "rms", False)]
# the order `Orders` derives: none behind a product or a sum, the delta rule's 1 through an act, a map, a reshape
DERIVED = {"gated": None, "gated_sum": None, "gated_reshape": None, "delta_act": 1, "delta_linear": 1,
           "delta_reshape": 1}


def _refused_by_on(limit: LimitModel) -> bool:
    """Whether the normaliser "on" refused a gradient (`norm._tail_guard`: through it, or through its input's
    producer's non-radial inputs, `Tape.refuse_gradient`)."""
    return any(why.startswith("on@0: ") for node in limit.values.values() for why in node.grad_refused)


@pytest.mark.parametrize("variant, kind, clamp", CASES, ids=[f"{v}-{k}{'-clamp' if c else ''}" for v, k, c in CASES])
def test_a_low_order_input_behind_any_producer_refuses_the_gradient_through_its_normaliser(variant, kind, clamp):
    """`NORMALISER_TAIL` (a bounded input density near 0 over the 8 entries) fails here: the input is a scalar score
    times a vector, or the delta rule's first read behind an act or reshape, so ||x|| vanishes with order <= 4
    (`measured_order`: 100k first-position rows, quantile 0.1 against half of it). The gradient through the normaliser
    is refused at eps 0 (`Tape.refuse_gradient`); at eps 1e-12 it rests on `FIXED_EPS_PARTICLES` instead."""
    graph, name = build(variant, kind, clamp)
    d = derive_for(graph, ADAM)
    k, se = measured_order(graph, name, d)
    assert k + 3 * se <= 4, (k, se)
    assert Orders(None).of(graph.tensors[name], 8) == DERIVED[variant]
    limit = limit_of(graph, d)
    assert _refused_by_on(limit), (limit.refusals, [s.name for _, s in limit.stated])
    limit = limit_of(build(variant, kind, clamp, 1e-12)[0])
    assert not _refused_by_on(limit) and ("on", FIXED_EPS_PARTICLES) in limit.stated, limit.refusals


def test_the_control_of_independent_vectors_vanishes_fast_and_stays_stated():
    """Negative control: x = a plain projection, Gaussian over 8 entries: order > 4 measured, the
    tail only stated at eps 0, nothing at eps 1e-12 (eps kept, the order above the threshold), no gradient refused."""
    graph, name = build("control")
    d = derive_for(graph, ADAM)
    k, se = measured_order(graph, name, d)
    assert k - 3 * se > 4, (k, se)
    limit = limit_of(graph, d)
    assert limit.refusals == [] and ("on", NORMALISER_TAIL) in limit.stated
    limit = limit_of(build("control", eps=1e-12)[0])
    assert limit.refusals == [] and not [s for n, s in limit.stated if n == "on"], limit.stated


def test_an_order_read_through_an_activation_rests_on_its_zero_range():
    """tanh of the control's projection: order 8 through its certified simple zero at 0, so the normaliser rests on
    `ACT_ZEROS_IN_RANGE` beside `NORMALISER_TAIL`; the plain control reads no activation and states no such premise."""
    limit = limit_of(build("control_act")[0])
    assert limit.refusals == [] and {("on", NORMALISER_TAIL), ("on", ACT_ZEROS_IN_RANGE)} <= set(limit.stated)
    assert ("on", ACT_ZEROS_IN_RANGE) not in limit_of(build("control")[0]).stated


@pytest.mark.parametrize("eps, expected", [(0.0, float("inf")), (1e-12, 8)], ids=["eps-free", "eps"])
def test_a_norm_over_its_whole_statistic_vanishes_like_its_input_unless_eps_free(eps, expected):
    """|y| = |x| / sqrt(ms + eps): at eps 0 the root count (no zero), with eps ~ |x| / sqrt(eps) near 0, so an eps-free
    norm after it reads the input's order (8: a Gaussian map of 16 dense entries into 8), not infinity."""
    g = Graph()
    x = g.linear(g.input("x", g.dim("in"), encoding="dense"), (g.dim("heads", width=1), g.dim("dv")), "xn")
    inner = g.norm(x, "inner", gain=False, over=(x.dims[-1],), eps=eps)
    o = g.norm(inner, "on", gain=False, over=(x.dims[-1],), eps=0.0)
    g.loss(g.linear(g.reshape(o, (g.dim("hv_out", width=1),), "merge"), g.dim("out"), "W_out"))
    assert Orders(limit_of(g).ctx).of(inner, 8) == expected


def test_a_layer_norm_reads_no_input_as_radial():
    """Centring can cancel the O(|o|) bound of a radial change (a value column along the centred-out direction): behind
    an eps-free LayerNorm the delta rule's v is refused too, which an RMS norm admits."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    o = g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o")
    o = g.norm(o, "on", gain=False, over=(dv,), kind="layer", eps=0.0)
    g.loss(g.linear(g.reshape(o, (g.dim("hv_out", width=1),), "merge"), g.dim("out"), "W_out"))
    limit = limit_of(g)
    refused = [why for node in limit.values.values() for why in node.grad_refused if why.startswith("on@0: ")]
    assert refused and not any("(via " in why for why in refused), refused     # refused through the norm, v included


def test_a_fixed_fan_in_map_vanishes_with_its_inputs_order_over_the_fan_in():
    """A Gaussian matrix over a fixed fan-in of 4 Gaussian entries into 8 outputs: P(|Wx| <= rho) ~ rho^4 (|x| over 4
    entries, not the 8 outputs'), measured on the executed model; derived 4, so the gradient through the norm is
    refused. Over a growing fan-in the same map is stated (the control above)."""
    g = Graph()
    heads, four, dv = g.dim("heads", width=1), g.dim("four"), g.dim("dv")
    x = g.linear(g.input("x", g.dim("in"), encoding="dense"), (heads, four), "W_x")
    y = g.linear(x, dv, "xn", over=(four,))
    o = g.norm(y, "on", gain=False, over=(dv,), eps=0.0)
    g.loss(g.linear(g.reshape(o, (g.dim("hv_out", width=1),), "merge"), g.dim("out"), "W_out"))
    base = {**BASE, "four": 4, "hv_out": 32}
    d = derive_for(g, ADAM)
    with torch.no_grad():
        inputs = torch.randn(ROWS // 4, 1, BASE["in"], dtype=torch.float64, generator=torch.Generator().manual_seed(2))
        _, recorded = _executed(g, base, d)(None, record=True, inputs={"x": inputs})
    k, se = order(recorded["xn"][0].norm(dim=-1).flatten(), 0.1, 2.0)
    assert k + 3 * se < 5, (k, se)     # not above 4 (the asymptotic rho^4 sets in below this quantile)
    limit = LimitModel(g, d, parameterize(d, ADAM), ADAM, base, virtual=8, sample=32, seed=0)
    assert Orders(limit.ctx).of(y, 8) == 4
    tokens, _, inputs = data(positions=4, dense=8)
    limit.forward(tokens, inputs=inputs)
    assert _refused_by_on(limit)


def _over_rows(attrs: dict) -> SimpleNamespace:
    """A stand-in norm op with ``attrs``, its statistic over the trailing dim."""
    return SimpleNamespace(attrs={**attrs, "over": Reduction((Dim("d", Mono.of()),))})



def test_sampled_rows_below_eps_are_draws_at_order_0_and_tail_draws_above_it():
    """Rows over 16 particles (axis 1) of an RMS statistic over 4 features, one slice with one particle below eps and
    one with two: at order 0 neither is marked (eps is in the limit, a sub-eps particle a draw of its law); at order
    r^1 the one is a tail draw and the two read a sub-population at eps (negative control, marked on those rows);
    without particles every row below eps is (negative control, on each of a row's 4 entries)."""
    op = _over_rows({"norm_kind": "rms"})
    a = torch.ones(2, 16, 4, dtype=torch.float64)
    a[0, 3] = 1e-5
    a[1, 5:7] = 1e-5
    assert _degenerate(op, Series.of(a), a.shape, 1.0, 0, 1e-6, None, (1,)) is None
    found = _degenerate(op, Series.of(a, Fraction(1, 2)), a.shape, 1.0, 0, 1e-6, None, (1,))
    assert found[1] and found[2][0].sum() == 0 and found[2][1].sum() == 2 * 4
    assert _degenerate(op, Series.of(a), a.shape, 1.0, 0, 1e-6, None)[2].sum() == 3 * 4



def test_a_zero_row_does_not_hide_an_eps_dominated_one():
    """RMS rows over 4 entries at eps 1e-2: one exactly zero (a cancellation), one of mean square 1e-8
    (eps-dominated), one O(1): both degenerate rows are marked, the O(1) one is not."""
    x = Series.of(torch.tensor([[0.0] * 4, [1e-4] * 4, [1.0, -1.0, 2.0, 0.5]], dtype=torch.float64))
    why, dominated, rows = _degenerate(_over_rows({"norm_kind": "rms"}), x, (3, 4), 1.0, 0, 1e-2, None)
    assert "a cancellation" in why and "eps-dominated" in why and dominated, why
    assert rows.tolist() == [[True] * 4, [True] * 4, [False] * 4]



@pytest.mark.parametrize("decay, beta, erase, threshold, radial", [
    ("head", True, True, 4, {"v", "decay", "beta"}),
    ("channel", True, True, 4, {"v", "beta"}),
    ("head", True, False, 4, {"v", "decay", "beta"}),
    ("head", True, True, 8, set()),
], ids=["head-decay", "channel-decay", "no-erase", "threshold-at-dv"])
def test_the_delta_rules_radial_inputs(decay, beta, erase, threshold, radial):
    """v, a per-head decay and beta (erasing or not) scale o_t's coefficients on the degenerate positions
    t < threshold; a per-channel decay does not; nothing once the threshold reaches min(dk, dv) = 8, where those
    positions' orders are not derived."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    h = g.linear(g.input("x", g.dim("in")), g.dim("d", width=1), "W_in")
    q, k, v = (g.linear(h, (heads, d), f"W_{n}") for n, d in (("q", dk), ("k", dk), ("v", dv)))
    rates = g.act(g.linear(h, (heads, dk) if decay == "channel" else (heads,), "W_a"), "sigmoid", name="a")
    b = g.act(g.linear(h, (heads,), "W_b"), "sigmoid", name="b") if beta else None
    o = g.delta_rule(q, k, v, rates, b, "o", erase=erase)
    op = o.producer
    orders = SimpleNamespace(numel=lambda dims: {"dk": 8, "dv": 8}[dims[0].name])
    slots = op.attrs["slots"]
    assert {slots[i] for i in of(op).radial_inputs(op, orders, threshold)} == radial


def test_the_reach_is_the_distance_ratio_to_the_nearest_singularity():
    """Rows x0 of norms 5 and 2, a change of norm 0.5 on each, eps 1, per row: a clamp's rho = |dx| / (|x0| - eps),
    0.5 / 4 and 0.5 / 1; an l2 norm's sqrt(s(dx) / (s(x0) + eps)), sqrt(0.25 / 26) and sqrt(0.25 / 5); no change
    reaches 0."""
    x0 = Series.of(torch.tensor([[3.0, 4.0], [0.0, 2.0]], dtype=torch.float64))
    x = Series.of(x0.coef(0) + torch.tensor([[0.3, 0.4], [0.0, 0.5]], dtype=torch.float64))
    clamp, l2 = (_over_rows({"norm_kind": "l2", "clamp": c}) for c in (True, False))
    assert torch.allclose(_reach(clamp, x, x0, (2, 2), 1.0, 0, 1.0),
                          torch.tensor([[0.125] * 2, [0.5] * 2], dtype=torch.float64))
    assert torch.allclose(_reach(l2, x, x0, (2, 2), 1.0, 0, 1.0),
                          torch.tensor([[0.25 / 26] * 2, [0.25 / 5] * 2], dtype=torch.float64).sqrt())
    assert not _reach(clamp, x0, x0, (2, 2), 1.0, 0, 1.0).any()


def test_a_uniform_shift_of_a_large_row_is_rounding_not_movement(monkeypatch):
    """A LayerNorm row of entries ~1e6 across binades, shifted equally by 0.3: the centred change is float64 rounding
    (~1e-11, within `MOVED_TOL` of the row's largest entry) and reaches 0; with no tolerance the rounding reads as
    movement; a non-uniform change of 1e-3 is movement."""
    x0 = Series.of(torch.tensor([[1e6 + 0.1, -1e6 + 0.7, 5e5 + 1.3, 2e6 - 0.37]], dtype=torch.float64))
    layer = _over_rows({"norm_kind": "layer"})
    shifted = Series.of(x0.coef(0) + 0.3)
    assert not _reach(layer, shifted, x0, (1, 4), 1.0, 0, 1e-12).any()
    moved = Series.of(x0.coef(0) + torch.tensor([[1e-3, 0.0, -1e-3, 0.0]], dtype=torch.float64))
    assert _reach(layer, moved, x0, (1, 4), 1.0, 0, 1e-12).gt(0).all()
    monkeypatch.setattr(norm_module, "MOVED_TOL", 0.0)
    assert _reach(layer, shifted, x0, (1, 4), 1.0, 0, 1e-12).gt(0).any()
