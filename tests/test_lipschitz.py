"""Lipschitz certificates (`tensor_engine.lipschitz`): the bound algebra, the norm conversions, every primitive's rule
checked numerically (random points and a gradient ascent on the ratio), composed certificates of whole models, and the
constants' derived growth along the scaling axes checked against the bounds evaluated at growing shapes."""
from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive, derive_for, lipschitz as L, lipschitz_growth as G, parameterize
from tensor_engine.dual import DUAL
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph, Reduction
from tensor_engine.activations import ACTIVATIONS, numpy_functions
from tensor_engine.assumptions import bounded_data, subgaussian_input
from tensor_engine.claims import lipschitz as lipschitz_claims
from tensor_engine.model_zoo import models
from tensor_engine.norm_ball import NormBall
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.param_geometry import is_lookup_input
from tensor_engine.parameterization import Status
from tensor_engine.primitives.act import range_claims
from tensor_engine.primitives.route import executed_k, moe_block
from tensor_engine.primitives.base import Primitive
from tensor_engine.primitives.norm import couples_slots
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import draw_inputs
from tests.cached import cache

from .lipschitz_harness import OpCheck
from .patching import patch_claim
from . import slope_null
from .slope_null import SETS, Mean

TOL = 1 + 1e-9
SEQ = 5


# ----- the bound algebra ------------------------------------------------------------------------------------------

def test_bounds_simplify_and_evaluate():
    a, b = L.symbol("a"), L.symbol("b")
    expr = L.least(a * 2 + b, 3.0) * a
    assert expr.evaluate({"a": 1.0, "b": 0.5}) == 2.5
    assert expr.evaluate({"a": 2.0, "b": 0.5}) == 6.0
    assert expr.symbols() == {"a", "b"}
    assert (L.const(2) + 3).kind == "const" and (L.const(2) * 3).value == 6
    infinite = L.unbounded("why")
    assert not (a + infinite).bounded and (a + infinite).reasons == {"why"}
    assert L.least(infinite, a) is a                          # a bound that holds makes the min finite
    assert (L.ZERO * infinite).value == 0                     # the output does not depend on that factor
    assert L.least(infinite, L.unbounded("other")).reasons == {"why", "other"}
    assert L.largest(a, 2.0).evaluate({"a": 1.0}) == 2.0 and not L.largest(a, infinite).bounded
    with pytest.raises(ValueError):
        L.const(-1.0)


def test_exp_bounds_fold_evaluate_and_overflow():
    """`Bound.exp`: a unit constant folds, any other bound is an "exp" node evaluated as e^(its argument), unbounded
    stays unbounded; past float range it is infinite and `Certificate.explain` says the exp overflowed."""
    a = L.symbol("a")
    assert L.const(1.0).exp().kind == "const" and L.const(1.0).exp().value == math.e
    assert a.exp().kind == "exp" and a.exp().evaluate({"a": 2.0}) == math.exp(2.0)
    assert L.const(2.0, Mono.of(width=1)).exp().kind == "exp" and not L.unbounded("why").exp().bounded
    assert L.const(708.0).exp().value == math.exp(708.0) and L.const(710.0).exp().kind == "unbounded"
    assert (a.exp() * 2).evaluate({"a": 800.0}) == math.inf
    (why,) = L.Certificate({}, {}, {}).explain(a.exp() * 2, {"a": 800.0})
    assert why.startswith("e^800 overflows float range")
    assert L.Certificate({}, {}, {}).explain(a.exp(), {"a": 1.0}) == []


def test_deep_bounds_evaluate_without_recursion():
    x = L.symbol("x")
    for _ in range(20000):
        x = x * 1.0001 + L.symbol("y")
    assert math.isfinite(x.evaluate({"x": 1.0, "y": 1e-6}))


def test_memoised_symbols_equal_a_walk_of_the_dag_at_every_node_in_any_query_order():
    x = L.symbol("x")
    nodes = [x]
    for i in range(300):                                      # a deep DAG sharing its nodes
        nodes.append(nodes[-1] * 1.5 + L.symbol(f"s{i % 7}") + nodes[i // 2])
    walked = {id(n): {m.name for m in L.postorder(n) if m.kind == "symbol"} for n in nodes}
    for n in nodes[::-1][::3] + nodes:
        assert n.symbols() == walked[id(n)]
    assert nodes[-1].symbols() == {"x", *(f"s{i}" for i in range(7))}


@pytest.mark.parametrize("source", L.NORMS)
@pytest.mark.parametrize("target", L.NORMS)
def test_conversions_hold_and_are_attained(source, target):
    """||x||_target <= c ||x||_source on random and extreme slots, with equality reached by one of them."""
    n, keys = 6, 4
    gen = torch.Generator().manual_seed(0)
    xs = [torch.randn(3, 2, keys, n, generator=gen, dtype=torch.float64) for _ in range(20)]
    spike = torch.zeros(1, 1, keys, n, dtype=torch.float64)
    spike[..., 0, 0] = 1.0
    xs += [torch.ones(1, 1, keys, n, dtype=torch.float64), spike]
    c = L.convert(source, target, L.const(n), L.const(keys)).value
    ratios = [L.measure(x, target, 1, 2) / L.measure(x, source, 1, 2) for x in xs]
    assert max(ratios) <= c * TOL
    if source != "keys_l1" and target != "keys_l1":
        assert max(ratios) == pytest.approx(c)


# ----- activations' constants ------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(ACTIVATIONS))
def test_activation_constants_hold_on_a_grid(name):
    """sup |phi'| (by divided differences on a fine grid) is at most the declared constant and within 1e-4 of it; the
    magnitude bound holds. An activation bounded only on a range: both on several ranges |x| <= m, within 1e-3."""
    act, phi = ACTIVATIONS[name], numpy_functions()[name]
    if act.floored:          # on x >= m: slope at most 1 / (2 sqrt m), attained at m; value at least sqrt m
        for m in (0.5, 1.0, 3.0):
            x = np.linspace(m, 40, 800001)
            slopes = np.abs(np.diff(phi(x)) / np.diff(x))
            assert 1 / (2 * math.sqrt(m)) * (1 - 1e-3) <= slopes.max() <= 1 / (2 * math.sqrt(m)) * TOL
            assert phi(x).min() >= math.sqrt(m)
        return
    x = np.linspace(-40, 40, 800001)
    y = phi(x)
    slopes = np.abs(np.diff(y) / np.diff(x))
    if act.on_range is not None:
        for m in (0.5, 1.0, 3.0):
            inside = np.abs(x) <= m
            c = act.on_range(L.const(m)).evaluate({})
            assert max(slopes[inside[1:] & inside[:-1]].max(), np.abs(y[inside]).max()) <= c * TOL
            assert max(slopes[inside[1:] & inside[:-1]].max(), np.abs(y[inside]).max()) >= c * (1 - 1e-3)
        return
    assert slopes.max() <= act.lipschitz * TOL
    assert slopes.max() >= act.lipschitz - 1e-4
    a, b, cap = act.magnitude
    assert np.all(np.abs(y) <= a + b * np.abs(x) + 1e-12)
    if cap is not None:
        assert np.abs(y).max() <= cap * TOL


# ----- every primitive has a rule, checked numerically --------------------------------------------------------------

def test_every_primitive_states_a_rule():
    missing = [kind for kind, p in PRIMITIVES.items() if type(p).lipschitz is Primitive.lipschitz]
    assert not missing, f"primitives without a Lipschitz rule: {missing}"


def build(graph, base=None, blocks: int = 1, seed: int = 0, derivation=None, ratios=None, rules=None):
    """A float64 `GraphModel` (every growing base dim 6 unless given, a fixed one its exact extent; ``blocks`` base
    blocks per stream) at the axes' ``ratios`` (default 1: the base shape), derived under Adam (or ``derivation``)."""
    d = derivation or derive(graph)
    streams = {op.output.name for op in graph.ops if of(op).stream_role == "start"}
    sizes = {name: 6 if dim.extent is None else dim.extent for name, dim in graph.dims.items()}
    shape = Shape(sizes | dict(base or {}),
                  {axis: 1.0 for axis in graph.scaling_axes} | dict(ratios or {}), dict.fromkeys(streams, blocks))
    torch.manual_seed(seed)
    return GraphModel(graph, d, parameterize(d, ADAM) if rules is None else rules, shape).double()


HEADS = {"heads": 3, "head_dim": 2}           # merged heads fill d_model (6); rope needs an even head_dim


def fixed_maps():
    """The fixed entrywise maps (a scale, scalar and table multipliers and offsets), a learned gain and a lerp."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    table = [[[0.5, -2.0, 1.0, 3.0, -0.25, 1.5]]]          # broadcast over (batch, positions, d = 6)
    y = g.scale(h, ONE, "scaled")
    y = g.scale(y, ONE, "times_table")
    y.producer.attrs["table_value"] = table
    y = g.scale(y, ONE, "over_table")
    y.producer.attrs.update(table_value=table, table_divide=True)
    y = g.offset(g.offset(y, "shift", value=0.5), "shift_table", table="table")
    y.producer.attrs["table_value"] = table
    y = g.lerp(h, g.gain(y, "gain", (d,)), "skip", "fac", (d,))
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    return g


def test_runtime_selected_table_bounds_read_the_whole_table():
    """A crop selects other entries at other extents: an offset's and a multiplier's bound read the whole source table
    (its largest entry, -5, is outside the traced crop table[:4]) and need no runtime extents."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    table = [[0.5], [-1.0], [0.25], [1.0], [0.0], [0.0], [0.0], [-5.0]]
    crop = (("getitem", (slice(None, ("input", "x", 1), None),)), ("unsqueeze", (0,)))
    shifted = g.offset(h, "shift_table", table="table")
    shifted.producer.attrs.update(table_value=table, table_selection=crop)
    scaled = g.scale(shifted, ONE, "times_table")
    scaled.producer.attrs.update(table_value=table, table_selection=crop)
    g.loss(g.linear(scaled, g.dim("out"), "W_out"))
    model = build(g)
    x = L.Measured("rms", L.const(0.0), L.const(6))
    assert of(shifted.producer).lipschitz(shifted.producer, [x], None, model.ctx).size.evaluate({}) == 5.0
    assert of(scaled.producer).lipschitz(scaled.producer, [x], None, model.ctx).inputs[0].evaluate({}) == 5.0


def test_a_feature_softmax_bound_shrinks_with_its_entries():
    """Over N entries a row's weights change by at most max |ds| in l1, a slot's RMS by max |ds| / sqrt(N): the constant
    and the weights' RMS bound carry N^-1/2 (experts), which `lipschitz_growth` reads."""
    g = moe_block("softmax", normalize=False)
    op = next(op for op in g.ops if op.kind == "feature_softmax")
    model = build(g, {"experts": 4})
    bound = of(op).lipschitz(op, [L.Measured("max", L.const(1.0), L.extent(model.ctx, op.inputs[0].dims))], None,
                             model.ctx)
    shrinks = g.dims["experts"].size * Fraction(-1, 2)
    for constant in (*bound.inputs, bound.size):
        assert constant.kind == "const" and constant.scale == shrinks and constant.value == 0.5


def conv_net():
    """A 3x3 convolution over a recorded (batch, channel, height, width) layout, a channel-axis bias, max pooling."""
    g = Graph()
    c, out = g.dim("c", width=1), g.dim("out_c", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), c, "W_in")
    spatial = g.reshape(h, h.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", c, 2, 2), source_batch_axis=0)
    y = g.conv(spatial, out, g.dim("kernel"), "conv")
    y.producer.attrs["spatial"] = {"kernel_size": (3, 3), "padding": (1, 1)}
    y = g.bias(y, "conv_b", zero_init=False)
    y.producer.attrs["channel_axis"] = 1
    pooled = g.spatial_pool(g.act(y, "relu", "relu"), "pool", {"kind": "max", "kernel_size": 2},
                            input_shape=("batch", out, 2, 2))
    tokens = g.reshape(pooled, pooled.dims, "tokens")
    tokens.producer.attrs.update(physical_shape=("batch", 1, out), source_batch_axis=0)
    g.loss(g.linear(tokens, g.dim("out"), "W_out"))
    return g


def acts_graph():
    """Every activation with a Lipschitz rule (not a floored one: `test_floored_sqrt_has_no_certificate`) through one
    act op, summed."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    y = h
    for fn in (fn for fn, a in ACTIVATIONS.items() if not a.floored):
        y = g.add(y, g.act(h, fn, f"act_{fn}"), f"sum_{fn}")
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    return g


def test_acts_graph_exp_rests_on_bounded_data():
    """exp reads a fixed fan-in map of the dense input: sub-Gaussian at init under its bounded data premise."""
    premises = {s for s in derive(acts_graph()).stated
                if s.name.startswith(("bounded input range", "sub-Gaussian input", "bounded data"))}
    assert premises == {subgaussian_input("act_exp", "exp", range_claims("exp")), bounded_data("x")}


def test_floored_sqrt_has_no_certificate():
    """sqrt's Lipschitz constant 1 / (2 sqrt m) needs its input's floor m, which the certificate does not track: its
    certificate is unbounded, with that reason."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    s = g.act(g.offset(g.mul(h, h, "sq"), "one", value=1.0), "sqrt", "s")
    g.loss(g.linear(s, g.dim("out"), "W_out"))
    ((_, out),) = L.certify(build(g), SEQ).outputs.items()
    assert not out.size.bounded and any("sqrt's constant 1 / (2 sqrt m)" in r for r in out.size.reasons)


def test_exp_input_range_is_derived_from_the_certificate():
    """exp's range M (`Certificate.ranges`) is its input's max-norm bound: exactly tanh's cap 1 behind a tanh, whatever
    the weights (every symbol infinite), and in the weight and data symbols behind a linear map of dense data."""
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in"), "tanh", "t")
    g.loss(g.linear(g.act(h, "exp", "e"), g.dim("out"), "W_out"))
    capped = L.certify(build(g), SEQ)
    behind_data = L.certify(build(acts_graph()), SEQ)
    assert set(capped.ranges) == {"e"} and set(behind_data.ranges) == {"act_exp"}
    every_symbol = dict.fromkeys(capped.ranges["e"].symbols() | behind_data.ranges["act_exp"].symbols(), math.inf)
    assert capped.ranges["e"].evaluate(every_symbol) == 1.0
    assert behind_data.ranges["act_exp"].evaluate(every_symbol) == math.inf


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("fn", [fn for fn, a in ACTIVATIONS.items() if a.on_range is not None])
def test_on_range_overflow_is_the_executed_one(fn, dtype):
    """An on-range activation's `Activation.overflow` at a dtype is where its output there turns inf: finite at the
    dtype's largest input at most it, inf at the next one."""
    from tensor_engine import torch_ops
    at = ACTIVATIONS[fn].overflow(dtype)
    near = torch.tensor(at, dtype=dtype)
    step = torch.tensor(-math.inf if near.item() > at else math.inf, dtype=dtype)
    out = torch_ops.act(torch.stack(sorted((near, torch.nextafter(near, step)))), fn)
    assert torch.isfinite(out[0]) and torch.isinf(out[1])


def test_exp_overflow_follows_the_dtype():
    assert [round(ACTIVATIONS["exp"].overflow(d), 2) for d in (torch.float16, torch.float32, torch.float64)] == [
        11.09, 88.72, 709.78]


def _capped_exp(cap: float) -> Graph:
    """exp of a tanh's output times a fixed ``cap``: its range M = cap whatever the weights."""
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in"), "tanh", "t")
    s = g.scale(h, Mono(), "s", base_factor=cap)
    g.loss(g.linear(g.act(s, "exp", "e"), g.dim("out"), "W_out"))
    return g


F16, F32, F64 = torch.float16, torch.float32, torch.float64


@pytest.mark.parametrize("dtype,cap,caught", [(F32, 2.0, False), (F32, 88.0, False), (F32, 89.0, True),
                                              (F32, 1e3, True), (F16, 11.0, False), (F16, 12.0, True),
                                              (None, 89.0, False), (None, 710.0, True)])
def test_exp_known_range_at_its_dtype_overflow_is_refused(dtype, cap, caught):
    """The certificate refuses exp's range M once it reaches the execution dtype's overflow (float32: 88.72, float16:
    11.09; default the model's, here float64: 709.78), where the executed output is inf, and bounds it below."""
    certificate = L.certify(build(_capped_exp(cap)), SEQ, dtype=dtype)
    ((_, out),) = certificate.outputs.items()
    every_symbol = dict.fromkeys(certificate.ranges["e"].symbols(), math.inf)
    assert certificate.ranges["e"].evaluate(every_symbol) == cap
    assert out.size.bounded is not caught
    shown = f"{dtype or F64} overflow {ACTIVATIONS['exp'].overflow(dtype or F64):.4g}"
    assert caught == any(f"reaches its {shown}" in r for r in out.size.reasons)


class CappedExp(torch.nn.Module):
    """exp of a tanh's output times a fixed 12 (past float16's exp overflow 11.09, within float32's)."""
    def __init__(self, width: int):
        super().__init__()
        self.fc, self.head = torch.nn.Linear(8, width, bias=False), torch.nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.exp(12.0 * torch.tanh(self.fc(x))))


@pytest.mark.parametrize("dtype,caught", [(None, False), (F16, True)])
def test_certify_module_reads_overflow_at_the_execution_dtype(dtype, caught):
    """A float32 module executed in float16 (autocast, half) is certified at float16's overflow when given that
    dtype, and at its parameters' float32 by default."""
    from tensor_engine import trace

    traced = trace(CappedExp, lambda m: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    certificate, _ = L.certify_module(traced, CappedExp(16), {"width": 16}, 1, dtype=dtype)
    ((_, out),) = certificate.outputs.items()
    assert out.size.bounded is not caught
    shown = f"{dtype or F32} overflow {ACTIVATIONS['exp'].overflow(dtype or F32):.4g}"
    assert caught == any(f"reaches its {shown}" in r for r in out.size.reasons)


def position_reductions():
    """A mean and a sum over every position (a count that does not grow: `SEQ` executed), after a learned map and before
    another."""
    g = Graph(seq=ONE, positions=ONE)
    x = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    y = g.add(g.position_reduce(x, "average", keepdim=True), g.position_reduce(x, "total", keepdim=True,
                                                                              operation="sum"), "both")
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    return g


def norms_graph():
    """Every normalisation kind, with and without a learned gain, and over 2 feature groups, summed."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    y = h
    for kind in ("rms", "l2", "layer"):
        for gain in (True, False):
            y = g.add(y, g.norm(h, f"{kind}_{gain}", gain=gain, kind=kind), f"sum_{kind}_{gain}")
    for kind, gain in (("l2", False), ("layer", True)):
        groups = Reduction.of(g, (d,), f"groups_{kind}", groups=2)
        y = g.add(y, g.norm(h, f"groups_{kind}", gain=gain, kind=kind, over=groups), f"sum_groups_{kind}")
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    return g


def norm_without_eps():
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    g.loss(g.linear(g.norm(h, "bare", eps=0.0), g.dim("out"), "W_out"))
    return g


def delta_rules_graph():
    """The delta rule without beta and decay, and with the erasure off, with either or both."""
    g = Graph()
    d_in, d, heads = g.dim("in"), g.dim("d", width=1), g.dim("heads")
    dk, dv, hv = g.dim("dk", width=1), g.dim("dv", width=1), g.dim("hv", width=1)
    h = g.norm(g.linear(g.input("x", d_in, encoding="dense"), d, "W_in"), "h")
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    v = g.linear(h, (heads, dv), "W_v")
    beta = g.act(g.linear(h, (heads,), "W_beta"), "sigmoid", "beta")
    decay = g.act(g.linear(h, (heads, dk), "W_decay"), "bounded_decay", "decay")
    reads = [g.delta_rule(q, k, v, None, None, "o_bare"), g.delta_rule(q, k, v, None, beta, "o_beta", erase=False),
             g.delta_rule(q, k, v, decay, None, "o_decay", erase=False),
             g.delta_rule(q, k, v, decay, beta, "o_both", erase=False)]
    y = reads[0]
    for i, read in enumerate(reads[1:]):
        y = g.add(y, read, f"sum_{i}")
    g.loss(g.linear(g.reshape(y, (hv,), "merge"), g.dim("out"), "W_out"))
    return g


# ----- traced modules: the variants only the frontend builds ------------------------------------------------------------

class SmallCNN(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, width, 3, padding=1)
        self.bn = torch.nn.BatchNorm2d(width)
        self.conv2 = torch.nn.Conv2d(width, width, 3, padding=1, padding_mode="reflect")
        self.pool = torch.nn.MaxPool2d(2)
        self.fc = torch.nn.Linear(width, 4)

    def forward(self, x):
        x = torch.relu(self.bn(self.conv1(x)))
        return self.fc(self.pool(torch.relu(self.conv2(x))).mean((2, 3)))


def _random_batch_norm(module):
    with torch.no_grad():
        module.bn.running_mean.uniform_(-1, 1)
        module.bn.running_var.uniform_(0.5, 2)


class Lookups(torch.nn.Module):
    """An embedding with a padding index (the lookup's ``embedding`` attribute) read by a linear layer."""

    def __init__(self, width):
        super().__init__()
        self.emb = torch.nn.Embedding(11, width, padding_idx=0)
        self.fc = torch.nn.Linear(width, 4)

    def forward(self, idx):
        return self.fc(self.emb(idx))


class Selections(torch.nn.Module):
    """A feature slice (``select``), a position index, and one member of an unbound axis (``physical_index``)."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.fc, self.lower, self.first = (torch.nn.Linear(width, width), torch.nn.Linear(width // 2, 3),
                                           torch.nn.Linear(width, 3))
        self.members = torch.nn.Linear(width, 2 * width)
        self.out = torch.nn.Linear(width, 3)

    def forward(self, x):
        h = self.fc(x)
        a = self.lower(h[..., : h.shape[-1] // 2])
        b = self.first(h[:, 0])
        member = self.members(x).view(x.shape[0], x.shape[1], 2, -1).unbind(2)[1]
        return a.mean(1) + b + self.out(member).mean(1)


class Windows(torch.nn.Module):
    """A tensor unfold along the positions."""

    def __init__(self, width, length):
        super().__init__()
        self.length = length
        self.projection = torch.nn.Linear(3, width)

    def forward(self, x):
        return self.projection(x).unfold(1, 3, 2)


class Pools(torch.nn.Module):
    """Adaptive average and max pools and an average pool with a divisor override."""

    def __init__(self, width):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, width, 3, padding=1)
        self.avg = torch.nn.AdaptiveAvgPool2d(1)
        self.max = torch.nn.AdaptiveMaxPool2d(2)
        self.divided = torch.nn.AvgPool2d(2, divisor_override=3)
        self.fc = torch.nn.Linear(width, 3)

    def forward(self, x):
        h = self.conv(x)
        return self.fc(self.avg(h).flatten(1) + self.max(h).mean((2, 3)) + self.divided(h).mean((2, 3)))


class GroupedConvolution(torch.nn.Module):
    """A grouped convolution (its merged output is a regroup that keeps the executed tensor: ``physical_identity``)."""

    def __init__(self, width):
        super().__init__()
        self.conv = torch.nn.Conv2d(width, width, 3, padding=1, groups=2)
        self.fc = torch.nn.Linear(width, 3)

    def forward(self, x):
        return self.fc(self.conv(x).mean((2, 3)))


class Convolution1d(torch.nn.Module):
    """A strided, zero-padded Conv1d over (batch, channel, time)."""

    def __init__(self, width):
        super().__init__()
        self.conv = torch.nn.Conv1d(3, width, 3, stride=2, padding=1)
        self.fc = torch.nn.Linear(width, 3)

    def forward(self, x):
        return self.fc(torch.relu(self.conv(x)).mean(2))


class Convolution3d(torch.nn.Module):
    """A strided, padded Conv3d over (batch, channel, depth, height, width)."""

    def __init__(self, width):
        super().__init__()
        self.conv = torch.nn.Conv3d(2, width, (2, 3, 1), stride=(1, 2, 1), padding=(1, 0, 0))
        self.fc = torch.nn.Linear(width, 3)

    def forward(self, x):
        return self.fc(torch.relu(self.conv(x)).mean((2, 3, 4)))


class Heads(torch.nn.Module):
    """Attention with separate key and value widths: its in-projection biases are slices of one stored vector."""

    def __init__(self, width):
        super().__init__()
        self.width = width
        self.attention = torch.nn.MultiheadAttention(width, 2, batch_first=True, kdim=2 * width, vdim=2 * width)
        self.fc = torch.nn.Linear(width, 3)

    def forward(self, x, y):
        return self.fc(self.attention(x, y, y, need_weights=False)[0])


@dataclass(frozen=True)
class Made:
    """A corpus model, ready to check: its engine, certificate and every tensor's executed value at layer 0 (inputs
    included), the number of positions, and for a traced case the trace, torch module and graph inputs."""
    model: GraphModel
    certificate: L.Certificate
    values: dict
    seq: int
    traced: object = None
    module: torch.nn.Module = None
    inputs: dict = None


def graph_case(graph, base=None, seq: int = SEQ, evaluating: bool = False):
    def make():
        model = build(graph(), base).train(not evaluating)
        torch.manual_seed(0)
        inputs = draw_inputs(model, 2, seq)
        _, recorded = model(None, record=True, inputs=inputs)
        values = {**inputs, **{name: per_layer[0] for name, per_layer in recorded.items()}}
        return Made(model, L.certify(model, seq), values, seq)
    return make


def traced_case(module, example, layouts, axes, seq: int, prepare=None, evaluating: bool = True):
    """A traced torch module (``axes``: its build arguments' two values), certified at the larger ones with its own
    parameters, and run on one example."""
    def make():
        from tensor_engine import trace

        traced = trace(lambda **sizes: module(**sizes).train(not evaluating), example, None, layouts, axes=axes)
        scale = {name: high for name, (_, high) in axes.items()}
        torch.manual_seed(0)
        built = module(**scale).double().train(not evaluating)
        if prepare is not None:
            prepare(built)
        certificate, engine = L.certify_module(traced, built, scale, seq)
        given = {name: x.double() if x.is_floating_point() else x for name, x in zip(layouts, example(built))}
        inputs = {t.name: (torch.nn.functional.one_hot(given[traced.integer_inputs[t.name]],
                                                       engine.shape.size(traced.graph, t.dims[0].name)).double()
                           if t.name in traced.integer_inputs else given[t.name])
                  for t in traced.graph.tensors.values() if t.producer is None}
        _, recorded = engine(None, record=True, inputs=inputs)
        values = {**inputs, **{name: per_layer[0] for name, per_layer in recorded.items()}}
        return Made(engine, certificate, values, seq, traced, built, inputs)
    return make


def corpus():
    """name -> `Made` builder of the models every primitive's rule is checked on: each primitive's conformance graph
    (at its own positions where fewer: physical shapes fix them), the model zoo, and the variants only an extra graph or
    a traced module builds."""
    cases = {f"conformance:{kind}": graph_case(case.graph, (kwargs := dict(case.kwargs)).get("base"),
                                               min(kwargs.get("seq", SEQ), SEQ))
             for kind, p in PRIMITIVES.items() if (case := p.conformance_case())}
    zoo = [("mlp", models.mlp, None), ("transformer", models.transformer, HEADS),
           ("deep_transformer", models.deep_transformer, HEADS),
           ("modern_transformer", lambda: models.deep_transformer(modern=True), HEADS), ("gpt", models.gpt, HEADS),
           ("lookup_mlp", lambda: models.lookup_mlp(tied=True), None), ("multi_stream", models.multi_stream, None),
           ("gated_residual", models.gated_residual, None), ("dropout_attention", models.dropout_attention, HEADS),
           ("cat_norm", models.cat_norm, {"cat": 12}), ("fixed_maps", fixed_maps, None),
           ("acts", acts_graph, None), ("norms", norms_graph, None), ("position_reductions", position_reductions, None),
           ("delta_rules", delta_rules_graph, {"heads": 2, "hv": 12}),
           ("moe_every_member", lambda: moe_block(normalize=False), None),
           ("moe_normalized_every_member", moe_block, None), ("norm_without_eps", norm_without_eps, None),
           ("ngpt_stack", lambda: models.prenorm_mlp_stack(stream="normalized"), None),
           ("conv_net", conv_net, {"kernel": 9})]
    cases |= {name: graph_case(graph, base, 4 if name == "conv_net" else SEQ) for name, graph, base in zoo}
    cases["dropout_attention:eval"] = graph_case(models.dropout_attention, HEADS, evaluating=True)

    def images(m):
        return (torch.randn(2, 3, 4, 4),)

    cases |= {
        "traced_cnn": traced_case(SmallCNN, images, {"x": "BCHW"}, {"width": (8, 16)}, 16, _random_batch_norm),
        "traced_lookups": traced_case(Lookups, lambda m: (torch.randint(1, 11, (2, 5)),), {"idx": "BT"},
                                      {"width": (8, 16)}, 5),
        "traced_selections": traced_case(Selections, lambda m: (torch.randn(2, 5, m.width),), {"x": "BTF"},
                                         {"width": (8, 16)}, 5),
        "traced_windows": traced_case(Windows, lambda m: (torch.randn(2, m.length, 3),), {"x": "BTF"},
                                      {"width": (4, 8), "length": (7, 9)}, 9),
        "traced_batch_norm": traced_case(SmallCNN, images, {"x": "BCHW"}, {"width": (8, 16)}, 16, _random_batch_norm,
                                         evaluating=False),
        "traced_pools": traced_case(Pools, images, {"x": "BCHW"}, {"width": (8, 16)}, 16),
        "traced_grouped_convolution": traced_case(GroupedConvolution, lambda m: (torch.randn(2, m.conv.in_channels, 4, 4),),
                                                  {"x": "BCHW"}, {"width": (8, 16)}, 16),
        "traced_conv1d": traced_case(Convolution1d, lambda m: (torch.randn(2, 3, 9),), {"x": "BCT"},
                                     {"width": (8, 16)}, 9),
        "traced_conv3d": traced_case(Convolution3d, lambda m: (torch.randn(2, 2, 3, 5, 2),), {"x": "BCDHW"},
                                     {"width": (8, 16)}, 30),
        "traced_heads": traced_case(Heads, lambda m: (torch.randn(2, 5, m.width), torch.randn(2, 5, 2 * m.width)),
                                    {"x": "BTF", "y": "BTF"}, {"width": (8, 16)}, 5),
    }
    return cases


CASES = corpus()


@functools.cache
def made(name: str) -> Made:
    return CASES[name]()


@functools.cache
def survey(name: str) -> list:
    """(op, variant label, the reasons its own rule is unbounded) of every op of a corpus model, the rule at its
    executed operands."""
    m = made(name)
    checks = [OpCheck(m.model, op, m.values, m.certificate, m.seq) for op in m.model.graph.ops]
    return [(c.op, variant(c.op, c.ctx), c.unbounded()) for c in checks]


def _broken(m: Made, name: str) -> list[str]:
    """The ops whose bound fails between their executed inputs and perturbed ones (inputs and weight), at random points
    or at the worst points a gradient ascent on the ratio finds, or whose magnitude bounds fail at either; an op is
    skipped only where its own rule is unbounded."""
    failures = []
    for op, _, reasons in survey(name):
        if reasons:
            continue
        change, magnitude = OpCheck(m.model, op, m.values, m.certificate, m.seq).worst(trials=6, steps=25)
        if change > TOL or magnitude > TOL:
            failures.append(f"{op.kind} {op.output.name}: change ratio {change:.6g}, magnitude ratio {magnitude:.6g}")
    return failures


@pytest.mark.slow
@pytest.mark.parametrize("name", list(CASES))
def test_primitive_bounds_hold(name):
    failures = _broken(made(name), name)
    assert not failures, "\n".join(failures)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["traced_cnn", "traced_conv1d", "traced_conv3d"])
def test_traced_convolution_bounds_hold(name):
    """A traced convolutional net of any spatial rank (its input's layout recorded; eval-mode batch norm: fixed
    per-channel tables) has a finite certificate, and its output's magnitude bound holds on the torch module."""
    m = made(name)
    assert any(op.attrs.get("kernel") is not None for op in m.model.graph.ops)
    ((_, out),) = m.certificate.outputs.items()
    assert all(b.bounded for b in (out.size, *out.sources.values()))
    x = m.inputs["x"]
    norms = L.weight_norms(m.certificate, m.model) | {"|x|": L.measure(L.features_last(x, m.traced.graph.tensors["x"]),
                                                                         "rms", 1)}
    assert L.measure(m.module(x), "rms", 1) <= out.size.evaluate(norms) * TOL


# ----- which ops have no finite rule, and which variants of each rule are checked ----------------------------------------

# the ops whose own rule is unbounded at their executed operands, by corpus model: the reasons they give
SCAN_UNBOUNDED = ("no bound derived: its constant is a power of its axis's fixed extent (K for a sum, a power of the "
                  "factors' bound for a product), which the certificate's context does not carry")
UNBOUNDED = {
    "conformance:route": {"route routed: no finite bound: the top-k selection jumps where the biased scores tie"},
    "conformance:feature_softmax": {"route routed: no finite bound: the top-k selection jumps where the biased scores "
                                    "tie"},
    "conformance:keymask": {"keymask far: no finite bound: the top-k selection jumps where the selector's scores tie"},
    "position_reductions": {"position_reduce total: no bound derived: a sum's constant is its reduced position count, "
                            "which the certificate's context does not carry"},
    "conformance:scan": {f"scan {name}: {SCAN_UNBOUNDED}"
                         for name in ("cumsum_positions", "cumprod_positions", "cumsum_state")},
    "moe_normalized_every_member": {"route routed: no finite bound: s / sum(s) is unbounded where the scores sum to 0"},
    "traced_batch_norm": {"norm bn.weight: no bound derived: its statistic sums over batch or position entries, coupling "
                          "the slots, whose count is not in the shape"},
    "traced_grouped_convolution": {
        "bias conv.bias: no bound derived: no layout shows the axes it adds along are the feature axes",
        "grouped conv.weight: no bound derived: a grouped convolution's output holds its (group, out) dims in one "
        "channel axis, which no layout places"},
}


def test_exactly_these_rules_are_unbounded():
    found = {name: {reason for _, _, reasons in survey(name) for reason in reasons} for name in CASES}
    assert {name: reasons for name, reasons in found.items() if reasons} == UNBOUNDED


def _flags(*names):
    """The label of a rule branch chosen by which of the attributes ``names`` an op records."""
    return lambda op, ctx: "+".join(n for n in names if op.attrs.get(n) is not None) or "plain"


def _route(op, ctx):
    every = executed_k(op, ctx) == ctx.size(op.inputs[1].dims[0])
    return f"k{'=' if every else '<'}N normalize={op.attrs['normalize']}"


def _linear(op, ctx):
    parts = [name for name, on in (("conv", op.attrs.get("kernel") is not None),
                                   ("lookup", is_lookup_input(op.inputs[0])),
                                   ("embedding", "embedding" in op.attrs)) if on]
    return "+".join(parts) or "dense"


def _norm(op, ctx):
    return (f"{op.attrs['norm_kind']}{'+gain' if op.param else ''}{'+batch' if couples_slots(op) else ''}"
            f"{'+groups' if op.attrs['over'].groups != 1 else ''}")


def _scale(op, ctx):
    table = "buffer" if "buffer" in op.attrs else "table_value" if "table_value" in op.attrs else "plain"
    return table + ("+divide" if op.attrs.get("table_divide") else "")


def _delta(op, ctx):
    slots = op.attrs["slots"]
    return f"{'beta' if 'beta' in slots else ''}{'+decay' if 'decay' in slots else ''} erase={op.attrs['erase']}"


# kind -> (the label of the branch of its rule an op takes, the labels whose rules are finite). A kind absent here has one
# branch. The branches with an unbounded rule (route k < N or normalised weights, top-k key masks, batch statistics, a
# grouped convolution, ...) are in UNBOUNDED.
VARIANTS = {
    # a floored activation (sqrt) has no finite rule: `test_floored_sqrt_has_no_certificate`
    "act": (lambda op, ctx: op.attrs["fn"], {fn for fn, a in ACTIVATIONS.items() if not a.floored}),
    "bias": (_flags("channel_axis", "param_slice"), {"plain", "channel_axis", "param_slice"}),
    "concat": (lambda op, ctx: op.attrs["along"], {"features", "positions"}),
    "delta_rule": (_delta, {"beta+decay erase=True", " erase=True", "beta erase=False", "+decay erase=False",
                            "beta+decay erase=False"}),
    "dropout": (lambda op, ctx: "train" if ctx.training else "eval", {"train", "eval"}),
    "feature_reduce": (lambda op, ctx: op.attrs["operation"], {"mean", "sum"}),
    "grouped": (_flags("kernel"), {"plain"}),
    "keymask": (lambda op, ctx: op.attrs["mode"], {"window", "blocks"}),
    "linear": (_linear, {"dense", "lookup", "conv", "lookup+embedding"}),
    "norm": (_norm, {f"{kind}{gain}" for kind in ("rms", "l2", "layer") for gain in ("", "+gain")}
             | {"l2+groups", "layer+gain+groups"}),
    "offset": (lambda op, ctx: next(n for n in ("buffer", "table_value", "value") if n in op.attrs),
               {"buffer", "table_value", "value"}),
    "pool": (lambda op, ctx: "overlap" if op.attrs["overlap"] else "block", {"overlap", "block"}),
    "position_reduce": (lambda op, ctx: op.attrs["operation"], {"mean"}),
    "reshape": (_flags("physical_identity", "order", "physical_index", "position_index", "physical_shape", "select"),
                {"plain", "physical_identity", "order", "physical_index", "position_index", "physical_shape",
                 "select"}),
    "residual": (lambda op, ctx: "normalized" if op.attrs.get("normalized") else "plain", {"normalized", "plain"}),
    "route": (_route, {"k=N normalize=False"}),
    "scale": (_scale, {"plain", "table_value", "table_value+divide", "buffer"}),
    "spatial_pool": (lambda op, ctx: op.attrs["spatial_pool"]["kind"]
                     + ("+divisor_override" if op.attrs["spatial_pool"].get("divisor_override") else ""),
                     {"max", "avg", "adaptive_max", "adaptive_avg", "avg+divisor_override"}),
    "scan": (lambda op, ctx: op.attrs["fn"], set()),
    "spatial_transform": (lambda op, ctx: op.attrs["transform"][0], {"pad", "interpolate", "roll"}),
    "unfold": (lambda op, ctx: op.attrs["unfold"]["kind"], {"spatial", "tensor"}),
}


def variant(op, ctx) -> str:
    return VARIANTS[op.kind][0](op, ctx) if op.kind in VARIANTS else "plain"


def test_every_variant_with_a_finite_rule_is_checked():
    """Every (primitive, branch of its rule) with a finite rule is the rule of some op of the corpus that
    `test_primitive_bounds_hold` checks (its own rule is bounded): the labels in `VARIANTS` are exactly those."""
    checked = {(op.kind, label) for name in CASES for op, label, reasons in survey(name) if not reasons}
    expected = {(kind, label) for kind in PRIMITIVES for label in VARIANTS.get(kind, (None, {"plain"}))[1]}
    assert checked == expected, f"unchecked: {sorted(expected - checked)}; unlisted: {sorted(checked - expected)}"


# ----- composed certificates ----------------------------------------------------------------------------------------

def _logits(model, inputs):
    torch.manual_seed(0)
    (y,), _ = model(None, inputs=inputs)
    return y


COMPOSED = [("mlp", lambda: models.mlp(depth=3, act="tanh"), None),
            ("prenorm_stack", models.prenorm_mlp_stack, None), ("gpt", models.gpt, HEADS)]


def _larger(a: dict, b: dict) -> dict:
    return a | {k: max(v, a.get(k, v)) for k, v in b.items()}


@pytest.mark.slow
@pytest.mark.parametrize("name, graph, base", COMPOSED, ids=[c[0] for c in COMPOSED])
def test_composed_certificate_holds(name, graph, base):
    """The certified input- and weight-Lipschitz constants and output magnitude of a whole model hold between random
    points (inputs perturbed; weights perturbed, the bound read at the larger norms), under the normalisers' and the
    heads' premises measured at both points (`lipschitz.measured_floors`, `lipschitz.measured_spreads`)."""
    model = build(graph(), base, blocks=3)
    certificate = L.certify(model, SEQ)
    ((name_out, out),) = certificate.outputs.items()
    torch.manual_seed(1)
    inputs = draw_inputs(model, 2, SEQ)
    dense = [k for k, t in model.graph.tensors.items() if t.producer is None and t.encoding == "dense"]
    norms = L.weight_norms(certificate, model)
    heads = L.spread_operands(certificate, model, inputs)
    assert bool(heads) == (name == "gpt")
    worst = 0.0
    for trial in range(8):
        scale = 10.0 ** (-3 + trial / 2)
        moved = {k: v + scale * torch.randn_like(v) if k in dense else v for k, v in inputs.items()}
        radii = {f"|{k}|": max(L.measure(inputs[k], "rms", 1), L.measure(moved[k], "rms", 1)) for k in dense}
        floors = _larger(L.measured_floors(certificate, model, inputs), L.measured_floors(certificate, model, moved))
        radii |= floors | L.measured_spreads(certificate, model, heads, L.spread_operands(certificate, model, moved))
        y, y2 = _logits(model, inputs), _logits(model, moved)
        allowed = sum(certificate.input_lipschitz(name_out)[k].evaluate(norms | radii)
                      * L.measure(inputs[k] - moved[k], "rms", 1) for k in dense)
        if allowed:
            worst = max(worst, L.measure(y - y2, "rms", 1) / allowed)
        assert L.measure(y, "rms", 1) <= out.size.evaluate(norms | radii) * TOL
        # one weight at a time: the change is at most its certified constant times the weight's change
        for symbol, (key, _, _) in certificate.weights.items():
            if symbol not in norms:
                continue
            p = model.params[key]
            uses = {s: use for s, use in certificate.weights.items() if use[0] == key}
            before = {s: model.used_parameter(op, layer).detach().double() for s, (_, op, layer) in uses.items()}
            saved = p.detach().clone()
            with torch.no_grad():
                p.add_(scale * saved.abs().mean().clamp_min(1e-3) * torch.randn_like(p))
            moved_norms = L.weight_norms(certificate, model) | _larger(
                floors, L.measured_floors(certificate, model, inputs)) | L.measured_spreads(
                certificate, model, heads, L.spread_operands(certificate, model, inputs))
            deltas = {s: model.used_parameter(op, layer).detach().double() - before[s] for s, (_, op, layer) in
                      uses.items()}
            change = L.measure(_logits(model, inputs) - y, "rms", 1)
            with torch.no_grad():
                p.copy_(saved)
            at = _larger(norms | radii, moved_norms)
            lipschitz = certificate.weight_lipschitz(name_out)
            lip = sum(lipschitz[s].evaluate(at) * of(op).weight_norm(op, deltas[s], model.ctx)
                      for s, (_, op, _) in uses.items() if s in lipschitz)
            assert change <= lip * TOL + 1e-12, (symbol, change, lip)
    assert worst <= TOL


@pytest.mark.slow
@pytest.mark.parametrize("name, graph, base", [("lookup_mlp", lambda: models.lookup_mlp(tied=True), None),
                                               ("gpt", models.gpt, HEADS)])
def test_composed_certificate_holds_on_the_l1_ball_of_a_one_hot_input(name, graph, base):
    """A one-hot input is moved by a real vector inside the l1 ball its bound is for (radius 1 per slot, not only the
    one-hot points): the output's change is at most the certified input-Lipschitz constant times the l1 change, and
    its magnitude bound holds at the moved point."""
    model = build(graph(), base)
    certificate = L.certify(model, SEQ)
    ((name_out, out),) = certificate.outputs.items()
    torch.manual_seed(1)
    inputs = draw_inputs(model, 2, SEQ)
    hot = [k for k, t in model.graph.tensors.items() if t.producer is None and t.encoding == "one_hot"]
    assert hot and not [k for k, t in model.graph.tensors.items() if t.producer is None and t.encoding == "dense"]
    norms = L.weight_norms(certificate, model)
    y, gen, worst = _logits(model, inputs), torch.Generator().manual_seed(0), 0.0
    for t in (1e-3, 1e-2, 0.1, 0.5, 1.0):
        moved = dict(inputs)
        for k in hot:
            other = torch.randn(inputs[k].shape, generator=gen, dtype=torch.float64)
            moved[k] = (1 - t) * inputs[k] + t * other / other.abs().sum(-1, keepdim=True)
            assert L.measure(moved[k], "l1", 1) <= 1 + 1e-12
        allowed = sum(certificate.input_lipschitz(name_out)[k].evaluate(norms) * L.measure(inputs[k] - moved[k], "l1", 1)
                      for k in hot)
        y2 = _logits(model, moved)
        assert allowed > 0
        worst = max(worst, L.measure(y - y2, "rms", 1) / allowed)
        assert L.measure(y2, "rms", 1) <= out.size.evaluate(norms) * TOL
    assert 0 < worst <= TOL


def test_certify_composes_by_the_claim(monkeypatch):
    """The composition reads `claims.LIPSCHITZ_COMPOSITION`: doubling its combination doubles every constant."""
    model = build(models.mlp(depth=2))
    before = L.certify(model, SEQ)
    claim = lipschitz_claims.LIPSCHITZ_COMPOSITION
    doubled = claim.__class__(**{**claim.__dict__, "formula": lambda terms: {k: v * 2 for k, v in
                                                                              claim.formula(terms).items()}})
    patch_claim(monkeypatch, lipschitz_claims, "LIPSCHITZ_COMPOSITION", doubled)
    after = L.certify(model, SEQ)
    (name,) = before.outputs
    norms = L.weight_norms(before, model)
    for source, bound in before.outputs[name].sources.items():
        assert after.outputs[name].sources[source].evaluate(norms) >= 2 * bound.evaluate(norms) * (1 - 1e-12)


def test_certify_module_bounds_the_torch_module():
    """A traced module's certificate (on its graph check) bounds the module's own outputs and input changes."""
    from torch import nn

    from tensor_engine import trace

    class MLP(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(8, width), nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            return self.head(torch.tanh(self.fc2(torch.relu(self.fc1(x)))))

    traced = trace(MLP, lambda m: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    torch.manual_seed(0)
    module = MLP(16).double()
    certificate, engine = L.certify_module(traced, module, {"width": 16}, 1)
    ((name, out),) = certificate.outputs.items()
    norms = L.weight_norms(certificate, engine)
    assert set(norms) == {f"{p}__0|{p}" for p, _ in module.named_parameters()}
    (lip,) = certificate.input_lipschitz(name).values()
    for trial in range(20):
        x = torch.randn(64, 8, dtype=torch.float64) * (trial + 1) / 10
        x2 = x + 1e-2 * torch.randn_like(x)
        radius = {"|x|": max(L.measure(x, "rms", 1), L.measure(x2, "rms", 1))}
        assert L.measure(module(x), "rms", 1) <= out.size.evaluate(norms | radius) * TOL
        change = (module(x) - module(x2)).pow(2).mean(-1).sqrt() / (x - x2).pow(2).mean(-1).sqrt()
        assert change.max().item() <= lip.evaluate(norms | radius) * TOL


def test_certify_module_bounds_a_norm_over_a_non_trailing_feature_axis():
    """F.normalize over the feature axis of a feature-first layout (a `Reduction` over an executed axis holding only
    feature dims): its groups are features of one slot, so the normaliser's bound holds under the measured floors."""
    from torch import nn
    import torch.nn.functional as F

    from tensor_engine import trace

    class Normalized(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.p, self.q = nn.Linear(6, width, bias=False), nn.Linear(width, 2, bias=False)

        def forward(self, x):
            return self.q(F.normalize(self.p(x).transpose(1, 2), dim=1).transpose(1, 2))

    traced = trace(Normalized, lambda m: (torch.randn(2, 5, 6),), widths=(4, 8), layouts={"x": "BTF"})
    (norm,) = [op for op in traced.graph.ops if op.kind == "norm"]
    assert norm.attrs["over"].axes is not None
    torch.manual_seed(0)
    module = Normalized(16).double()
    certificate, engine = L.certify_module(traced, module, {"width": 16}, 5)
    ((name, out),) = certificate.outputs.items()
    (lip,) = certificate.input_lipschitz(name).values()
    for trial in range(20):
        x = torch.randn(8, 5, 6, dtype=torch.float64) * (trial + 1) / 10
        x2 = x + 1e-2 * torch.randn_like(x)
        values = L.weight_norms(certificate, engine) | L.measured_floors(certificate, engine, {"x": torch.cat([x, x2])})
        values["|x|"] = max(L.measure(x, "rms", 1), L.measure(x2, "rms", 1))
        assert L.measure(module(x), "rms", 1) <= out.size.evaluate(values) * TOL
        change = (module(x) - module(x2)).pow(2).mean(-1).sqrt() / (x - x2).pow(2).mean(-1).sqrt()
        assert lip.evaluate(values) < 1e3                       # the premise, not 1 / sqrt(eps), bounds it
        assert change.max().item() <= lip.evaluate(values) * TOL


@pytest.mark.parametrize("constraint", ["stiefel", "spectral_ball", "sphere"])
def test_projected_norms_hold_through_training(constraint):
    """Constrained matrices' norms read from their radius bound the measured ones at every step (equal for Stiefel), so
    the certificate evaluated at them holds throughout training."""
    from tensor_engine import Assignment, EngineOptimizer, Manifold, SpectralBall, Stiefel
    from tensor_engine.param_geometry import is_matrix, is_vector
    from tensor_engine.torch_model import param_groups

    manifold = {"stiefel": Stiefel(step="raw"), "spectral_ball": SpectralBall(), "sphere": Manifold(step="raw")}
    optimizer = Assignment([(is_vector, ADAM, None), (is_matrix, ADAM, manifold[constraint])], constraint)
    graph = models.mlp(depth=3, act="tanh")
    d = derive(graph)
    model = GraphModel(graph, d, parameterize(d, optimizer), Shape({n: 6 for n in graph.dims}, {"width": 1.0}, {}))
    model = model.double()
    opt = EngineOptimizer(param_groups(model, 0.05, 1e-8, optimizer=optimizer, base_betas=(0.9, 0.99)))
    certificate = L.certify(model, SEQ)
    inputs = draw_inputs(model, 4, SEQ)
    projected_any = False
    for _ in range(5):
        opt.zero_grad()
        (y,), _ = model(None, inputs=inputs)
        y.pow(2).mean().backward()
        opt.step()
        measured, projected = L.weight_norms(certificate, model), L.projected_norms(certificate, model, opt)
        for name, value in measured.items():
            assert value <= projected[name] * TOL
            if constraint == "stiefel" and projected[name] != value:
                assert value == pytest.approx(projected[name], rel=1e-9)
        projected_any |= measured != projected
    assert projected_any


BALL_VOCAB, BALL_DIM, BALL_CLASSES, BALL_RADIUS = 7, 6, 5, 0.5      # vocabulary, column length, head outputs, radius


def _ball_table_model(p, tied, multiplier=1.0):
    """A float64 model: a lookup of a table whose columns lie in the p-norm ball (torch's ``max_norm``), tanh, and a
    head (``tied``: the table's transpose, reading every column). ``multiplier``: the table's rule multiplier."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d")
    table = g.linear(g.input("tokens", vocab), d, "table")
    g.limit_columns(table, NormBall(BALL_RADIUS, p))
    hidden = g.act(table, "tanh", name="hidden")
    g.loss(g.linear(hidden, vocab, "head", shared="table", scale=None, free_axes=("width",)) if tied else
           g.linear(hidden, g.dim("classes", width=1), "head"))
    derivation = derive(g)
    assert not derivation.unresolved
    rules = parameterize(derivation, ADAM)
    rules["table"] = dataclasses.replace(rules["table"], multiplier=Mono.of(scale=1))
    torch.manual_seed(0)
    sizes = {"vocab": BALL_VOCAB, "d": BALL_DIM, "classes": BALL_CLASSES}
    return GraphModel(g, derivation, rules, Shape(sizes, {"width": 1.0, "scale": multiplier}, {})).double()


def _adam(model):
    from tensor_engine import EngineOptimizer
    from tensor_engine.torch_model import param_groups
    return EngineOptimizer(param_groups(model, 0.05, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99)))


def _ids(ids):
    """The one-hot ``tokens`` input of the given ids ((batch, positions))."""
    return {"tokens": torch.nn.functional.one_hot(torch.as_tensor(ids), BALL_VOCAB).double()}


@pytest.mark.parametrize("p", [1.0, 1.5, 2.0, 3.0, math.inf])
def test_column_rms_bounds_a_columns_rms_and_attains_it(p):
    """A column clipped into the ball by torch's own renormalisation has RMS at most the bound, and the extremal column
    (a basis vector for p <= 2, a constant column for p >= 2) in the ball attains it."""
    bound = NormBall(BALL_RADIUS, p).column_rms(BALL_DIM)
    gen = torch.Generator().manual_seed(0)
    columns = torch.randn(40, BALL_DIM, generator=gen, dtype=torch.float64) * 10.0
    torch.embedding_renorm_(columns, torch.arange(40), BALL_RADIUS, p)
    assert L.measure(columns, "rms", 1) <= bound * TOL
    extremal = torch.zeros(BALL_DIM, dtype=torch.float64)
    if p <= 2:
        extremal[0] = BALL_RADIUS
    else:
        extremal += BALL_RADIUS * BALL_DIM ** (-1 / p)
    assert torch.linalg.vector_norm(extremal, p).item() == pytest.approx(BALL_RADIUS, rel=1e-12)
    assert L.measure(extremal, "rms", 1) == pytest.approx(bound, rel=1e-12)


@pytest.mark.parametrize("multiplier", [1.0, 3.0])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, math.inf])
def test_projected_norms_read_a_max_norm_tables_radius(p, tied, multiplier):
    """A lookup's table with a norm ball (every column read, so every column renormalised; the ball constrains the
    effective weight, multiplier x stored) has the radius-derived column RMS as its projected norm at every step, which
    bounds the measured one (strictly where the ball is slack; the unclipped table's norm is larger, so the ball binds);
    the tied head, which reads every column through the table, stays measured. The end-to-end assertions (the
    certificate at the projected norms bounds the output's magnitude and its change between two inputs) are a sanity
    check, not a tightness check."""
    model = _ball_table_model(p, tied, multiplier)
    opt = _adam(model)
    certificate = L.certify(model, SEQ)
    ((name_out, out),) = certificate.outputs.items()
    lookup, head = "table__0|table", "table__0|head" if tied else "head__0|head"
    assert set(certificate.weights) == {lookup, head}
    assert model.use_multiplier(certificate.weights[lookup][1]) == multiplier
    expected = BALL_RADIUS * BALL_DIM ** -min(0.5, 1 / p)
    first, second = _ids([[0, 1, 2, 3, 4], [5, 6, 0, 1, 2]]), _ids([[6, 5, 4, 3, 2], [0, 1, 2, 3, 6]])
    unclipped = L.weight_norms(certificate, model)[lookup]
    for _ in range(5):
        opt.zero_grad()
        (y,), _ = model(None, inputs=first)                  # renormalises the columns it reads, in place
        measured, projected = L.weight_norms(certificate, model), L.projected_norms(certificate, model, opt)
        assert projected[lookup] == pytest.approx(expected, rel=1e-12) and unclipped > projected[lookup]
        assert measured[lookup] <= projected[lookup] * TOL
        if p != 2.0:                                         # at p = 2 a clipped column is at the radius up to 1e-7
            assert measured[lookup] < projected[lookup]
        assert projected[head] == measured[head]
        (y2,), _ = model(None, inputs=second)
        (lip,) = certificate.input_lipschitz(name_out).values()
        allowed = lip.evaluate(projected) * L.measure(first["tokens"] - second["tokens"], "l1", 1)
        assert 0 < L.measure(y - y2, "rms", 1) <= allowed * TOL
        assert max(L.measure(y, "rms", 1), L.measure(y2, "rms", 1)) <= out.size.evaluate(projected) * TOL
        y.pow(2).mean().backward()
        opt.step()


def test_columns_no_input_selects_are_not_bounded_by_the_ball():
    """The ball clips only the columns an input selects: with ids 0..2 read, the table's largest column RMS stays above
    the radius-derived value (the unread columns keep their init), yet the certificate at the projected norm bounds the
    output change between inputs reading those columns."""
    model = _ball_table_model(2.0, False)
    opt = _adam(model)
    certificate = L.certify(model, SEQ)
    ((name_out, _),) = certificate.outputs.items()
    first, second = _ids([[0, 1, 2, 0, 1]]), _ids([[2, 1, 0, 0, 2]])
    y, y2 = _logits(model, first), _logits(model, second)
    measured, projected = L.weight_norms(certificate, model), L.projected_norms(certificate, model, opt)
    assert measured["table__0|table"] > projected["table__0|table"]
    (lip,) = certificate.input_lipschitz(name_out).values()
    allowed = lip.evaluate(projected) * L.measure(first["tokens"] - second["tokens"], "l1", 1)
    assert 0 < L.measure(y - y2, "rms", 1) <= allowed * TOL


def test_projected_norms_read_the_max_norm_of_a_traced_nn_embedding_through_its_layout_map():
    """A traced ``nn.Embedding(max_norm=...)`` (stored (vocab, width), read through a transpose map) tied to a head: the
    lookup's norm is the radius-derived one for a column of width entries, bounding the clipped table; the head's is
    measured."""
    from torch import nn

    from tensor_engine import trace

    class TiedHead(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed = nn.Embedding(7, width, max_norm=BALL_RADIUS, norm_type=3.0)
            self.head = nn.Linear(width, 7, bias=False)
            self.head.weight = self.embed.weight

        def forward(self, tokens):
            return self.head(self.embed(tokens))

    tokens = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 0, 1, 2]])
    traced = trace(TiedHead, lambda _m: (tokens,), (4, 8), {"tokens": "BT"})
    torch.manual_seed(0)
    certificate, engine = L.certify_module(traced, TiedHead(16).double(), {"width": 16}, 5)
    (lookup,) = [n for n, (_, op, _) in certificate.weights.items() if "parameter_map" in op.attrs and op.param.ball]
    engine(tokens)
    measured, projected = L.weight_norms(certificate, engine), L.projected_norms(certificate, engine, _adam(engine))
    assert projected[lookup] == pytest.approx(BALL_RADIUS * 16 ** (-1 / 3), rel=1e-12)
    assert measured[lookup] < projected[lookup]
    assert {n for n in measured if projected[n] != measured[n]} == {lookup}


def test_rules_reading_trailing_features_refuse_another_layout():
    """An op whose rule reads features on the trailing axes gets no bound when its input's layout puts them elsewhere
    (here channel-first), with the reason; an entrywise op keeps its bound."""
    from tensor_engine import Graph
    graph = Graph()
    channels, out = graph.dim("c", width=1), graph.dim("out")
    x = graph.input("x", channels, encoding="dense")
    x.layout = ("batch", channels, 4)
    ops = [graph.rope(x, "rot", over=channels), graph.linear(x, out, "W"), graph.norm(x, "ln"),
           graph.bias(x, "b")]
    for t in (*ops, graph.act(x, "tanh", name="y")):
        graph.loss(t)
    tensors = L.certify(build(graph, {"c": 4}), SEQ).tensors
    for t in ops:
        assert not tensors[t.name].size.bounded
        assert any("trailing" in r or "feature axes" in r for r in tensors[t.name].size.reasons), t.name
    assert tensors["y"].size.bounded


@pytest.mark.parametrize("act", ["tanh", "relu"])
def test_mup_stiefel_certificates_do_not_grow_with_width(act):
    """Under the engine's Adam rules with every matrix on a Stiefel manifold, every certified constant of an MLP is read
    off the radii (`projected_norms`), which the init sets: the derived init makes each layer's RMS -> RMS norm
    width-independent, so from width 32 to 256 the input- and weight-Lipschitz constants move by less than 15% (the
    Gaussian init's Frobenius norm concentrates), and every constant's derived growth is Theta(1)."""
    from tensor_engine import Assignment, EngineOptimizer, Stiefel, derive_for
    from tensor_engine.param_geometry import is_matrix, is_vector
    from tensor_engine.torch_model import param_groups

    optimizer = Assignment([(is_vector, ADAM, None), (is_matrix, ADAM, Stiefel())], "stiefel")
    graph = models.mlp(depth=3, act=act, biases=False)
    d = derive_for(graph, optimizer)
    rules = parameterize(d, optimizer)
    constants = []
    for ratio in (4, 8, 16, 32):
        torch.manual_seed(0)
        model = GraphModel(graph, d, rules, Shape({n: 8 for n in graph.dims}, {"width": float(ratio)}, {})).double()
        opt = EngineOptimizer(param_groups(model, 0.01, 1e-8, optimizer=optimizer, base_betas=(0.9, 0.99)))
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        opt.step()                                     # records each matrix's radius
        certificate = L.certify(model, SEQ)
        values = L.projected_norms(certificate, model, opt) | {"|x|": 1.0}
        ((_, out),) = certificate.outputs.items()
        constants.append([b.evaluate(values) for b in out.sources.values()])
    for per_width in zip(*constants):
        assert max(per_width) / min(per_width) < 1.15
    ((_, derived),) = G.exponents(certificate, G.weight_scales(certificate, d)).outputs.items()
    assert all(per == {"width": G.power(0)} for per in derived.values())


def test_a_normaliser_without_eps_is_bounded_only_under_its_premise():
    """eps = 0: the certificate is infinite until the premise is stated, and says which premise; at the floors measured
    on a batch it is finite."""
    model = build(norm_without_eps())
    certificate = L.certify(model, SEQ)
    ((_, out),) = certificate.outputs.items()
    (source, bound), *_ = out.sources.items()
    values = L.weight_norms(certificate, model) | {s: 1.0 for s in bound.symbols() if s.startswith("|")}
    assert bound.evaluate(values) == math.inf
    (why,) = certificate.explain(bound, values)
    assert why.startswith("premise 1/rms|") and "normalises has RMS at least" in why
    floors = L.measured_floors(certificate, model, draw_inputs(model, 2, SEQ))
    assert math.isfinite(bound.evaluate(values | floors)) and certificate.explain(bound, values | floors) == []


# ----- growth along the scaling axes ------------------------------------------------------------------------------

WIDTH, DEPTH = {"width": 1}, {"depth": 1}


def test_growth_composes_by_the_exponent_algebra():
    """A size factor carries its monomial and a symbol its stated growth: products add exponents, sums and maxima take
    the largest, minima the smallest; a zero bound is zero, a min drops an unstated (infinite) premise, a factor of
    undetermined growth leaves a product open and a term faster than every power makes a sum faster."""
    n = L.const(8.0, Mono.of(width=1))
    leaves = {"w": G.power(Fraction(-1, 2)), "fast": G.Growth("faster", why="fast"),
              "premise": G.Growth("infinite", why="unstated")}
    w, fast, premise = (L.symbol(name) for name in leaves)

    def g(bound):
        return G.growth(bound, WIDTH, leaves.__getitem__)
    assert g(n ** 0.5 * w) == G.power(0) and g(n ** -1 * w) == G.power(Fraction(-3, 2))
    assert g(n + w) == G.power(1) and g(L.largest(w, n ** -1)) == G.power(Fraction(-1, 2))
    assert g(L.least(n, w)) == G.power(Fraction(-1, 2)) and g(L.least(n, premise)) == G.power(1)
    assert g(n * fast).kind == "faster" and g(L.least(fast, w)) == G.power(Fraction(-1, 2))
    assert g(L.const(2.0, "a table") * n).kind == "open" and g(L.const(2.0, "a table") + fast).kind == "faster"
    assert g(n * premise).kind == "infinite" and g(L.ZERO * fast).kind == "zero"
    assert (n * 3 + n).kind == "const" and (n * 3 + n).value == 32 and g(n * 3 + n) == G.power(1)   # one scale folds
    assert (n + 1).kind == "sum" and g(n + 1) == G.power(1)                                 # two scales stay apart
    assert G.growth(n, DEPTH, leaves.__getitem__) == G.power(0)


def test_exp_growth_by_its_argument():
    """e^b (`claims.GROWTH_ALGEBRA`'s exp clauses): bounded where b is at most a constant by its constants (a min with
    one included) or of exponent below 0; faster than every power where b's exponent is above 0; open at exponent 0
    resting on a symbol (b = c log n gives n^c), and b's own kind where it is open, faster or infinite."""
    n = L.const(8.0, Mono.of(width=1))
    leaves = {"w": G.power(0), "u": G.power(Fraction(-1, 2)), "fast": G.Growth("faster", why="fast"),
              "premise": G.Growth("infinite", why="unstated")}
    w, u, fast, premise = (L.symbol(name) for name in leaves)

    def g(bound):
        return G.growth(bound, WIDTH, leaves.__getitem__)
    assert g((n ** -0.5).exp()) == G.power(0) and g(L.least(w * n, 3.0).exp()) == G.power(0)
    assert g(u.exp()) == G.power(0) and g((n ** -0.5 + 1).exp()) == G.power(0)
    assert g(w.exp()).kind == "open" and g((w * n).exp()).kind == "faster" and g(n.exp()).kind == "faster"
    assert g(fast.exp()).kind == "faster" and g(premise.exp()).kind == "infinite"
    assert g(L.const(2.0, "a table").exp()).kind == "open"
    assert G.growth(n.exp(), DEPTH, leaves.__getitem__) == G.power(0)


def _exp_mlp(bounded: bool) -> Graph:
    """x -> W_in -> tanh -> exp (its input in [-1, 1]) -> W_out, or with a hidden map W_h before the exp."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "tanh", name="t")
    h = h if bounded else g.linear(h, d, "W_h")
    g.loss(g.linear(g.act(h, "exp", name="e"), g.dim("out"), "W_out"))
    return g


@pytest.mark.parametrize("bounded", [True, False], ids=["exp_tanh", "exp_linear"])
def test_exp_certificate_holds_and_grows_by_its_input_range(bounded):
    """exp's rule is e^M at its input's max-norm bound M (`Activation.on_range`). Through tanh M <= 1, so every
    constant is Theta(1); after a hidden map M grows like width^(1/2) and every constant faster than every power.
    Either way the certified input-Lipschitz constant and output magnitude bound the measured ones."""
    graph = _exp_mlp(bounded)
    d = derive(graph)
    model = build(graph, derivation=d)
    certificate = L.certify(model, SEQ)
    ((name, out),) = certificate.outputs.items()
    ((_, rows),) = G.exponents(certificate, G.weight_scales(certificate, d)).outputs.items()
    assert {label: g["width"] if bounded else g["width"].kind for label, g in rows.items()} == \
        dict.fromkeys(rows, G.power(0) if bounded else "faster")
    torch.manual_seed(1)
    inputs = draw_inputs(model, 2, SEQ)
    norms, y = L.weight_norms(certificate, model), _logits(model, inputs)
    for trial in range(6):
        moved = inputs | {"x": inputs["x"] + 10.0 ** (-3 + trial / 2) * torch.randn_like(inputs["x"])}
        values = norms | {"|x|": max(L.measure(inputs["x"], "rms", 1), L.measure(moved["x"], "rms", 1))}
        allowed = (certificate.input_lipschitz(name)["x"].evaluate(values)
                   * L.measure(moved["x"] - inputs["x"], "rms", 1))
        assert 0 < L.measure(_logits(model, moved) - y, "rms", 1) <= allowed * TOL
        assert L.measure(y, "rms", 1) <= out.size.evaluate(values) * TOL


def test_weight_scales_read_zero_exactly_where_the_rules_init_a_dropped_parameter_at_zero():
    """Over the corpus' graph models (built under `parameterize`), a weight without a derived rule reads zero (None)
    exactly when its rule is an unstepped zero init (`Derivation.dropped`; gpt's key biases), its measured norm zero;
    any other reads why (a str)."""
    zero_inits = set()
    for name in (name for name in CASES if not name.startswith("traced_")):
        m = made(name)
        d = derive(m.model.graph)
        zero = {p for p, r in m.model.rules.items() if r.status is Status.UNSTEPPED and p not in d.params}
        assert d.dropped == zero == d.source.params.keys() - d.graph.params.keys() - d.unreached, name
        assert all(m.model.rules[p].init_std is None for p in zero), name
        scales, norms = G.weight_scales(m.certificate, d).scales, L.weight_norms(m.certificate, m.model)
        for symbol, (_, op, _) in m.certificate.weights.items():
            if op.param.name not in d.params:
                dropped = op.param.name in zero
                assert (scales[symbol] is None) == dropped, (name, symbol, scales[symbol])
                if dropped:
                    assert norms[symbol] == 0, (name, symbol)
                    zero_inits.add((name, op.param.name))
    assert {("gpt", "b_k0"), ("gpt", "b_k1")} <= zero_inits
    # negative control: a rule missing outside `dropped` (gpt's W_q0 taken out) reads why
    m = made("gpt")
    d = derive(m.model.graph)
    missing = dataclasses.replace(d, params={p: r for p, r in d.params.items() if p != "W_q0"})
    assert "W_q0" not in missing.dropped
    assert dataclasses.replace(d, unstepped={}).dropped == d.dropped
    scales = G.weight_scales(m.certificate, missing).scales
    assert [scales[s] for s, (_, op, _) in m.certificate.weights.items() if op.param.name == "W_q0"] == \
        ["W_q0: no derived rule"]
    # an unstepped parameter no loss reaches (no corpus model has one) is not dropped: it reads why
    graph = Graph()
    graph.loss(graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), graph.dim("out", width=1), "W"))
    graph.linear(graph.input("y", graph.dim("in2"), encoding="dense"), graph.dim("out2", width=1), "W_unused")
    d = derive(graph)
    assert d.unreached == {"W_unused"} and not d.dropped
    assert G.weight_scales(L.certify(build(graph, derivation=d), SEQ), d).scales["W_unused__0|W_unused"] == \
        "W_unused: no derived rule"


def test_growth_carries_the_assumptions_for_dropped_zero_weights():
    from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER

    m = made("gpt")
    d = derive(m.model.graph)
    weights = G.weight_scales(m.certificate, d)
    copied = G.WeightScales({s: scale for s, scale in weights.scales.items()}, weights.assumed)
    assumed = G.exponents(m.certificate, copied).assumed
    assert G.exponents(m.certificate, weights).assumed == assumed
    assert {"b_k0", "b_k1"} <= d.dropped
    for name in d.dropped:
        assert LOSS_INVARIANT_PARAMETER in d.unstepped[name]
        for statement in d.unstepped[name]:
            assert f"{name}: {statement.name}: {statement.statement}" in assumed
    with pytest.raises(AssertionError, match="dropped parameters lack unstepped records.*b_k0"):
        G.weight_scales(m.certificate, dataclasses.replace(d, unstepped={}))
    with pytest.raises(AttributeError, match=".*scales"):
        G.exponents(m.certificate, dict(weights.scales))
    with pytest.raises(TypeError, match="assumed"):
        G.WeightScales(dict(weights.scales))
    # No invariant pruning means no loss-invariance premise is introduced.
    m = made("mlp")
    d = derive(m.model.graph)
    assert not d.dropped
    assumed = G.exponents(m.certificate, G.weight_scales(m.certificate, d)).assumed
    assert not any(LOSS_INVARIANT_PARAMETER.statement in s for s in assumed)


def test_structurally_dropped_weights_add_no_assumptions():
    graph = Graph()
    dim = graph.dim("d", width=1)
    h = graph.bias(graph.input("x", dim, encoding="dense"), "b")
    h.producer.attrs["parameter_detached"] = True
    graph.loss(graph.linear(h, graph.dim("out"), "W"))
    d = derive(graph)
    assert d.dropped == {"b"} and d.unstepped["b"] == ()
    certificate = L.certify(build(graph, derivation=d), SEQ)
    weights = G.weight_scales(certificate, d)
    assert weights.scales["b__0|b"] is None and weights.assumed == ()
    assert G.exponents(certificate, weights).assumed == G.ASSUMED


def test_growth_reads_the_claims(monkeypatch):
    """`claims.RESIDUAL_PRODUCT` gives the product of a stream's blocks' factors and `claims.GROWTH_ALGEBRA` combines
    the exponents: changing either changes the derived growth."""
    graph = models.prenorm_mlp_stack()
    d = derive(graph)
    certificate = L.certify(build(graph, blocks=2, derivation=d), SEQ)
    scales = G.weight_scales(certificate, d)
    ((_, rows),) = G.exponents(certificate, scales).outputs.items()
    assert rows["input:x"]["depth"] == G.power(0)
    residual = lipschitz_claims.RESIDUAL_PRODUCT
    patch_claim(monkeypatch, lipschitz_claims, "RESIDUAL_PRODUCT",
                residual.__class__(**{**residual.__dict__, "formula": lambda exponent: 1}))
    ((_, rows),) = G.exponents(certificate, scales).outputs.items()
    assert rows["input:x"]["depth"] == G.power(1)
    algebra = lipschitz_claims.GROWTH_ALGEBRA
    patch_claim(monkeypatch, lipschitz_claims, "GROWTH_ALGEBRA",
                algebra.__class__(**{**algebra.__dict__, "formula": lambda kind, es: 2 * algebra.formula(kind, es)}))
    n = L.const(8.0, Mono.of(width=1))
    assert G.growth(n * L.symbol("w"), WIDTH, {"w": G.power(1)}.__getitem__) == G.power(4)


@pytest.mark.parametrize("name, graph, base", [("prenorm_stack", models.prenorm_mlp_stack, None),
                                               ("deep_transformer", models.deep_transformer, HEADS)])
def test_the_stack_recurrence_reproduces_the_unrolled_certificate(name, graph, base):
    """Iterating a stream's one-block recurrence (`lipschitz.Stack`: the block's bound at the last layer's magnitude
    and constants) over its blocks and reading the outputs over it (`Certificate.folded`) gives the unrolled
    certificate's magnitude and constants (a block parameter's: its first layer's), with every layer's weights at the
    same norms, exactly up to rounding."""
    certificate = L.certify(build(graph(), base, blocks=4), SEQ)
    assert not certificate.unfolded and certificate.stacks
    labels = sorted({certificate.label(s) for s in certificate.weights})
    values = {s: 1 + labels.index(certificate.label(s)) / 7 for s in certificate.weights}
    values |= dict.fromkeys(certificate.premises, 1.5)
    ((name_out, unrolled),) = certificate.outputs.items()
    values |= {s: 2.0 for b in (unrolled.size, *unrolled.sources.values()) for s in b.symbols() if s.startswith("|")}
    at = dict(values)
    for stack in certificate.stacks.values():
        size, constants = stack.entry.size.evaluate(at), {k: b.evaluate(at) for k, b in stack.entry.sources.items()}
        for layer in range(stack.blocks):
            point = at | {L.STREAM: size}
            lipschitz = stack.exit.sources.get(L.LAYER, L.ZERO).evaluate(point)
            constants = {k: lipschitz * constants.get(k, 0.0) + (b.evaluate(point) if k not in stack.own or layer == 0
                                                                   else 0.0)
                         for k, b in {**dict.fromkeys(constants, L.ZERO), **stack.exit.sources}.items() if k != L.LAYER}
            size = stack.exit.size.evaluate(point)
        at |= {stack.symbols["size"]: size} | {stack.symbols[k]: v for k, v in constants.items()}
    folded = certificate.folded[name_out]
    assert folded.size.evaluate(at) == pytest.approx(unrolled.size.evaluate(values), rel=1e-12)
    first = [k for k in unrolled.sources if k not in certificate.weights or certificate.weights[k][2] == 0]
    assert set(folded.sources) == set(first)
    for k in first:
        assert folded.sources[k].evaluate(at) == pytest.approx(unrolled.sources[k].evaluate(values), rel=1e-12), k


def residual_stack(variant: str = "plain"):
    """A pre-norm residual ReLU stack (W_e -> L blocks [norm, W_a, relu, W_b] -> norm, W_out), or a variant: "zero"
    (W_b zero-initialised), "tanh" (no norm and a capped tanh: its magnitude enters a min), "unfolded" (the head also
    reads the block's inner activation), "aux" (the inner activation is also a loss input)."""
    g = Graph()
    d_in, d, d_out = g.dim("in"), g.dim("d", width=1), g.dim("out")
    h = g.stream(g.linear(g.input("x", d_in, encoding="dense"), d, "W_e"), "stream", depth=Mono.of(depth=1))
    read = h if variant == "tanh" else g.norm(h, "ln", gain=False)
    inner = g.act(g.linear(read, d, "W_a"), "tanh" if variant == "tanh" else "relu", name="act")
    out = g.residual(h, g.linear(inner, d, "W_b", zero_init=variant == "zero"), "res")
    final = g.linear(g.norm(out, "ln_f", gain=False), d_out, "W_out")
    g.loss(g.add(final, g.linear(inner, d_out, "W_side"), "both") if variant == "unfolded" else final)
    if variant == "aux":
        g.loss(inner)
    return g


def _depth_exponents(graph, steps: bool = True) -> dict:
    """Each output constant's derived growth along depth, at 2 base blocks; checks the result states what it assumes
    (`lipschitz_growth.ASSUMED` and the normalisers' floors as Theta(1) premises)."""
    d = derive(graph)
    certificate = L.certify(build(graph, blocks=2, derivation=d), SEQ)
    result = G.exponents(certificate, G.weight_scales(certificate, d, steps=steps))
    assert result.assumed == G.ASSUMED + tuple(f"premise {s} is Theta(1): {text}"
                                               for s, text in certificate.premises.items())
    ((_, rows),) = result.outputs.items()
    return {label: per["depth"] for label, per in rows.items()}


def test_a_zero_branch_leaves_the_stack_bounded():
    """A zero-initialised branch weight at init makes the blocks' factors exactly 1: the stream's constants stay
    Theta(1) along depth (not zero), the parameters read only through the zero weight are zero."""
    derived = _depth_exponents(residual_stack("zero"), steps=False)
    assert derived["input:x"] == G.power(0) and derived["W_e|W_e"] == G.power(0)
    assert derived["W_a|W_a"].kind == "zero"


@pytest.mark.parametrize("variant, why", [("tanh", "not affine in its stream input's magnitude (it enters a min)"),
                                          ("unfolded", "W_side reads act, inside the blocks of stream stream")])
def test_stacks_the_recurrence_does_not_read_are_open(variant, why):
    """A block whose magnitude enters a min, or an op after the blocks reading one's inner tensor (whose folded state is
    its first layer's), leaves the growth along depth of every constant passing the blocks open, with the reason."""
    derived = _depth_exponents(residual_stack(variant))
    for label in ("input:x", "W_e|W_e", "W_a|W_a", "W_b|W_b"):
        assert derived[label].kind == "open" and why in derived[label].why, (label, derived[label])


def test_a_loss_inside_the_blocks_leaves_depth_open():
    """A loss read inside a stream's blocks (an auxiliary loss) has no folded state past the first layer: the
    certificate says so (`unfolded`) and every growth along depth is open."""
    graph = residual_stack("aux")
    d = derive(graph)
    certificate = L.certify(build(graph, blocks=2, derivation=d), SEQ)
    assert certificate.unfolded == "loss act is inside the blocks of stream stream"
    result = G.exponents(certificate, G.weight_scales(certificate, d))
    assert len(result.outputs) == 2
    assert all(per["depth"].kind == "open" for rows in result.outputs.values() for per in rows.values())


def test_a_block_factor_zero_at_the_stated_leaves_forgets_the_stream():
    """A block whose magnitude and Lipschitz factor are w S + b and w with w of zero growth (a zero-initialised weight)
    forgets its input: the last layer's magnitude grows like b and the input's constant like its per-block part,
    not zero."""
    stream = L.symbol(L.STREAM)
    numel = L.const(4.0, Mono.of(width=1))
    entry = L.Measured("rms", L.UNIT_BOUND, numel, sources={"input:x": L.UNIT_BOUND})
    exit = L.Measured("rms", L.symbol("w") * stream + L.const(0.5, Mono.of(depth=-1)), numel,
                      sources={L.LAYER: L.symbol("w"), "input:x": L.const(0.5)})
    stack = L.Stack("s", Mono.of(depth=1), 4, entry, exit, frozenset(), {"size": "size", "input:x": "x"})
    grown = G._stack_growths(stack, DEPTH, {"w": G.Growth("zero")}.__getitem__)
    assert grown == {"size": G.power(-1), "x": G.power(0)}


def test_spread_ratio_reads_the_layout_dim_order():
    """A head's RMS ratio is read with the feature axes in the layout's dim order (heads last here): all energy in head
    0 gives sqrt(heads); a layout naming other dims than the tensor's raises."""
    g = Graph()
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    q, k = (g.input(name, (heads, head_dim), encoding="dense") for name in "qk")
    scores = g.contract(q, k, over=head_dim, name="scores")
    value = torch.zeros(1, 2, 2, 3, dtype=torch.float64)          # (batch, positions, head_dim, heads)
    value[..., 0] = 1.0
    q.layout = k.layout = ("batch", g.seq, head_dim, heads)
    assert L.spread_ratio(scores.producer, [value, value], None) == pytest.approx(math.sqrt(3))
    q.layout = ("batch", g.seq, head_dim, g.dim("other"))
    with pytest.raises(ValueError, match="does not name its dims"):
        L.spread_ratio(scores.producer, [value, value], None)


def test_the_blocks_product_by_its_constant_part():
    """One block's factor c + R along depth: c = 1 with R ~ 1/L stays Theta(1) and R ~ L^(-1/2) grows faster than
    every power; c > 1 grows faster; c < 1, c = 0 (no identity path) and an undetermined Theta(1) constant (a weight
    norm) are open; c within rounding of 1 is 1; along an axis that does not grow the stack the product is the
    explicit one over its blocks."""
    stack = L.Stack("s", Mono.of(depth=1), 4, None, None, frozenset(), {})
    leaf = {"w": G.power(0), "v": G.power(1)}.__getitem__
    per_block = L.const(0.3, Mono.of(depth=-1))

    def product(factor, ray=DEPTH):
        return G.blocks_product(factor, stack, ray, leaf)
    assert product(1 + per_block) == G.power(0)
    assert product(1 + L.const(0.3, Mono.of(depth=Fraction(-1, 2)))).kind == "faster"
    assert product(2 + per_block).kind == "faster"
    assert "contract" in product(0.5 + per_block).why and "no identity path" in product(per_block).why
    assert "undetermined" in product(1 + L.symbol("w")).why
    # constant parts that are 1 up to rounding: 1/49 * 49 is 1 - 2^-53 in floats; 0.1 + 0.2 + 0.7 (kept apart by
    # their growth in width) sums to 1 under fsum
    assert product(49.0 * L.least(1 / 49, L.const(5.0, Mono.of(width=1))) + per_block) == G.power(0)
    assert product(0.1 + L.const(0.2, Mono.of(width=1)) + L.const(0.7, Mono.of(width=2)) + per_block) == G.power(0)
    assert product(1 + L.symbol("v"), WIDTH) == G.power(4)


def test_a_regroup_counts_its_touched_slots_with_their_growth():
    """A physical reshape's touched-slot count is Theta(1) where its output slots grow no faster than its input's,
    Theta(n_out / n_in) where they grow faster, and of no derived growth where neither holds."""
    from tensor_engine.primitives.reshape import _touched
    g = Graph()
    a = g.dim("a", width=1)
    x = g.input("x", a, encoding="dense")
    y = g.reshape(x, x.dims, "regroup")              # the slot sizes compared are given below
    y.producer.attrs.update(physical_shape=("batch", a), source_batch_axis=0)
    n, m, k = Mono.of(width=1), Mono.of(width=2), Mono.of(depth=1)
    assert _touched(y.producer, L.const(4, n), L.const(4, n)) is L.UNIT_BOUND                # equal slots: one each
    assert _touched(y.producer, L.const(8, m), L.const(4, n)).scale == Mono()
    assert _touched(y.producer, L.const(4, n), L.const(8, m)).scale == n
    assert isinstance(_touched(y.producer, L.const(4, n), L.const(8, k)).scale, str)


def _growth_constants(certificate, norms, typical, labels=None):
    ((_, out),) = certificate.outputs.items()
    values = norms | {s: 1.0 for s in certificate.premises if typical or s.startswith(L.FLOOR)}
    values |= {s: 1.0 for b in (out.size, *out.sources.values()) for s in b.symbols() if s.startswith("|")}
    bounds = {"size": out.size}
    bounds.update((certificate.label(key), bound) for key, bound in out.sources.items()
                  if key not in certificate.weights or certificate.weights[key][2] == 0)
    return {label: bound.evaluate(values) for label, bound in bounds.items() if labels is None or label in labels}


def _growth_exponents(certificate, d, ray, typical):
    result = G.exponents(certificate, G.weight_scales(certificate, d, steps=False), typical, {"ray": ray})
    ((_, derived),) = result.outputs.items()
    return {label: per["ray"] for label, per in derived.items()}


def _grown(graph, base, ray, ratios, exact: bool = False):
    """The derived growth along the ``ray`` (the axes grow as ratio^rate) of each output constant
    (`lipschitz_growth.exponents` under `weight_scales` at init) and the constants at each ratio (a block parameter's:
    its first layer's), at the init's measured weight norms (``exact``: at ratio^(the derived exponent), free of the
    draw's O(1) noise) with the floors and dense inputs at 1."""
    d = derive(graph)
    rules = parameterize(d, ADAM)
    measured = []
    for ratio in ratios:
        model = build(graph, base, derivation=d, rules=rules, ratios={a: float(ratio) ** r for a, r in ray.items()})
        certificate = L.certify(model, SEQ)
        norms = {s: float(ratio) ** float(scale.at(ray))
                 for s, scale in G.weight_scales(certificate, d, steps=False).scales.items()} if exact else \
            L.weight_norms(certificate, model)
        measured.append(_growth_constants(certificate, norms, typical=False))
        del model
    return _growth_exponents(certificate, d, ray, typical=False), measured


def _stack_ray(rays, branch_scale=None):
    """The prenorm stack's certificate (2 base blocks), its weight growths and the derived growth of each constant along
    each of ``rays`` (by label and ray name)."""
    graph = models.prenorm_mlp_stack(branch_scale=branch_scale)
    d = derive(graph)
    certificate = L.certify(build(graph, blocks=2, derivation=d), SEQ)
    scales = G.weight_scales(certificate, d, steps=False)
    ((_, rows),) = G.exponents(certificate, scales, rays=rays).outputs.items()
    return certificate, scales, rows


def test_growth_along_a_joint_ray_sums_the_block_exponents():
    """Pre-norm stack, width and depth growing together (rates r_w, r_d, n the ray's parameter). Derivation by hand: the
    derived residual multiplier L^-1 (L = n^r_d blocks) scales each block's branch, every weight norm and normaliser
    floor is Theta(1) in width, so a block's factor is 1 + c with c = Theta(1) n^-r_d (no width dependence, exponent
    e = -r_d), and the block count n^r_d has d = r_d: d + e = 0, so the product of the L blocks' factors is bounded
    (`claims.RESIDUAL_PRODUCT`). The stream's magnitude and the input's and embedding's constants stay Theta(1), the
    head's too; a block parameter's constant is one block's n^-r_d times that bounded product, exponent -r_d: -1 on
    (1, 1), -2 on (1, 2), whatever the width rate. The per-block factor is the stack's Lipschitz constant, checked on
    it."""
    rays = {"both": {"width": 1, "depth": 1}, "slow width": {"width": 1, "depth": 2}}
    certificate, scales, rows = _stack_ray(rays)
    for name, r_d in (("both", 1), ("slow width", 2)):
        assert {label: per[name] for label, per in rows.items()} == {
            "size": G.power(0), "input:x": G.power(0), "W_e|W_e": G.power(0), "W_out|W_out": G.power(0),
            "W_a|W_a": G.power(-r_d), "W_b|W_b": G.power(-r_d)}
        ray = {a: Fraction(r) for a, r in rays[name].items()}
        (stack,) = certificate.stacks.values()
        factor = stack.exit.sources[L.LAYER]
        leaf = G._leaves(certificate, ray, scales.scales, False, True)
        part, rest = G._part(factor, ray, leaf)
        assert part == 1 and rest == G.power(-r_d) and stack.depth.at(ray) == r_d
        assert G.blocks_product(factor, stack, ray, leaf) == G.power(0)


def test_the_joint_ray_is_not_the_max_of_its_axes():
    """The blocks' factor 1 + 0.3 / width with a block count growing with depth: along depth alone its constant part is
    1.3 > 1, so the product is faster than every power; along width alone (count fixed) it is Theta(1). On the ray
    (width 1, depth 1) the factor is 1 + n^-1 and the count n (d + e = 0): bounded, not the max of the two. On
    (1, 2) d + e = 1 > 0: faster; on (2, 1) d + e = -1: bounded. End to end, a prenorm stack whose branch is imposed
    to scale like width^-1 depth^-1 has block parameters' constants at exponent -1 on each axis alone and
    -r_w - r_d = -3 on (1, 2): the rate-weighted sum of its monomial, neither the axes' max (-1) nor their sum (-2)."""
    stack = L.Stack("s", Mono.of(depth=1), 4, None, None, frozenset(), {})
    factor = 1 + L.const(0.3, Mono.of(width=-1))
    product = {name: G.blocks_product(factor, stack, ray, {}.__getitem__)
               for name, ray in (("width", WIDTH), ("depth", DEPTH), ("(1, 1)", {"width": 1, "depth": 1}),
                                 ("(1, 2)", {"width": 1, "depth": 2}), ("(2, 1)", {"width": 2, "depth": 1}))}
    assert [product[k].kind for k in product] == ["power", "faster", "power", "faster", "power"]
    assert [product[k] for k in ("width", "(1, 1)", "(2, 1)")] == [G.power(0)] * 3
    _, _, rows = _stack_ray({"width": WIDTH, "depth": DEPTH, "(1, 2)": {"width": 1, "depth": 2}},
                            Mono.of(depth=-1, width=-1))
    assert rows["W_a|W_a"] == {"width": G.power(-1), "depth": G.power(-1), "(1, 2)": G.power(-3)}


def test_rays_that_are_not_growth_rates_or_move_the_positions_are_refused_or_open():
    """A ray with a negative or all-zero rate or an axis the certificate lacks raises; one that moves an axis fixed by
    the certificate's seq_len is open (with the reason), while the axes that do not stay derived."""
    graph = models.attention_block()
    d = derive(graph)
    certificate = L.certify(build(graph, HEADS, derivation=d), SEQ)
    scales = G.weight_scales(certificate, d)
    for ray in ({"width": -1}, {"width": 0}, {"height": 1}):
        with pytest.raises(ValueError, match="ray bad"):
            G.exponents(certificate, scales, rays={"bad": ray})
    rays = {"width": WIDTH, "moves seq": {"width": 1, "seq": 1}}
    ((_, rows),) = G.exponents(certificate, scales, rays=rays).outputs.items()
    assert {per["width"].kind for per in rows.values()} == {"power"}
    assert all(per["moves seq"].kind == "open" and "moves seq, fixed" in per["moves seq"].why for per in rows.values())


def test_a_zero_rate_stays_derived_and_a_zero_depth_rate_is_the_width_only_ray():
    """A zero rate on an axis the certificate fixes (seq) moves nothing: every constant stays derived and equals the
    width-only ray's. On the pre-norm stack, (width 1, depth 0) is the width-only ray (the block count is fixed)."""
    graph = models.attention_block()
    d = derive(graph)
    certificate = L.certify(build(graph, HEADS, derivation=d), SEQ)
    scales = G.weight_scales(certificate, d)
    rays = {"width": WIDTH, "zero seq": {"width": 1, "seq": 0}}
    ((_, rows),) = G.exponents(certificate, scales, rays=rays).outputs.items()
    assert {per["zero seq"].kind for per in rows.values()} == {"power"}
    assert all(per["zero seq"] == per["width"] for per in rows.values())
    _, _, rows = _stack_ray({"width": WIDTH, "zero depth": {"width": 1, "depth": 0}})
    assert all(per["zero depth"] == per["width"] for per in rows.values())


def _slope(measured, ratios, label: str, i: int) -> float:
    return math.log(measured[i + 1][label] / measured[i][label]) / math.log(ratios[i + 1] / ratios[i])


GROWING = [pytest.param("mlp", lambda: models.mlp(depth=3, act="tanh"), None, WIDTH, (8, 16, 32, 64, 128), False,
                        id="mlp"),
           *(pytest.param(*case, id=case[0], marks=pytest.mark.slow) for case in (
               ("gpt", models.gpt, HEADS, WIDTH, (8, 16, 32, 64, 128), False),
               ("gpt_typical", models.gpt, HEADS, WIDTH, (8, 16, 32, 64, 128), True),
               ("prenorm_stack", models.prenorm_mlp_stack, None, DEPTH, (8, 16, 32, 64, 128), False)))]


@cache
def _adam_setup(builder):
    graph = builder()
    d = derive(graph)
    return graph, d, parameterize(d, ADAM)


@cache
def _growth_case(name):
    builder, base, ray, ratios, typical = next(p.values[1:] for p in GROWING if p.values[0] == name)
    return builder, tuple((base or {}).items()), tuple(ray.items()), ratios, typical


_GROWTH_CERTIFICATES = {}


@pytest.fixture(scope="module", autouse=True)
def _clear_growth_certificates():
    yield
    _GROWTH_CERTIFICATES.clear()


@cache
def _growth_sample(builder, base, ray, ratio, seed):
    graph, d, rules = _adam_setup(builder)
    model = build(graph, base, derivation=d, rules=rules, seed=seed, ratios={a: float(ratio) ** r for a, r in ray})
    key = builder, base, ray, ratio     # no seed: the weights enter as symbols, valued per seed by `weight_norms`
    if key not in _GROWTH_CERTIFICATES:
        _GROWTH_CERTIFICATES[key] = L.certify(model, SEQ)
    certificate = _GROWTH_CERTIFICATES[key]
    return certificate, L.weight_norms(certificate, model)


@cache
def _growing_exponents(name):
    builder, base, ray, ratios, typical = _growth_case(name)
    _, d, _ = _adam_setup(builder)
    certificate, _ = _growth_sample(builder, base, ray, ratios[-1], 0)
    return _growth_exponents(certificate, d, dict(ray), typical)


def _growth_runs(name, seeds, labels):
    """Endpoint curves and the rows that vary across seeds at any of the five widths."""
    builder, base, ray, ratios, typical = _growth_case(name)

    def read(widths, subset=None):
        return [[_growth_constants(*_growth_sample(builder, base, ray, ratio, seed), typical, subset)
                 for ratio in widths] for seed in seeds]

    endpoints = read(ratios[-2:])
    noisy = {label for label in labels if _noisy(endpoints, label)}
    quiet = labels.keys() - noisy
    if quiet:
        earlier = read(ratios[:-2], quiet)
        full = [head + tail for head, tail in zip(earlier, endpoints)]
        noisy.update(label for label in quiet if _noisy(full, label))
    return endpoints, noisy


@cache
def _growing(name):
    """The derived growth of each output constant of a `GROWING` case, its nearest other exponent the graph derives
    (None: none), and the constants of fresh initialisations from seed SETS on: a pilot of SETS (seeds 0 .. SETS - 1)
    plans how many are read (`slope_null.planned` on each last slope against its nearest exponent); its own are not."""
    ratios = _growth_case(name)[3][-2:]
    derived = _growing_exponents(name)
    pilot, noisy = _growth_runs(name, range(SETS), derived)
    exponents = {float(g.exponent) for g in derived.values()}
    nearest = {label: min(exponents - {float(g.exponent)}, key=lambda e: abs(e - float(g.exponent)), default=None)
               for label, g in derived.items()}
    needed = max([SETS] + [slope_null.planned(slope_null.windows(_curves(pilot, label), ratios)[-1],
                                              float(g.exponent), nearest[label])
                           for label, g in derived.items() if label in noisy and nearest[label] is not None])
    fresh, noisy = _growth_runs(name, range(SETS, SETS + needed), derived)
    return derived, nearest, fresh, noisy


def _curves(runs, label):
    return [[constants[label] for constants in run] for run in runs]


def _noisy(runs, label) -> bool:
    """Whether the draw enters the constant (it differs between initialisations)."""
    return np.ptp(_curves(runs, label), axis=0).max() > 0


GROWING_NAMES = [pytest.param(p.values[0], marks=p.marks, id=p.id) for p in GROWING]


@pytest.mark.parametrize("name", GROWING_NAMES)
def test_derived_exponents_at_growing_shapes_are_powers(name):
    """Every constant's derived growth is a power law (gpt's worst case grows: its first layer's sources like width^3,
    worst-case inputs concentrating in one head; its typical case does not; the stack's block parameters fall like
    1 / depth). That a constant the draw does not enter converges to it at growing shapes is unverified: no bound on a
    certified constant's subleading terms is derived."""
    derived = _growing_exponents(name)
    for label, g in derived.items():
        assert g.kind == "power", (label, g)
    expected = {"gpt": ("input:tokens", 3), "gpt_typical": ("input:tokens", 0), "prenorm_stack": ("W_a|W_a", -1)}
    if name in expected:
        label, exponent = expected[name]
        assert derived[label] == G.power(exponent)


# at the band's edge: the gated initialisations put these mlp constants' last slopes beyond their band (-0.047 to
# -0.058), held-out ones (seeds 1000 on) within (-0.010 to -0.034): gated apart (`slope_null.FINDING`)
GROWING_EDGE = {("mlp", label) for label in ("size", "input:x", "W_h1|W_h1", "b_h1|b_h1", "W_h2|W_h2", "b_h2|b_h2")}


def _last_slope(name, label, g, nearest, runs):
    """``label``'s last log-slope over ``runs``, asserting it rejects the nearest other exponent with power."""
    ratios = _growth_case(name)[3][-2:]
    last = slope_null.windows(_curves(runs, label), ratios)[-1]
    if nearest is not None:
        assert last.rejects(nearest, at=float(g.exponent)), (label, last)
    return last


@pytest.mark.parametrize("name", GROWING_NAMES)
def test_measured_constants_last_slope(name):
    """A constant the draw enters: over the fresh initialisations its last log-slope rejects the nearest other exponent
    the graph derives with power and is the derived one in its band (held-out initialisations need no recorded offset);
    `GROWING_EDGE` apart."""
    derived, nearest, runs, noisy = _growing(name)
    for label, g in derived.items():
        key = (name, label)
        if label in noisy:
            last = _last_slope(name, label, g, nearest[label], runs)
            if key not in GROWING_EDGE:
                assert not slope_null.misses({key: last}, {key: float(g.exponent)}, []), (label, last)


@pytest.mark.parametrize("edge", sorted(GROWING_EDGE), ids=str)
def test_measured_constants_last_slope_at_the_band_edge(edge):
    """A `GROWING_EDGE` row's last slope: a strict expected miss of its band (`slope_null.expected_miss`)."""
    name, label = edge
    derived, nearest, runs, _ = _growing(name)
    last = _last_slope(name, label, derived[label], nearest[label], runs)
    missed = slope_null.misses({label: last}, {label: float(derived[label].exponent)})
    slope_null.expected_miss(missed, f"offset at the band's edge ({slope_null.FINDING})")


JOINT = [(None, {"width": 1, "depth": 1}, (32, 64), -1),
         (Mono.of(depth=-1, width=-1), {"width": 1, "depth": 2}, (8, 16), -3)]


def _joint_slopes(branch_scale, ray, ratios, block_exponent):
    """{label: (derived exponent, local log-slopes)} of the certificate's constants along a joint ray (width = base
    ratio^r_w, blocks ratio^r_d), with every weight norm at ratio^(its derived exponent) (the norms' own growth is
    `test_weight_scales_match_the_measured_norms'; a random draw's O(1) noise at these sizes swamps the slopes), and the
    graph's derived exponents."""
    graph = models.prenorm_mlp_stack(branch_scale=branch_scale)
    derived, measured = _grown(graph, None, ray, ratios, exact=True)
    assert derived["W_a|W_a"] == G.power(block_exponent)
    for label, g in derived.items():
        assert g.kind == "power", (label, g)
    return ({label: (float(g.exponent), [_slope(measured, ratios, label, i) for i in range(len(ratios) - 1)])
             for label, g in derived.items()}, {float(g.exponent) for g in derived.values()})


@pytest.mark.parametrize("branch_scale, ray, ratios, block_exponent", JOINT)
def test_joint_ray_last_slopes_are_nearest_the_derived_exponents(branch_scale, ray, ratios, block_exponent):
    """Each constant's last log-slope along the ray is nearer its derived exponent than any other exponent the graph
    derives. Convergence to that exponent is unverified because no bound on a certified constant's subleading terms
    is derived. The test omits the earlier ratios to reduce cost."""
    slopes, exponents = _joint_slopes(branch_scale, ray, ratios, block_exponent)
    for label, (exponent, local) in slopes.items():
        nearer = all(abs(local[-1] - exponent) < abs(local[-1] - other) for other in exponents - {exponent})
        assert nearer, (label, local)


@pytest.mark.slow
def test_a_residual_multiplier_above_one_over_depth_grows_faster_than_every_power():
    """At an imposed alpha = 1/2 a stack's blocks multiply its constants by factors 1 + c with sum c ~ depth^(1/2):
    the stream's sources are derived to grow faster than every power of the depth and the evaluated constants'
    log-slope keeps increasing; the head, read after the final norm, stays Theta(1)."""
    ratios = (16, 64, 256)
    derived, measured = _grown(models.prenorm_mlp_stack(branch_scale=Mono.of(depth="-1/2")), None, DEPTH, ratios)
    assert derived["W_out|W_out"] == G.power(0)
    for label in ("input:x", "W_e|W_e", "W_a|W_a", "W_b|W_b"):
        assert derived[label].kind == "faster" and "n^1/2 along depth=1" in derived[label].why
        assert 1 < _slope(measured, ratios, label, 0) < _slope(measured, ratios, label, 1), label


def _norm_changes(graph, base, d, rules, ratios, seed):
    """Per ratio, the weight norms at init, after one Adam step on one example at two positions (an aligned step), and
    the norms of the change three steps on 4 examples make, as {symbol: norm}, the dead (`liveness`) symbols left out
    of the steps; the last certificate and each use's (entry count, constant at init) at the last ratio."""
    from tensor_engine.liveness import liveness
    from tensor_engine.torch_model import param_groups
    init, aligned, many = [], [], []
    for ratio in ratios:
        def fresh_model():
            return build(graph, base, derivation=d, rules=rules, seed=seed, ratios={"width": float(ratio)})

        model = fresh_model()
        certificate = L.certify(model, SEQ)
        uses = {s: (op, layer, model.used_parameter(op, layer).detach().clone())
                for s, (_, op, layer) in certificate.weights.items()}
        init.append({s: of(op).weight_norm(op, w, model.ctx) for s, (op, _, w) in uses.items()})
        if ratio == ratios[-1]:
            sizes = {s: (w.numel(), bool((w == w.flatten()[0]).all())) for s, (_, _, w) in uses.items()}
        for samples, count, measured in (((1, 2), 1, aligned), ((4, SEQ), 3, many)):
            if measured is many:
                model = fresh_model()
            opt = torch.optim.Adam(param_groups(model, 1e-2, 1e-8, base_betas=(0.9, 0.99)))
            inputs = draw_inputs(model, *samples)
            dead = set(liveness(model, inputs=inputs).dead)
            for _ in range(count):
                opt.zero_grad()
                _logits(model, inputs).pow(2).mean().backward()
                opt.step()
            measured.append({s: of(op).weight_norm(op, model.used_parameter(op, layer).detach() - w, model.ctx)
                             for s, (op, layer, w) in uses.items() if certificate.weights[s][0] not in dead})
            del opt, model
        del uses
    return certificate, sizes, (init, aligned, many)


NORM_CASES = {"mlp": (models.mlp, None), "gpt": (models.gpt, HEADS)}
NORM_RATIOS = (16, 32)
STEPS_PART = 2      # the change three steps make: the step part bounds it


@cache
def _norm_rows(name, first, count):
    """{(part, symbol): (last log-slopes, one per initialisation first .. first + count - 1, `weight_scales`' exponent,
    the use's (entry count, constant at init) at the last width)} of the live, nonzero parts: 0 the init norm, 1 one
    aligned Adam step, `STEPS_PART`."""
    builder, base = NORM_CASES[name]
    graph, d, rules = _adam_setup(builder)
    certificate, sizes, initial = _norm_changes(graph, base, d, rules, NORM_RATIOS, first)
    runs = [initial]
    runs.extend(_norm_changes(graph, base, d, rules, NORM_RATIOS, seed)[2]
                for seed in range(first + 1, first + count))
    out = {}
    for part, scales in enumerate((G.weight_scales(certificate, d, steps=False),
                                   *[G.weight_scales(certificate, d, init=False)] * 2)):
        for s, scale in scales.scales.items():
            assert not isinstance(scale, str), (s, scale)
            measured = [run[part] for run in runs]
            if s not in measured[0][-1]:
                continue                                          # dead: no step
            if scale is None:
                assert all(m[-1][s] == 0 for m in measured), s
                continue
            slopes = [math.log(m[-1][s] / m[-2][s]) / math.log(NORM_RATIOS[-1] / NORM_RATIOS[-2]) for m in measured]
            out[part, s] = np.array(slopes), float(scale.get("width")), sizes[s]
    return out


def _rounding(slopes, size) -> float | None:
    """The float64 rounding bound on a last slope (a norm summing ``size`` entries errs by at most size eps relative,
    Higham's summation bound; a slope between two widths by twice that over the log of their ratio) when ``slopes``
    agree across initialisations within it, else None."""
    bound = 2 * size * np.finfo(np.float64).eps / math.log(NORM_RATIOS[-1] / NORM_RATIOS[-2])
    return bound if float(np.ptp(slopes)) <= bound else None


def _norm_count(name):
    """The fresh initialisations a pilot of SETS (seeds 0 .. SETS - 1) plans for every varying row
    (`slope_null.planned`, band alone: no competing exponent)."""
    return max(slope_null.planned(Mean.of(slopes), exponent, None)
               for slopes, exponent, (size, _) in _norm_rows(name, 0, SETS).values() if _rounding(slopes, size) is None)


# (case, part, symbol): a last slope off `weight_scales`' exponent beyond the band, measured on held-out initialisations
# 1000 .. 1000 + `_norm_count` - 1 (disjoint from the pilot, 0 .. SETS - 1, and the gated ones, SETS on;
# regression tripwires that bound nothing: `slope_null.FINDING`): the init norms' finite-width terms at widths 16 -> 32
# and the first Adam step's eps / |g| part
NORM_OFFSETS = {
    ("mlp", 0, "W_in__0|W_in"): Mean(-0.028, 0.00603, 85), ("mlp", 0, "W_out__0|W_out"): Mean(-0.0753, 0.00834, 85),
    ("gpt", 0, "wte__0|wte"): Mean(-0.0387, 0.00409, 190), ("gpt", 0, "wpe__0|wpe"): Mean(-0.0291, 0.00605, 190),
    ("gpt", 0, "head__0|head"): Mean(-0.0734, 0.00585, 190), ("gpt", 0, "W_q0__0|W_q0"): Mean(0.00952, 0.00231, 190),
    ("gpt", 0, "W_k0__0|W_k0"): Mean(0.00966, 0.00254, 190), ("gpt", 0, "W_v0__0|W_v0"): Mean(0.0115, 0.00227, 190),
    ("gpt", 0, "W_o0__0|W_o0"): Mean(0.0103, 0.00215, 190), ("gpt", 0, "W_up0__0|W_up0"): Mean(0.0076, 0.00251, 190),
    ("gpt", 0, "W_q1__0|W_q1"): Mean(0.0156, 0.00235, 190), ("gpt", 0, "W_k1__0|W_k1"): Mean(0.0119, 0.00241, 190),
    ("gpt", 0, "W_v1__0|W_v1"): Mean(0.0129, 0.00228, 190), ("gpt", 0, "W_o1__0|W_o1"): Mean(0.00933, 0.00213, 190),
    ("gpt", 0, "W_up1__0|W_up1"): Mean(0.0138, 0.00246, 190),
    ("gpt", 0, "W_down1__0|W_down1"): Mean(0.0104, 0.00241, 190),
    ("gpt", 1, "wte__0|wte"): Mean(-1.08e-06, 2.84e-07, 190), ("gpt", 1, "wpe__0|wpe"): Mean(-1.34e-06, 1.75e-07, 190),
    ("gpt", 1, "ln1_0__0|ln1_0"): Mean(-2.28e-08, 5.36e-09, 190),
    ("gpt", 1, "ln2_0__0|ln2_0"): Mean(-4.05e-08, 8.73e-09, 190),
    ("gpt", 1, "ln1_1__0|ln1_1"): Mean(-3.22e-08, 6.22e-09, 190),
    ("gpt", 1, "ln2_1__0|ln2_1"): Mean(-3.91e-08, 8.52e-09, 190),
    ("gpt", 1, "ln_f__0|ln_f"): Mean(-1.52e-08, 2.75e-09, 190),
    ("gpt", 1, "ln1_b0__0|ln1_b0"): Mean(-3.9e-06, 1.02e-06, 190),
    ("gpt", 1, "ln2_b1__0|ln2_b1"): Mean(-1.89e-06, 5.69e-07, 190),
}
# at the band's edge: held-out and gated initialisations disagree on whether these are beyond the band (or on the
# offset): gated apart (`test_weight_scales_at_the_band_edge`)
NORM_EDGE = {("mlp", 0, "W_h1__0|W_h1"), ("gpt", 0, "W_down0__0|W_down0"), ("gpt", 0, "W_k1__0|W_k1"),
             ("gpt", 1, "W_k1__0|W_k1"), ("gpt", 1, "ln2_b1__0|ln2_b1")}


def _norm_misses(name, keys):
    """`slope_null.misses` of the gated rows ``keys`` (their recorded offsets attached)."""
    rows = _norm_rows(name, SETS, _norm_count(name))
    return slope_null.misses({key: Mean.of(rows[key][0]) for key in keys}, {key: rows[key][1] for key in keys},
                             {tuple(key): offset for (case, *key), offset in NORM_OFFSETS.items()
                              if case == name and tuple(key) in keys})


@pytest.mark.slow
@pytest.mark.parametrize("name", NORM_CASES)
def test_weight_scales_match_the_measured_norms(name):
    """`weight_scales` against weight norms measured at growing width (last log-slope, over the fresh initialisations
    `_norm_count` plans): its init part is each use's norm at init (a zero init part is a zero norm); its step part one
    Adam step at the derived rules on one example at two positions (lr times the sign of a rank-2 gradient: an aligned
    step; one position would leave attention's scores untrained), and it bounds the change three steps on 4 examples
    make (the slope is not above it). Parameters the loss is invariant to (`liveness`: attention's key bias) train on
    rounding only and are left out of the step parts. Each slope is its exponent in its band, or at its recorded offset
    (`NORM_OFFSETS`); `NORM_EDGE` apart. A slope that does not vary beyond float64 rounding (`_rounding`) is checked by
    exact agreement, allowed only for the init norm of a constant-init use (a gain: nothing drawn, so the same for
    every seed); any other quantity without spread fails."""
    rows = _norm_rows(name, SETS, _norm_count(name))
    gated = []
    for key, (slopes, exponent, (size, constant)) in rows.items():
        if (bound := _rounding(slopes, size)) is not None:
            assert key[0] == 0 and constant, f"{key}: no spread over its initialisations, yet it is drawn: {slopes}"
            assert np.all(np.abs(slopes - exponent) <= bound), (key, exponent, slopes, bound)
        elif key[0] == STEPS_PART:
            mean = Mean.of(slopes)
            assert mean.conforms(exponent) or mean.value < exponent, (key, exponent, mean)
        elif (name, *key) not in NORM_EDGE:
            gated.append(key)
    assert not _norm_misses(name, gated)


@pytest.mark.slow
@pytest.mark.parametrize("edge", sorted(NORM_EDGE), ids=str)
def test_weight_scales_at_the_band_edge(edge):
    """A `NORM_EDGE` row: a strict expected miss of its gate (`slope_null.expected_miss`)."""
    name, *key = edge
    slope_null.expected_miss(_norm_misses(name, [tuple(key)]), f"at the band's edge ({slope_null.FINDING})")


def test_weight_scales_read_a_flat_step_s_spectrum():
    """Under DUAL on a tied transformer (width 8-32, one step on 2 sequences) each weight's per-step change in its use's
    norm has a last log-slope, over independent initialisations, that is `weight_scales`' step part: a flat-spectrum
    step moves a spectral norm by its Frobenius norm over sqrt(rank) (entry -1/2 plus gain fan_in - rank / 2 = 1/2 gives
    0 for the square matrices), not the aligned rank-one bound entry + fan_in = 1/2; the tied head's (spectral, flat)
    change grows like its fan-in at fixed vocab."""
    graph = models.deep_transformer(tied=True)
    d = derive_for(graph, DUAL)
    rules = parameterize(d, DUAL)
    base = {"vocab": 32, "d_model": 8, "heads": 2, "head_dim": 4, "d_ff": 16}
    lr, ratios, runs = 1e-3, (1, 2, 4), []
    for seed in range(SETS):
        changes = []
        for ratio in ratios:
            torch.manual_seed(seed)
            shape = Shape(base, {"width": float(ratio), "depth": 1.0}, {"stream": 1})
            model = GraphModel(graph, d, rules, shape).double()
            certificate = L.certify(model, 4)
            uses = {s: (op, layer, model.used_parameter(op, layer).detach().clone())
                    for s, (_, op, layer) in certificate.weights.items()}
            tokens, targets = torch.randint(0, 32, (2, 4)), torch.randint(0, 32, (2, 4))
            loss_fn(model(tokens)[0], targets).backward()
            EngineOptimizer(param_groups(model, lr, 1e-12, optimizer=DUAL, base_betas=(0.9, 0.99)), momentum=0.0).step()
            changes.append({s: of(op).weight_norm(op, model.used_parameter(op, layer).detach() - w, model.ctx)
                            for s, (op, layer, w) in uses.items()})
        runs.append(changes)
    for s, scale in G.weight_scales(certificate, d, init=False).scales.items():
        slopes = [math.log(c[-1][s] / c[-2][s]) / math.log(ratios[-1] / ratios[-2]) for c in runs]
        mean = Mean.of(slopes)
        assert mean.conforms(float(scale.get("width"))), (s, scale, mean)
