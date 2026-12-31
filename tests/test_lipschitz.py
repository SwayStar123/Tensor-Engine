"""Lipschitz certificates (`tensor_engine.lipschitz`): the bound algebra, the norm conversions, which rules are unbounded,
certified modules, and the constants' derived growth along the scaling axes."""
from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import derive, lipschitz as L, lipschitz_growth as G
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph, Reduction
from tensor_engine.activations import ACTIVATIONS, numpy_functions
from tensor_engine.assumptions import bounded_data, subgaussian_input
from tensor_engine.claims import lipschitz as lipschitz_claims
from tensor_engine.model_zoo import models
from tensor_engine.primitives import PRIMITIVES, of
from tensor_engine.parameterization import Status
from tensor_engine.primitives.act import range_claims
from tensor_engine.primitives.route import moe_block
from tensor_engine.torch_model import GraphModel
from tensor_engine.validate import draw_inputs
from tests.cached import cache
from tests.defn_corpus import coordinatewise

from .lipschitz_harness import HEADS, SEQ, TOL, OpCheck, _adam_setup, _logits, build, check_bounds
from .patching import patch_claim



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
    magnitude bound holds. An activation bounded only on a range: both on several ranges |x| <= m, within 1e-3, and on
    x <= 0 where it declares them there (`Activation.nonpositive`)."""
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
    if act.nonpositive is not None:      # on x <= 0: sup |phi| and sup |phi'| as declared, within 1e-3
        magnitude, slope, _ = act.nonpositive
        below = x <= 0
        assert magnitude * (1 - 1e-3) <= np.abs(y[below]).max() <= magnitude * TOL
        assert slope * (1 - 1e-3) <= slopes[below[1:] & below[:-1]].max() <= slope * TOL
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


# ----- each rule checked numerically --------------------------------------------------------------------------------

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
    y = g.bias(y, "conv_b", zero_init=False, channel_axis=1)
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


CLAMP_EPS = 1e-3


def norms_graph():
    """Every normalisation kind, with and without a learned gain, over 2 feature groups, and `F.normalize`'s clamped l2
    norm, summed."""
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
    y = g.add(y, g.norm(h, "normalize", gain=False, kind="l2", eps=CLAMP_EPS, clamp=True), "sum_normalize")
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

        traced = trace(lambda **sizes: module(**sizes).train(not evaluating), example, None, layouts, axes=axes,
                       objective=CROSS_ENTROPY)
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
    (at its own positions where fewer, or where it records a physical shape: that may fix them), the model zoo, and
    the variants only an extra graph or a traced module builds."""
    def positions(case, kwargs):
        seq = kwargs.get("seq", SEQ)
        return seq if any("physical_shape" in op.attrs for op in case.graph().ops) else min(seq, SEQ)

    cases = {f"conformance:{kind}": graph_case(case.graph, (kwargs := dict(case.kwargs)).get("base"),
                                               positions(case, kwargs))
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
           ("conv_net", conv_net, {"kernel": 9}), ("coordinatewise", coordinatewise, {"heads": 2, "packed": 12})]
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
    """(op, the reasons its own rule is unbounded) of every op of a corpus model, the rule at its executed operands."""
    m = made(name)
    checks = [OpCheck(m.model, op, m.values, m.certificate, m.seq) for op in m.model.graph.ops]
    return [(c.op, c.unbounded()) for c in checks]


# ----- which ops have no finite rule ---------------------------------------------------------------------------------------

# the ops whose own rule is unbounded at their executed operands, by corpus model: the reasons they give
TIES = "no finite bound: its top-k selection jumps where its scores tie"
SLOT_SUM = "no bound derived: a sum over its p label: its constant is the label's count, which the certificate's " \
    "context does not carry"
UNBOUNDED = {
    "conformance:route": {f"route routed: {TIES}"},
    "conformance:feature_softmax": {f"route routed: {TIES}"},
    "conformance:keymask": {f"keymask {name}: {TIES}" for name in ("far", "grouped")},
    "position_reductions": {f"position_reduce total: {SLOT_SUM}"},
    "conformance:scan": {f"scan cumsum_positions: {SLOT_SUM}",
                         "scan cumprod_positions: no bound derived: no Lipschitz rule for a prod reduction"},
    "conformance:step": {"step gate: no finite bound: the step leaf positive jumps at its breakpoints",
                         "step rounded: no finite bound: the step leaf round jumps at its breakpoints"},
    "moe_normalized_every_member": {"route routed: no bound derived: its denominator has no floor"},
    "traced_batch_norm": {"norm bn.weight: no bound derived: its statistic sums over batch or position entries, coupling "
                          "the slots, whose count is not in the shape"},
    "traced_grouped_convolution": {
        "bias conv.bias: no bound derived: its term places features off the executed axes certify measures",
        "grouped conv.weight: no bound derived: its term places features off the executed axes certify measures"},
}


def test_exactly_these_rules_are_unbounded():
    found = {name: {reason for _, reasons in survey(name) for reason in reasons} for name in CASES}
    assert {name: reasons for name, reasons in found.items() if reasons} == UNBOUNDED


def test_a_concat_along_keys_counts_every_parts_keys():
    """A pairwise concat along its keys (keymask's scores) holds the parts' keys together: its key count, which converts
    its max bound to keys_l1, is their sum."""
    m = made("conformance:keymask")
    op = next(op for op in m.model.graph.ops if op.output.name == "scores")
    tensors = m.certificate.tensors
    assert tensors["scores"].keys.value == sum(tensors[t.name].keys.value for t in op.inputs)


# Primitive Lipschitz bounds hold at random points and at the worst points a gradient ascent on the ratio finds
# (`lipschitz_harness.check_bounds`), skipping only ops whose own rule is unbounded: dense, convolution (a non-trailing
# layout) and sphere matrices (every op of nGPT's renormalised residual); attention's (a lookup, a draw, a residual
# add; its softmax rows are sink_softmax's rule); normalisers (every norm kind, grouped, clamped), fixed maps and tables
# and parameters entrywise and cropped; every activation with a Lipschitz rule;
# and one model's ops of each other kind whose term has a node rule
# (contractions, reductions, moves, softmax rows, fixed masks, an all-selecting top-k)
@pytest.mark.parametrize("name, kinds", [
    ("traced_cnn", {"linear", "bias", "act", "spatial_pool", "position_reduce"}), ("ngpt_stack", None),
    ("dropout_attention", {"linear", "contract", "dropout", "attend", "reshape", "add"}),
    ("acts", {"act"}), ("norms", {"norm"}), ("fixed_maps", {"scale", "offset"}),
    ("coordinatewise", {"gain", "bias", "lerp"}),
    ("conformance:keymask", {"concat", "keymask"}), ("conformance:hyper_residual", {"expand", "hyper_residual"}),
    ("conformance:mix", {"mix"}), ("conformance:feature_softmax", {"feature_softmax", "grouped"}),
    ("moe_every_member", {"route"}), ("conformance:depth_push", {"depth_push", "depth_stack"}),
    ("conformance:scan", {"scan"}), ("conformance:shortconv", {"shortconv"}),
    ("conformance:sink_softmax", {"sink_softmax"}), ("conformance:spatial_transform", {"spatial_transform"}),
    ("conformance:unfold", {"unfold"})])     # feature_reduce: the clean case of `check_bounds`' plant
def test_primitive_bounds_hold(name, kinds):
    failures = check_bounds(made(name), [op for op, reasons in survey(name)
                                         if not reasons and (kinds is None or op.kind in kinds)])
    assert not failures, "\n".join(failures)


def _gained(x, y) -> dict:
    """Terms whose max-norm change passes a gain or a copy before it meets the factor ``y``, over a feature of ``x``."""
    from tensor_engine.defn import term
    f = x.labels[-1]

    def times(c, a):
        return term.co("mul", term.Const((), value=c), a)

    largest = term.red("max", (f,), x)
    e = term.co("exp", term.co("sub", x, term.Stop(largest)))
    softmax = term.co("div", e, term.red("sum", (f,), e))
    return {"scaled": term.co("mul", times(0.5, x), y),
            "copied": term.co("mul", term.move(x.labels, term.Bc(f, f.dim), largest), y),
            "twice": term.co("mul", times(0.1, times(0.1, softmax)), y)}


def _rewritten(monkeypatch, rewrite):
    """The corpus case with a product whose term is ``rewrite`` of its operands' terms: (case, op, the term)."""
    from tensor_engine.defn import run, term
    m = made("modern_transformer")
    op = next(op for op in m.model.graph.ops if op.kind == "mul")
    out = rewrite(*of(op).defn(op).out.args)
    monkeypatch.setattr(type(of(op)), "defn", lambda self, o: term.Defn(
        out, lambda xs, w, ctx: run.node_value(out, out, o, xs, w, ctx)))
    return m, op


@pytest.mark.parametrize("which", ["scaled", "copied", "twice"])
def test_a_gain_scales_a_max_norm_change_once(which, monkeypatch):
    """Operands held in max with every entry below 1."""
    m, op = _rewritten(monkeypatch, lambda x, y: _gained(x, y)[which])
    names = [t.name for t in op.inputs]
    held = {n: dataclasses.replace(m.certificate.tensors[n], norm="max") for n in names}
    small = dataclasses.replace(m, certificate=dataclasses.replace(m.certificate, tensors={**m.certificate.tensors,
                                                                                           **held}),
                                values={**m.values, **{n: 0.1 * m.values[n] for n in names}})
    assert max(small.values[n].abs().max() for n in names) < 1
    failures = check_bounds(small, [op])
    assert not failures, "\n".join(failures)


def test_index_maps_keep_growth_and_refuse_key_taps(monkeypatch):
    """A gather of a whole growing axis has a constant of no growth; a join of fixed parts the growth of all of them,
    not the first's; a window whose taps are keys has no rule; moves off the executed axes count the keys they make."""
    from tensor_engine.defn import term

    def bound(rewrite):
        with monkeypatch.context() as patch:
            m, op = _rewritten(patch, rewrite)
            return L.op_bound(op, [m.certificate.tensors[t.name] for t in op.inputs], None, m.model.ctx)

    def filled(x, y):
        f = x.labels[-1]
        return term.co("mul", x, term.move((f,), term.Bc(f, f.dim), term.Const((), value=2.0)))

    def gathered(x, y):
        f = x.labels[-1]
        g = term.feature(f.dim, "#gathered")
        return term.move((*x.labels[:-1], g), term.Gat(f, g, slice(None)), x)

    def joined(x, y):
        parts = term.Const((), value=1.0), term.Const((), value=lambda ctx: 1.0)
        return term.co("mul", x, term.move(x.labels[-1:], term.Cat(x.labels[-1]), *parts))

    def windowed(x, y):
        at, tap = term.Label("at", term.POSITION), term.Label("tap", term.KEY, extent=2)
        return term.move((x.labels[0], at, *x.labels[2:]), term.Aff(x.labels[1], at, tap, kernel=2), x)

    def repeated(x, y):
        key = term.Label("key", term.KEY, extent=7)
        return term.move((x.labels[-1], x.labels[0], key), term.Gat(x.labels[1], key, (0,) * 7), x)

    def spread_keys(x, y):
        key = term.Label("key", term.KEY, extent=1000)
        return term.move((x.labels[-1], x.labels[0], x.labels[1], key), term.Bc(key, 1000), x)

    assert bound(repeated).keys.value == 7
    assert bound(spread_keys).keys.value == 1000
    assert bound(filled).inputs[0].value == 2
    assert bound(gathered).inputs[0].scale == Mono()
    assert isinstance(bound(joined).inputs[0].scale, str)
    assert any("taps are keys" in reason for reason in bound(windowed).size.reasons)
    key, picked = term.Label("k", term.KEY, extent=5), term.Label("k7", term.KEY, extent=7)
    m, op = _rewritten(monkeypatch, lambda x, y: term.move(
        (*x.labels[:-1], picked, x.labels[-1]), term.Gat(key, picked, (0,) * 7),
        term.Input((*x.labels[:-1], key, x.labels[-1]), 0)))
    held = L.Measured("keys_l1", L.const(1.0), L.const(1.0), L.const(5.0))
    read = L.op_bound(op, [held, held], None, m.model.ctx)
    assert read.norm == "keys_l1" and (read.keys.value, read.size.value, read.inputs[0].value) == (7, 7, 7)


def test_certify_composes_by_the_claim(monkeypatch):
    """The composition reads `claims.LIPSCHITZ_COMPOSITION`: doubling its combination doubles every constant."""
    model = build(models.mlp(depth=2))
    before = L.certify(model, SEQ)
    claim = lipschitz_claims.LIPSCHITZ_COMPOSITION
    doubled = dataclasses.replace(claim, formula=lambda terms: {k: v * 2 for k, v in claim.formula(terms).items()})
    patch_claim(monkeypatch, lipschitz_claims, "LIPSCHITZ_COMPOSITION", doubled)
    after = L.certify(model, SEQ)
    (name,) = before.outputs
    norms = L.weight_norms(before, model)
    for source, bound in before.outputs[name].sources.items():
        assert after.outputs[name].sources[source].evaluate(norms) >= 2 * bound.evaluate(norms) * (1 - 1e-12)


BALL_RADIUS = 0.5      # radius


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
    # the check model's unit rules are no coefficients to execute; the ball bounds the lookup whatever the optimizer
    optimizer = torch.optim.Adam(engine.parameters())
    measured, projected = L.weight_norms(certificate, engine), L.projected_norms(certificate, engine, optimizer)
    assert projected[lookup] == pytest.approx(BALL_RADIUS * 16 ** (-1 / 3), rel=1e-12)
    assert measured[lookup] < projected[lookup]
    assert {n for n in measured if projected[n] != measured[n]} == {lookup}


def test_rules_reading_trailing_features_refuse_another_layout():
    """An op whose hand rule reads features on the trailing axes gets no bound when its input's layout puts them
    elsewhere (here channel-first), with the reason; a term-derived rule (a linear map, entrywise) keeps its bound."""
    from tensor_engine import Graph
    graph = Graph()
    channels, out = graph.dim("c", width=1), graph.dim("out")
    x = graph.input("x", channels, encoding="dense")
    x.layout = ("batch", channels, 4)
    rot = graph.rope(x, "rot", over=channels)
    derived = (graph.linear(x, out, "W"), graph.act(x, "tanh", name="y"))
    for t in (rot, *derived):
        graph.loss(t, CROSS_ENTROPY)
    tensors = L.certify(build(graph, {"c": 4}), SEQ).tensors
    assert not tensors["rot"].size.bounded
    assert any("trailing" in r for r in tensors["rot"].size.reasons)
    assert all(tensors[t.name].size.bounded for t in derived)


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


def test_a_clamped_l2_norms_constant_is_one_over_eps():
    """`F.normalize` (clamped at eps, width 8): its RMS -> RMS constant is 1/eps (P489 (1)), attained between (eps/10)
    e_1 and 0, where 1/sqrt(eps) would fail."""
    model = build(norms_graph(), {"d": 8})
    op = model.graph.tensors["normalize"].producer
    x = L.Measured("rms", L.const(1.0), L.extent(model.ctx, op.inputs[0].dims))
    constant = L.op_bound(op, [x], None, model.ctx).inputs[0].evaluate({L.FLOOR + "normalize": math.inf})
    small = torch.zeros(1, 1, 8, dtype=torch.float64)
    small[..., 0] = CLAMP_EPS / 10
    rms = (of(op).run(op, [small], None, model.ctx).pow(2).mean() / small.pow(2).mean()).sqrt().item()
    assert constant == pytest.approx(1 / CLAMP_EPS, rel=1e-12) and rms == pytest.approx(1 / CLAMP_EPS, rel=1e-12)


NORM_KINDS = [("rms", False), ("layer", False), ("l2", True), ("l2", False)]   # mean, centred mean, sums (l2: c = 1)


def _norm_case(kind: str, clamp: bool, n: int, eps: float):
    g = Graph()
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    g.loss(g.linear(g.norm(x, "y", gain=False, kind=kind, eps=eps, clamp=clamp), g.dim("out"), "W_out"))
    model = build(g, {"d": n})
    op = model.graph.tensors["y"].producer
    return model, op, lambda u: of(op).run(op, u, None, model.ctx)


def _constants(model, op, norms: tuple, floor: float | None) -> dict:
    """The rule's constants of the op's one input per norm at a floor on its numerator's RMS (None: none stated)."""
    premise = {L.FLOOR + "y": math.inf if floor is None else 1 / floor}
    return {norm: L.op_bound(op, [L.Measured(norm, L.const(1.0), L.extent(model.ctx, op.inputs[0].dims))], None,
                             model.ctx).inputs[0].evaluate(premise) for norm in norms}


def _pairs(kind: str, n: int) -> list:
    return ([(2 * k / n, 2 * math.sqrt((n - 1) * k * (n - k)) / n) for k in range(1, n)] if kind == "layer"
            else [(1, math.sqrt(n))])


def _floor_supremum(kind: str, clamp: bool, n: int, eps: float, rho: float | None) -> float:
    """The exact max -> max (= l1 -> l1) constant at the floor, enumerated over P489's pairs (2): (3) clamped, (4) added
    (t >= t_f, f = n rho^2 / c); rho None: no floor."""
    pairs = _pairs(kind, n)
    f = 0.0 if rho is None else n * rho ** 2 / (1 if kind == "l2" else n)
    if clamp:
        return max((a + b) / 2 for a, b in pairs) / max(math.sqrt(f), eps)
    t_f = f / (f + eps)

    def value(a, b):
        t = max(t_f, 2 * (b - 2 * a) / (3 * (b - a)) if b > 2 * a else 0.0)
        return math.sqrt(1 - t) * (a + (b - a) / 2 * t)
    return max(value(a, b) for a, b in pairs) / math.sqrt(eps)


def _centred(x: torch.Tensor, kind: str) -> torch.Tensor:
    return x - x.mean(-1, keepdim=True) if kind == "layer" else x


@pytest.mark.parametrize("kind, clamp", NORM_KINDS)
@pytest.mark.parametrize("n, rho", [(8, 0.3), (8, 2.0), (3, 1.0)])
def test_a_normalisers_rms_constant_under_a_floor_is_attained_on_the_floor_sphere(kind, clamp, n, rho):
    """The floor-branch RMS constant is sqrt(c / n) / rho (min the global one) and at least d(f), f = n rho^2 / c;
    two points on the floor sphere attain d(f) = 1/sqrt(f + eps) (1/max(sqrt f, eps) clamped)."""
    eps = 0.1
    model, op, run = _norm_case(kind, clamp, n, eps)
    (constant,) = _constants(model, op, ("rms",), rho).values()
    f = n * rho ** 2 / (1 if kind == "l2" else n)
    exact = 1 / max(math.sqrt(f), eps) if clamp else 1 / math.sqrt(f + eps)
    # the floor premise is a monomial symbol r = 1 / rho, which cannot read 1 / sqrt(f + eps): the rule drops eps,
    # exceeding d(f) by at most sqrt(1 + eps / f) when added (exact when clamped)
    root = math.sqrt(1 / n if kind == "l2" else 1) / rho
    assert constant == pytest.approx(min(1 / eps if clamp else 1 / math.sqrt(eps), root), rel=1e-12)
    assert constant >= exact * (1 - 1e-12)
    gen = torch.Generator().manual_seed(0)

    def on_sphere():
        u = _centred(torch.randn(64, 1, n, generator=gen, dtype=torch.float64), kind)
        return u * rho / u.pow(2).mean(-1, keepdim=True).sqrt()
    x0, x1 = on_sphere(), on_sphere()
    attained = (run([x0]) - run([x1])).pow(2).mean(-1).sqrt() / (x0 - x1).pow(2).mean(-1).sqrt()
    assert attained.min().item() == pytest.approx(exact, rel=1e-9) == pytest.approx(attained.max().item(), rel=1e-9)


@pytest.mark.parametrize("n", [3, 8])
@pytest.mark.parametrize("kind, clamp", NORM_KINDS)
@pytest.mark.parametrize("rho", [None, 1.0])
def test_a_normalisers_max_and_l1_constants_are_its_largest_jacobian_row_sum(kind, clamp, n, rho):
    """The normaliser rule's max -> max and l1 -> l1 constant K (P489 (3), (4); one norm per group of n, eps 0.1): at
    least the largest absolute Jacobian row (column) sum a gradient ascent over the input finds, and within 1% of it
    (no kind builds a centred clamped norm). With a floor rho on the numerator's group RMS the ascent keeps ||u||_2 >=
    rho sqrt(n), where the supremum sits on the boundary."""
    model, op, run = _norm_case(kind, clamp, n, 0.1)
    constants = _constants(model, op, ("max", "l1"), rho)
    exact = _floor_supremum(kind, clamp, n, 0.1, rho)

    def jacobian(v):
        return torch.autograd.functional.jacobian(lambda u: run(u.view(1, 1, n)).view(n), v, create_graph=True,
                                                  vectorize=True)

    def sums(x):
        j = jacobian(x).abs()
        return {"max": j.sum(1).max(), "l1": j.sum(0).max()}
    largest = {k: 0.0 for k in constants}
    if rho is None:
        largest = {k: v.item() for k, v in sums(torch.zeros(n, dtype=torch.float64)).items()}
    # an ascent over the direction and the log radius above the clamp's kink (inside it the map is linear: the zero's)
    # or the floor's sphere
    lowest = 0.1 if clamp else 0.0
    lowest = max(lowest, 0.0 if rho is None else rho * math.sqrt(n))
    gen = torch.Generator().manual_seed(0)
    for scale in (0.01, 0.3, 3.0) * 2:
        d = torch.randn(n, generator=gen, dtype=torch.float64).requires_grad_()
        radius = torch.tensor(math.log(scale), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([d, radius], lr=0.1)
        for _ in range(150):
            direction = _centred(d, kind)
            found = sums((lowest + radius.exp()) * direction / direction.norm())
            largest = {k: max(largest[k], v.item()) for k, v in found.items()}
            opt.zero_grad()
            (-found["max"]).backward()
            opt.step()
    assert all(0.99 * exact <= largest[k] <= exact * TOL for k in largest), (largest, exact)
    # sound; the shipped K under a floor is a max (A + B) / 2 with a = sqrt(c / n) / rho (a monomial in the floor
    # symbol), dropping the added form's eps in a and (4)'s t: looser than the supremum, exact for a clamped norm
    assert all(constants[k] >= exact * (1 - 1e-12) for k in constants)
    a = 1 / (0.1 if clamp else math.sqrt(0.1))
    if rho is not None:
        a = min(a, math.sqrt(1 / n if kind == "l2" else 1) / rho)
    closed = a * max((p + q) / 2 for p, q in _pairs(kind, n))
    if not clamp:
        closed = min(closed, _floor_supremum(kind, clamp, n, 0.1, None))
    assert all(constants[k] == pytest.approx(closed, rel=1e-12) for k in constants)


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
    graph.loss(graph.linear(graph.input("x", graph.dim("in"), encoding="dense"), graph.dim("out", width=1), "W"),
               CROSS_ENTROPY)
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
            assert f"{name}: {statement.line}" in assumed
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
                dataclasses.replace(residual, formula=lambda exponent: 1))
    ((_, rows),) = G.exponents(certificate, scales).outputs.items()
    assert rows["input:x"]["depth"] == G.power(1)
    algebra = lipschitz_claims.GROWTH_ALGEBRA
    patch_claim(monkeypatch, lipschitz_claims, "GROWTH_ALGEBRA",
                dataclasses.replace(algebra, formula=lambda kind, es: 2 * algebra.formula(kind, es)))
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
        g.loss(inner, CROSS_ENTROPY)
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
    q.layout = k.layout = ("batch", g.counts.seq, head_dim, heads)
    assert L.spread_ratio(scores.producer, [value, value], None) == pytest.approx(math.sqrt(3))
    q.layout = ("batch", g.counts.seq, head_dim, g.dim("other"))
    with pytest.raises(ValueError, match="does not name its dims"):
        L.spread_ratio(scores.producer, [value, value], None)


def test_the_blocks_product_by_its_constant_part():
    """One block's factor c + R along depth: c = 1 with R ~ 1/L stays Theta(1) and R ~ L^(-1/2) grows faster than
    every power; c > 1 grows faster; c < 1, c = 0 (no identity path) and an undetermined Theta(1) constant (a weight
    norm) are open; c is compared with 1 exactly; along an axis that does not grow the stack the product is the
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
    # constant parts are the exact sums of the floats: 1/49 * 49 is 1 - 2^-53, so it contracts; 0.25 + 0.25 + 0.5
    # (kept apart by their growth in width) is exactly 1
    assert "contract" in product(49.0 * L.least(1 / 49, L.const(5.0, Mono.of(width=1))) + per_block).why
    assert product(0.25 + L.const(0.25, Mono.of(width=1)) + L.const(0.5, Mono.of(width=2)) + per_block) == G.power(0)
    assert product(1 + L.symbol("v"), WIDTH) == G.power(4)


def _growth_exponents(certificate, d, ray, typical):
    result = G.exponents(certificate, G.weight_scales(certificate, d, steps=False), typical, {"ray": ray})
    ((_, derived),) = result.outputs.items()
    return {label: per["ray"] for label, per in derived.items()}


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


GROWING = [pytest.param("mlp", lambda: models.mlp(depth=3, act="tanh"), None, WIDTH, (8, 16, 32, 64, 128), False,
                        id="mlp"),
           *(pytest.param(*case, id=case[0]) for case in (
               ("gpt", models.gpt, HEADS, WIDTH, (8, 16, 32, 64, 128), False),
               ("gpt_typical", models.gpt, HEADS, WIDTH, (8, 16, 32, 64, 128), True),
               ("prenorm_stack", models.prenorm_mlp_stack, None, DEPTH, (8, 16, 32, 64, 128), False)))]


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


# ----- composed certificates ----------------------------------------------------------------------------------------

COMPOSED = [("mlp", lambda: models.mlp(depth=3, act="tanh"), None),
            ("prenorm_stack", models.prenorm_mlp_stack, None), ("gpt", models.gpt, HEADS)]


def _larger(a: dict, b: dict) -> dict:
    return a | {k: max(v, a.get(k, v)) for k, v in b.items()}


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
            moved_norms = {s: of(op).weight_norm(op, model.used_parameter(op, layer).detach().double(), model.ctx)
                           for s, (_, op, layer) in uses.items() if s in norms} | _larger(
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
