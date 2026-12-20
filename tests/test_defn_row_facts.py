"""Valued Defn boundary: real row certificates vs the executed values and torch pullbacks."""
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import Graph, core
from tensor_engine.defn import term as t
from tensor_engine.defn.run import interpret

DT = torch.float64
CTX = SimpleNamespace(dtype=DT)
FIXED = core.Shift("invariant")
UNKNOWN = core.Shift("unknown")


def inputs():
    g = Graph()
    m, d = g.dim("m", base_size=2), g.dim("d", base_size=3)
    x = g.input("x", (m, d), encoding="dense")
    op = g.gain(x, "w", (d,)).producer
    arg = t.Input((t.B, *t.features(x.dims)), 0)
    z = torch.tensor([[[0.2, -1.5, 0.6], [1.1, 0.3, -0.5]],
                      [[0.9, 0.7, -1.2], [0.2, -2.0, 0.8]]], dtype=DT, requires_grad=True)
    return op, arg, z


def ratio(a, axes):
    return t.co("div", a, t.red("sum", axes, a))


@pytest.mark.parametrize("variant", ["plain", "max", "mean", "temperature", "bias", "two", "log", "cap", "sink"])
def test_row_characters_and_simplex_follow_the_executed_term(variant):
    op, x, z = inputs()
    axes = x.labels[1:] if variant == "two" else x.labels[-1:]
    dims = tuple(x.labels.index(lab) for lab in axes)
    w = torch.tensor([-0.8, 0.7, 1.4], dtype=DT)
    a = x
    if variant == "mean":
        a = t.co("sub", x, t.red("mean", axes, x))
    if variant == "temperature":
        a = t.co("div", x, t.Const((), 2))
    if variant == "bias":
        a = t.co("add", x, t.Param(axes))
    if variant == "cap":
        a = t.co("tanh", x)
    numerator = t.co("exp", a)
    out = ratio(numerator, axes)
    if variant == "log":
        out = t.co("sub", a, t.co("log", t.red("sum", axes, numerator)))
    if variant in ("max", "sink"):
        out = t.softmax(x, axes[0], sink=t.Const((), 0.5) if variant == "sink" else None)
        numerator = out.args[0]
    defn = t.Defn(out)
    facts = core.row_facts(op, defn, 0, axes)
    y = interpret(defn, op, [z], w, CTX)
    moved = z - z.amax(dims, keepdim=True).detach()
    other = interpret(defn, op, [moved], w, CTX)
    seed = torch.arange(y.numel(), dtype=DT).reshape_as(y)
    grad, = torch.autograd.grad(y, z, seed)
    if variant in ("cap", "sink"):
        assert facts[out].value == facts[out].held == UNKNOWN
        assert not torch.allclose(y, other)
        assert not torch.allclose(grad.sum(dims), torch.zeros_like(y.sum(dims)))
    else:
        assert facts[out].value == facts[out].held == FIXED
        torch.testing.assert_close(y, other)
        torch.testing.assert_close(grad.sum(dims), torch.zeros_like(y.sum(dims)))
    if variant in ("log", "sink"):
        assert not facts[out].simplex
        if variant == "log":
            assert facts[out.args[1]].value == core.Shift("shifted", 1)
            torch.testing.assert_close(y, z.log_softmax(-1))
        else:
            assert (y.sum(dims) < 1).all()
    else:
        assert facts[out].simplex == axes
        assert ((y > 0) & (y <= 1)).all()
        torch.testing.assert_close(y.sum(dims), torch.ones_like(y.sum(dims)))
    if variant == "max":
        assert facts[numerator].hi == (1, False)
        assert facts[numerator].value == FIXED
        assert facts[numerator].held == core.Shift("scaled", 1)
    if variant == "mean":
        assert facts[numerator].value == FIXED and facts[numerator].hi is None
    if variant == "temperature":
        assert facts[numerator].value == core.Shift("scaled", Fraction(1, 2))
    if variant == "cap":
        assert (facts[a].lo, facts[a].hi) == ((-1, True), (1, True))


def test_only_shifts_constant_over_the_summed_labels_cancel():
    op, x, z = inputs()
    axes = x.labels[-1:]
    scale = t.Const((), 0.5)
    logits = t.co("mul", scale, x)
    a = t.co("mul", t.co("sigmoid", t.Param(axes)), t.co("exp", logits))
    out = ratio(a, x.labels[1:])
    defn = t.Defn(out)
    facts = core.row_facts(op, defn, 0, axes)
    assert facts[a].value == core.Shift("scaled", Fraction(1, 2))
    assert facts[out].value == UNKNOWN and facts[out].simplex == x.labels[1:]
    assert core.row_facts(op, defn, 0, x.labels[1:])[out].value == FIXED
    w = torch.tensor([0.3, -0.5, 0.7], dtype=DT)
    y = interpret(defn, op, [z], w, CTX)
    assert not torch.allclose(y, interpret(defn, op, [z - z.amax(-1, keepdim=True)], w, CTX))
    torch.testing.assert_close(y, interpret(defn, op, [z - z.amax((1, 2), keepdim=True)], w, CTX))


def test_stopping_an_input_can_break_only_the_backward():
    op, x, z = inputs()
    out = t.co("sub", x, t.Stop(x))
    defn = t.Defn(out)
    fact = core.row_facts(op, defn, 0, x.labels[-1:])[out]
    assert fact.value == FIXED and fact.held == core.Shift("shifted", 1)
    y = interpret(defn, op, [z], None, CTX)
    assert (y == 0).all()
    grad, = torch.autograd.grad(y.sum(), z)
    assert (grad == 1).all()


def test_ranges_and_a_non_exponential_simplex():
    op, x, z = inputs()
    axes = x.labels[-1:]
    a = t.co("sigmoid", x)
    b = t.co("add", t.Const((), 1), a)
    weighted = t.co("mul", t.Const((), -2), b)
    total = t.red("sum", axes, weighted)
    dot = t.ein(x.labels[:-1], a, b)
    score = t.co("div", b, t.co("sub", dot, total))
    out = ratio(score, axes)
    defn = t.Defn(out)
    facts = core.row_facts(op, defn)
    assert (facts[a].lo, facts[a].hi) == ((0, True), (1, True))
    assert facts[total].lo[0] == -12 and facts[total].hi[0] == -6
    assert facts[dot].lo[0] == 0 and facts[dot].hi[0] == 6
    assert facts[score].lo[0] == Fraction(1, 18) and facts[score].hi[0] == Fraction(1, 3)
    assert facts[out].simplex == axes
    y = interpret(defn, op, [z], None, CTX)
    torch.testing.assert_close(y.sum(-1), torch.ones_like(z[..., 0]))
    bad = ratio(t.co("div", b, x), axes)
    assert not core.row_facts(op, t.Defn(bad))[bad].simplex


def test_row_facts_refuse_ineligible_max_and_absent_core(monkeypatch):
    op, x, _ = inputs()
    axes = x.labels[-1:]
    mx = t.red("max", axes, x, first=t.Const(x.labels, True))
    assert not core.row_facts(op, t.Defn(t.co("sub", x, mx)), 0, axes)
    defn = t.Defn(t.softmax(x, axes[0]))
    monkeypatch.setattr(core, "_LIB", None)
    assert core.row_facts(op, defn, 0, axes) == {}
    assert core.row_facts(op, defn) == {}


def test_shared_squaring_widens_before_the_endpoint_needs_billions_of_bits():
    op, x, z = inputs()
    a = t.co("mul", t.Const((), 2), t.co("sigmoid", x))
    for _ in range(32):
        a = t.co("mul", a, a)
    axes = x.labels[-1:]
    out = ratio(a, axes)
    defn = t.Defn(out)
    facts = core.row_facts(op, defn, 0, axes)
    assert facts[a].lo == (0, True) and facts[a].hi is None
    assert facts[out].simplex == axes
    y = interpret(defn, op, [torch.zeros_like(z)], None, CTX)
    torch.testing.assert_close(y, torch.ones_like(z) / z.shape[-1])
