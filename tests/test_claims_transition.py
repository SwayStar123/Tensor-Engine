"""Boundary checks: valued Rec wire, producer contracts, and the two upper MS readings."""
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import Graph, Mono, claims, core
from tensor_engine.claims.core import Bounds
from tensor_engine.defn import term as t
from tensor_engine.defn.run import interpret
from tensor_engine.graph import Op, Tensor
from tensor_engine.primitives import of


def test_upper_powers_keep_the_energy_obligation():
    w, length = Mono.of(width=-1), Mono.of(tokens=1)
    memory = claims.TRANSITION_MEMORY
    assert memory.bounds == Bounds.UPPER
    assert memory.exponent(write=w, length=length) == [w + 2 * length, w + length]
    assert claims.transition.CROSS_TERM in claims.TRANSITION_ENERGY.rests
    assert claims.transition.TIED_DIRECTION in claims.TIED_WRITE.rests


def test_producer_contracts_and_no_core(monkeypatch):
    g = Graph()
    h, k, v = map(g.dim, ("h", "k", "v"))
    key = g.norm(g.input("raw", (h, k)), "unit", gain=False, over=(k,), kind="l2")
    q, value = g.input("probe", (h, k)), g.input("value", (h, v))
    strength = g.act(g.input("strength", (h,)), "sigmoid", "gate")
    decay = g.act(g.input("fade", (h, k)), "bounded_decay", "decay")
    op = g.delta_rule(q, key, value, decay, strength, "state", erase=True).producer
    definition = of(op).defn(op)
    assert core.transition_radius(op, definition) == 1
    monkeypatch.setattr(core, "_LIB", None)
    assert core.transition_radius(op, definition) is None


def scan(step, *shapes):
    g = Graph()
    d, p = t.features((g.dim("rows"), g.dim("columns")))
    args = tuple(t.Input((t.B, t.P, *((d, p)[i] for i in shape)), j) for j, shape in enumerate(shapes))
    inputs = tuple(Tensor(str(i), tuple(l.dim for l in arg.labels[2:])) for i, arg in enumerate(args))
    state = (t.B, d, p)

    def update(s, *xs):
        y = step(d, s, *xs)
        return y, y

    rec = t.recurrence(args, state, (t.B, t.P, d, p), Mono.of(tokens=1), update, "test")
    return Op("test", inputs, Tensor("result", (d.dim, p.dim))), t.Defn(rec)


def run(op, definition, *xs):
    return interpret(definition, op, list(xs), None, SimpleNamespace(dtype=torch.float64))


def data(*sizes):
    return torch.linspace(-1., 2., 2 * 4 * sizes[0] * sizes[1], dtype=torch.float64).reshape(2, 4, *sizes)


@pytest.mark.parametrize("gated,reverse,beta", [(False, False, 1), (True, False, 1),
                                               (True, True, 1), (False, True, 2), (False, False, 4)])
def test_delta_fibre(gated, reverse, beta):
    def step(axis, s, x, value):
        def mul(a, b):
            return t.co("mul", b, a) if reverse else t.co("mul", a, b)

        square = mul(x, x) if reverse else t.co("sq", x)
        norm = t.co("add", t.red("sum", (axis,), square), t.Const((), 0.125))
        k = mul(x, t.co("rsqrt", norm))
        z = mul(t.co("sigmoid", x), s) if gated else s
        write = mul(t.Const((), beta), k)
        dot = t.ein(value.labels, *((z, k) if reverse else (k, z)))
        carry = t.co("sub", z, mul(write, dot))
        return t.co("add", carry, mul(write, value))

    op, definition = scan(step, (0,), (1,))
    x, value = data(3, 2).unbind(-1)[0], data(2, 2).unbind(-1)[1]
    result = run(op, definition, x, value)
    state = result.new_zeros(2, 3, 2)
    for j in range(4):
        k = x[:, j] / (x[:, j].square().sum(-1, keepdim=True) + .125).sqrt()
        z = x[:, j].sigmoid().unsqueeze(-1) * state if gated else state
        state = z + beta * k.unsqueeze(-1) * (value[:, j] - (k.unsqueeze(-1) * z).sum(1)).unsqueeze(1)
        torch.testing.assert_close(result[:, j], state)
    assert core.transition_radius(op, definition) == (None if beta == 4 else 1)


def test_diagonal_decay_and_cumulative_sum():
    x = data(3, 2)
    op, definition = scan(lambda _, s, u: t.co("add", u, s), (0, 1))
    assert core.transition_radius(op, definition) == 1
    torch.testing.assert_close(run(op, definition, x), x.cumsum(1))

    def step(_, s, u):
        z = t.co("mul", t.co("tanh", u), s)
        z = t.co("mul", t.Const((), -.25), t.co("mul", z, t.Const((), .5)))
        return t.co("add", u, z)

    op, definition = scan(step, (0, 1))
    assert core.transition_radius(op, definition) == Fraction(1, 8)
    state = torch.zeros_like(x[:, 0])
    result = run(op, definition, x)
    for u, y in zip(x.unbind(1), result.unbind(1), strict=True):
        state = u - u.tanh() * state / 8
        torch.testing.assert_close(y, state)


def test_unbounded_diagonal_and_state_dependent_gate_refuse():
    for step in (lambda _, s, u: t.co("mul", s, u),
                 lambda _, s, u: t.co("mul", s, t.co("sigmoid", t.co("add", s, u)))):
        assert core.transition_radius(*scan(step, (0, 1))) is None


def test_mixed_permutation_and_fibre_selection():
    def step(axis, s, u, z):
        gate = t.co("sigmoid", z)
        other = t.co("sub", t.Const((), 1), gate)
        rolled = t.move(s.labels, t.Mod(axis, axis, shift=1), s)
        blend = t.co("add", t.co("mul", gate, rolled), t.co("mul", t.co("neg", s), other))
        selected = t.co("where", z, blend, t.co("mul", s, t.Const((), .5)))
        return t.co("add", u, selected)

    op, definition = scan(step, (0, 1), (1,))
    assert core.transition_radius(op, definition) == 1
    x = data(3, 2)
    mask = torch.tensor([0., 1.], dtype=x.dtype).expand(2, 4, 2)
    result = run(op, definition, x, mask)
    state = torch.zeros_like(x[:, 0])
    for u, y in zip(x.unbind(1), result.unbind(1), strict=True):
        z = mask[:, 0, None]
        blend = state.roll(1, 1) * z.sigmoid() - state * (1 - z.sigmoid())
        state = u + torch.where(z.bool(), blend, state / 2)
        torch.testing.assert_close(y, state)
