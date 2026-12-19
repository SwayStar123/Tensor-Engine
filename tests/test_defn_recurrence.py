"""Rec equation and certificate boundaries through Graph.define."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import ADAM, DerivationError, Graph, Mono, core, derive_for, parameterize
from tensor_engine.claims.transition import CROSS_TERM
from tensor_engine.defn import term as t
from tensor_engine.defn.run import interpret
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of


def _scan(g, h, case, variant):
    if case == "prefix":
        arg = t.Input((t.B, t.P, *t.features(h.dims)), 0)
        rec = t.recurrence((arg,), (t.B, *arg.labels[2:]), arg.labels, Mono(),
                           lambda s, x: (t.co("add", s, x), t.co("add", x, s)), "cumsum")
        return rec, [h], lambda: g.scan(h, "probe", "sum", 1)
    d, = h.dims
    heads, values = g.dim("heads", base_size=2), g.dim("values", base_size=3)
    q, k = (g.norm(g.linear(h, (heads, d), z), "unit_" + z, kind="l2", gain=False, over=(d,)) for z in ("a", "b"))
    v = g.linear(h, (heads, values), "c")
    erase = case != "diagonal"
    beta = decay = None
    if case != "plain":
        beta = g.linear(h, (heads,), "strength")
        decay = g.linear(h, (heads, d), "gate")
        if variant != "inline":
            beta = g.act(beta, "sigmoid", "write")
            decay = g.act(decay, "bounded_decay", "fade")
        if variant == "expanding":
            beta = g.scale(beta, Mono(), "four", base_factor=4)
    xs = [a for a in (q, k, v, beta, decay) if a is not None]
    args = tuple(t.Input((t.B, t.P, *t.features(a.dims)), i) for i, a in enumerate(xs))

    def step(state, a, b, c, *gates):
        w = b
        if gates:
            strength, diagonal = gates
            if variant == "inline":
                strength = t.co("sigmoid", strength)
                diagonal = t.co("bounded_decay", diagonal)
            state = t.co("mul", state, diagonal) if variant == "products" else t.co("mul", diagonal, state)
            w = t.co("mul", b, strength) if variant == "products" else t.co("mul", strength, b)
        if erase:
            dot = t.ein(c.labels, state, b) if variant == "dots" else t.ein(c.labels, b, state)
            state = t.co("sub", state, t.co("mul", w, dot))
        write = t.co("mul", a if variant == "untied" else w, c)
        y = t.co("add", t.co("mul", c, w), state) if variant == "sum" else t.co("add", state, write)
        read = state if variant == "before" else y
        return y, t.ein(c.labels, read, a) if variant == "dots" else t.ein(c.labels, a, read)

    rec = t.recurrence(args, (t.B, *args[0].labels[2:], args[2].labels[-1]), args[2].labels, Mono(), step, "state")
    if variant == "ports":
        rec = replace(rec, args=rec.args[::-1], at=rec.at[::-1])
    return rec, xs, lambda: g.delta_rule(q, k, v, decay, beta, "probe", erase=erase)


def _coefficients(case, variant=None):
    g = Graph()
    d = g.dim("d", width=1, base_size=4)
    h = g.linear(g.input("x", g.dim("in", base_size=3), encoding="dense"), d, "lift")
    rec, xs, reference = _scan(g, h, case, variant)
    if variant is None:
        out = reference()
    else:
        start = len(g.ops)
        out = g.define(t.Defn(rec), xs, "probe")
        ctx = SimpleNamespace(dtype=torch.float64)
        rng = torch.Generator().manual_seed(7)
        data = [torch.randn(2, 3, *(a.base_size for a in x.dims), dtype=ctx.dtype, generator=rng, requires_grad=True)
                for x in xs]
        want = interpret(t.Defn(rec), None, data, None, ctx)
        env = dict(zip(xs, data))
        for op in g.ops[start:]:
            env[op.output] = of(op).run(op, [env[a] for a in op.inputs], None, ctx)
        got = env[out]
        torch.testing.assert_close(got, want)
        seed = torch.randn(got.shape, generator=rng, dtype=ctx.dtype)
        for actual, expected in zip(torch.autograd.grad(got, data, seed), torch.autograd.grad(want, data, seed), strict=True):
            torch.testing.assert_close(actual, expected)
    g.loss(g.linear(out, g.dim("out", base_size=4), "read"), CROSS_ENTROPY)
    result = derive_for(g, ADAM)
    assert not result.issues and not result.unsound and not result.unsettled
    rules = parameterize(result, ADAM)
    assert set(rules) == set(g.params) and all(not r.refused for r in rules.values())
    return {n: (r.init_std, r.multiplier, r.lr) for n, r in rules.items()}


@pytest.mark.parametrize("case,variant", [("prefix", "sum"), ("plain", "dots"), ("diagonal", "products"),
                                         ("gated", "products"), ("gated", "sum"), ("gated", "ports"),
                                         ("gated", "inline")])
def test_unroll_matches_the_registered_coefficients_and_vjp(case, variant):
    assert _coefficients(case, variant) == _coefficients(case)


def test_transition_is_not_a_write_or_read_certificate(monkeypatch):
    with pytest.raises(DerivationError, match="non-expansive"):
        _coefficients("gated", "expanding")
    for fault in ("untied", "before"):
        with pytest.raises(DerivationError, match="write and read"):
            _coefficients("gated", fault)
    monkeypatch.setattr(core, "_LIB", None)
    for case in ("prefix", "gated"):
        with pytest.raises(DerivationError, match="transition"):
            _coefficients(case, "sum")


def test_a_growing_incoherent_memory_needs_the_actual_cross_term():
    from tests.test_recurrence import _sequence_graph
    for independent in (False, True):
        g = _sequence_graph(None, False, decay=False, own_inputs=independent)
        d = derive_for(g, ADAM)
        assert (CROSS_TERM in d.stated) == independent
        assert d.forward["o"] - d.forward["W_v"] == Mono.of(seq="1/2" if independent else 1)


def test_gate_lifting_does_not_drop_unbound_or_unused_inputs():
    g = Graph()
    d = g.dim("d", width=1, base_size=4)
    h = g.input("x", d, encoding="dense")
    rec, xs, _ = _scan(g, h, "gated", "inline")
    extra = t.Input(rec.args[0].labels, len(xs))
    unused = replace(rec, args=(*rec.args, extra), at=(*rec.at, t.Slot(rec.at[0].labels)))
    with pytest.raises(DerivationError, match="write and read"):
        g.define(t.Defn(unused), xs, "probe")
    assert "probe" not in g.tensors


def test_decay_pullback_must_match_the_broadcast_axes():
    g = Graph()
    d = g.dim("d", width=1, base_size=4)
    _, _, reference = _scan(g, g.input("x", d, encoding="dense"), "gated", None)
    op = reference().producer
    assert of(op)._rules(op) is of(op).rule_set
    op.attrs["per"] = "head"
    with pytest.raises(DerivationError, match="actual labelled arguments"):
        of(op)._rules(op)


def test_erasure_alone_does_not_certify_a_short_horizon():
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d", width=1, base_size=4)
    h = g.input("x", d, encoding="dense")
    rec, xs, _ = _scan(g, h, "gated", "products")
    # Same unit-ball erasure in both runs. Sigmoid has no uniform gap below one.
    gate = g.act(g.tensors["gate"], "sigmoid", "slow")
    with pytest.raises(DerivationError, match="certified horizon"):
        g.define(t.Defn(rec), [*xs[:-1], gate], "probe")
    assert "probe" not in g.tensors
    out = g.define(t.Defn(rec), xs, "probe")
    assert of(out.producer).defn(out.producer).out.memory == Mono()
