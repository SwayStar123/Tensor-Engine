"""Rec equation and certificate boundaries through Graph.define."""
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import ADAM, DerivationError, Graph, Mono, core, derive_for, parameterize
from tensor_engine.claims.transition import CROSS_TERM
from tensor_engine.defn import term as t
from tensor_engine.defn.run import interpret
from tensor_engine.graph import Op, Tensor
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of


def _scan(g, h, case, variant):
    if case in ("prefix", "tanh", "relu", "sigmoid"):
        arg = t.Input((t.B, t.P, *t.features(h.dims)), 0)

        def step(s, x):
            u = x if case == "prefix" else t.co(case, x)
            return t.co("add", s, u), t.co("add", u, s) if variant == "sum" else t.co("add", s, u)

        def reference():
            u = h if case == "prefix" else g.act(h, case, "write")
            return g.scan(u, "probe", "sum", 1)

        rec = t.recurrence((arg,), (t.B, *arg.labels[2:]), arg.labels, Mono(), step, "cumsum")
        return rec, [h], reference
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
        if variant in ("expanding", "negative"):
            beta = g.scale(beta, Mono(), "scale", base_factor=4 if variant == "expanding" else -1)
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
            if variant == "inner_reduce":
                dot = t.red("sum", b.labels[-1:], t.co("mul", state, b))
            state = t.co("sub", state, t.co("mul", w, dot))
        write = t.co("mul", a if variant == "untied" else w, c)
        y = t.co("add", t.co("mul", c, w), state) if variant == "sum" else t.co("add", state, write)
        read = state if variant == "before" else y
        if variant == "reduce":
            return y, t.red("sum", a.labels[-1:], t.co("mul", a, read))
        return y, t.ein(c.labels, read, a) if variant == "dots" else t.ein(c.labels, a, read)

    rec = t.recurrence(args, (t.B, *args[0].labels[2:], args[2].labels[-1]), args[2].labels, Mono(), step, "state")
    if variant == "ports":
        rec = replace(rec, args=rec.args[::-1], at=rec.at[::-1])
    return rec, xs, lambda: g.delta_rule(q, k, v, decay, beta, "probe", erase=erase)


def _coefficients(case, variant=None):
    from tensor_engine.parameterization import PRODUCT_COEFFICIENTS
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

        def sample(x):
            z = torch.randn(2, 3, *(a.base_size for a in x.dims), dtype=ctx.dtype, generator=rng)
            # Feed the registered kernel actual bounded producer outputs, not arbitrary gate values.
            if x.producer is not None and of(x.producer).value_bounds(x.producer) is not None:
                z = of(x.producer).run(x.producer, [z], None, ctx)
            return z.requires_grad_()

        data = [sample(x) for x in xs]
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
    return result.forward[out.name], {n: tuple(getattr(r, field) for field in PRODUCT_COEFFICIENTS)
                                      for n, r in rules.items()}


@pytest.mark.parametrize("case,variant", [("prefix", "sum"), ("plain", "dots"), ("plain", "reduce"),
                                         ("plain", "inner_reduce"), ("diagonal", "products"),
                                         ("gated", "products"), ("gated", "sum"), ("gated", "ports"),
                                         ("gated", "inline")])
def test_unroll_matches_the_registered_coefficients_and_vjp(case, variant):
    assert _coefficients(case, variant) == _coefficients(case)


@pytest.mark.parametrize("case", ["prefix", "tanh", "relu", "sigmoid"])
def test_cumsum_mixer_and_pointwise_writes(case):
    assert _coefficients(case, "direct") == _coefficients(case)


@pytest.mark.parametrize("learned", [False, True])
def test_leaky_integrator_and_learned_ema_need_more_than_a_radius(learned):
    g = Graph()
    d = g.dim("d", width=1, base_size=4)
    h = g.input("x", d, encoding="dense")
    xs = (h, g.linear(h, d, "gate")) if learned else (h,)
    labels = (t.B, t.P, t.feature(d))
    args = tuple(t.Input(labels, i) for i in range(len(xs)))

    def step(s, x, *gates):
        a = t.co("sigmoid", gates[0]) if learned else t.Const((), .9)
        u = t.co("mul", t.co("sub", t.Const((), 1), a), x) if learned else x
        y = t.co("add", t.co("mul", a, s), u)
        return y, y

    rec = t.recurrence(args, (t.B, labels[-1]), labels, Mono(), step, "integrator")
    op = Op("", xs, Tensor("", (d,)))
    assert core.transition_radius(op, t.Defn(rec)) == (1 if learned else Fraction(.9))
    # A norm cap alone gives neither a readout moment nor maximal-update coefficients.
    with pytest.raises(DerivationError, match="write and read law"):
        g.define(t.Defn(rec), xs, "probe")
    assert "probe" not in g.tensors


def test_transition_is_not_a_write_or_read_certificate(monkeypatch):
    for fault in ("expanding", "negative"):
        with pytest.raises(DerivationError, match="non-expansive"):
            _coefficients("gated", fault)
    for fault in ("untied", "before"):
        with pytest.raises(DerivationError, match="write and read"):
            _coefficients("gated", fault)
    monkeypatch.setattr(core, "_LIB", None)
    for case in ("prefix", "gated"):
        with pytest.raises(DerivationError, match="transition"):
            _coefficients(case, "sum")


def test_a_growing_incoherent_memory_needs_the_actual_cross_term():
    from tests.test_recurrence import _sequence_graph
    from tensor_engine.claims import DELTA_RULE_READOUT_MOMENT
    for independent in (False, True):
        g = _sequence_graph(None, False, decay=False, own_inputs=independent)
        d = derive_for(g, ADAM)
        assert (CROSS_TERM in d.stated) == independent
        aligned, centred = DELTA_RULE_READOUT_MOMENT.exponent(size=g.counts.seq, weight=Mono(), value=Mono())
        assert d.forward["o"] - d.forward["W_v"] == (centred if independent else aligned)


@pytest.mark.parametrize("scale", [None, Mono.of(width=1)])
def test_prefix_needs_the_executed_position_extent(scale):
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    x.layout = ("batch", ("input", "x", 1), d)
    g.counts.position_extents["x", 1] = (3, scale)
    rec, _, _ = _scan(g, x, "prefix", "direct")
    for n in (3, 6):
        xs = torch.ones(1, n, 2)
        y = interpret(t.Defn(rec), None, [xs], None, SimpleNamespace(dtype=xs.dtype))
        torch.testing.assert_close(y[:, -1], n * xs[:, -1])
    with pytest.raises(DerivationError, match="position extent"):
        g.define(t.Defn(rec), [x], "probe")
    assert "probe" not in g.tensors


def test_a_gap_cannot_hide_mismatched_position_scales():
    g = Graph()
    d = g.dim("d", width=1, base_size=4)
    rec, xs, _ = _scan(g, g.input("x", d, encoding="dense"), "gated", "products")
    key = g.tensors["unit_b"]
    key.layout = ("batch", ("input", "source", 1), *key.dims)
    g.counts.position_extents["source", 1] = (3, Mono.of(width=1))
    with pytest.raises(DerivationError, match="position extent"):
        g.define(t.Defn(rec), xs, "probe")
    assert "probe" not in g.tensors


def test_a_prefix_needs_the_layout_its_kernel_scans():
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    x.placement, x.layout = x.layout, None
    g.counts.position_extents["source", 1] = (3, Mono())
    rec, _, _ = _scan(g, x, "prefix", "direct")
    with pytest.raises(DerivationError, match="physical layout"):
        g.define(t.Defn(rec), [x], "probe")


def test_placement_only_still_checks_the_actual_trace_length():
    g = Graph()
    d = g.dim("d")
    args = [g.input(s, d, encoding="dense") for s in "qkv"]
    for x in args:
        x.placement, x.layout = x.layout, None
    g.counts.position_extents["source", 1] = (3, Mono())
    op = g.delta_rule(*args, None, None, "scan", erase=False).producer
    ctx = SimpleNamespace(dtype=torch.float32)
    assert of(op)._rules(op) is of(op).rule_set
    assert of(op).run(op, [torch.ones(1, 3, 2)] * 3, None, ctx).shape == (1, 3, 2)
    with pytest.raises(DerivationError, match="position extent"):
        of(op).run(op, [torch.ones(1, 6, 2)] * 3, None, ctx)


def test_unencoded_equation_refuses_without_mutating_the_graph():
    g = Graph()
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    arg = t.Input((t.B, t.P, t.feature(d)), 0)

    def update(state, u):
        y = t.co("equal", state, u)
        return y, y

    rec = t.recurrence((arg,), (t.B, arg.labels[-1]), arg.labels, Mono(), update, "equal")
    with pytest.raises(DerivationError, match="write and read"):
        g.define(t.Defn(rec), [x], "probe")
    assert "probe" not in g.tensors and not g.ops


def test_a_real_unit_ball_without_a_kernel_rounding_law_is_not_an_executed_bound(monkeypatch):
    from tensor_engine.assumptions import CONTRACTION_PREMISE
    g = Graph()
    d = g.dim("d")
    q, raw, v = [g.input(s, d, encoding="dense") for s in "qkv"]
    k = g.norm(raw, "key", gain=False, kind="l2", over=(d,), eps=2**-149)
    op = g.delta_rule(q, k, v, None, None, "out").producer
    equation = of(k.producer).defn(k.producer).out
    # The term interpreter is not the kernel which supplied the rounding contract.
    monkeypatch.setattr(type(of(k.producer)), "defn", lambda *_: t.Defn(equation))
    assert core.transition_radius(op, of(op).defn(op)) == 1
    assert CONTRACTION_PREMISE in of(op).stated(op)
    assert not of(op).decided(op)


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
    assert of(op)._rules(op) is of(op).rule_set
    # Exchange the scalar and channel operands in the actual constructor binding.
    q, k, v, strength, decay = op.attrs["operand_indices"]
    op.attrs["operand_indices"] = (q, k, v, decay, strength)
    with pytest.raises(DerivationError, match="physical|labelled"):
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


def test_erasure_premise_requires_the_transition_proof(monkeypatch):
    from tensor_engine.assumptions import CONTRACTION_PREMISE
    from tests.test_recurrence import _premise_graph
    _, op = _premise_graph()
    primitive = of(op)
    assert CONTRACTION_PREMISE not in primitive.stated(op)
    assert any(d.name == CONTRACTION_PREMISE.name for d in primitive.decided(op))
    monkeypatch.setattr(core, "transition_radius", lambda *_: None)
    assert CONTRACTION_PREMISE in primitive.stated(op)
    assert not primitive.decided(op)


def test_role_binding_follows_the_equations_under_port_permutation():
    from tensor_engine.defn.scan import rank_one
    g = Graph()
    d = g.dim("d", width=1, base_size=4)
    rec, xs, _ = _scan(g, g.input("x", d, encoding="dense"), "gated", "ports")
    roles = rank_one(rec)
    ports = dict(zip(rec.at, (xs[a.index] for a in rec.args), strict=True))
    assert [ports[a] for a in (roles.probe, roles.key, roles.value, roles.strength, roles.decay)] == xs


def test_domain_binds_memory_and_span_to_the_registered_read(monkeypatch):
    from tensor_engine.defn.rules import read
    from tests.test_recurrence import _premise_graph
    _, op = _premise_graph()
    primitive = of(op)
    definition = primitive.defn(op)
    assert read(definition.out).domain(op)
    args = tuple(replace(a, labels=(t.B, t.P, *a.labels[2:])) for a in definition.out.args)
    missing = replace(definition.out, args=args, labels=(t.B, t.P, *definition.out.labels[2:]))
    assert not read(missing).domain(op)
    invalid = replace(definition.out, memory=Mono.of(seq=1))
    monkeypatch.setattr(type(primitive), "defn", lambda *_: replace(definition, out=invalid))
    assert not read(invalid).domain(op)
    stale = replace(definition, coherence=Mono.of(seq=1))
    monkeypatch.setattr(type(primitive), "defn", lambda *_: stale)
    assert not read(definition.out).domain(op)


def test_adjoint_and_regimes_use_the_checked_port_indices(monkeypatch):
    from tensor_engine.rulelang import semantics
    from tensor_engine.rulelang.vocabulary import STRS
    expected = _coefficients("gated", "ports")
    # Static model names must not choose an operand or adjoint in the live transfer.
    monkeypatch.setattr(semantics, "slot_index", lambda *_: None)
    monkeypatch.setitem(STRS, "slot", lambda _: "unbound")
    assert _coefficients("gated", "ports") == expected


def test_registered_ports_cannot_override_the_equations(monkeypatch):
    from tensor_engine.defn.rules import read
    from tests.test_recurrence import _premise_graph
    _, op = _premise_graph()
    primitive = of(op)
    definition = primitive.defn(op)
    monkeypatch.setattr(type(primitive), "defn", lambda *_: definition)
    cell = read(definition.out)
    assert cell.domain(op)
    op.attrs["slots"] = ("apple", "orange", "pear")
    assert cell.domain(op)
    # A same-shape exchange of operands, unlike renaming, changes the erasure path.
    q, k, v = definition.out.args
    swapped = replace(definition.out, args=(k, q, v))
    monkeypatch.setattr(type(primitive), "defn", lambda *_: replace(definition, out=swapped))
    assert not cell.domain(op)


def test_transposed_storage_cannot_regroup_certified_keys():
    from tensor_engine import torch_ops
    g = Graph()
    h, d = g.dim("heads", base_size=6), g.dim("channels", base_size=2)
    q, raw, v = [g.input(s, (h, d), encoding="dense") for s in ("query", "raw", "value")]
    q.layout = v.layout = ("batch", g.counts.seq, d, h)
    key = g.norm(raw, "key", gain=False, kind="l2", over=(d,), eps=1e-12)
    op = g.delta_rule(q, key, v, None, None, "scan").producer
    ctx = SimpleNamespace(dtype=torch.float32)
    k = of(key.producer).run(key.producer, [torch.ones(1, 2, 6, 2)], None, ctx)
    probe = torch.ones(1, 2, 2, 6)
    value = probe.clone()
    value[:, 1] = 0
    assert (k.square().sum(-1) <= 1).all()
    # Flattening to the probe's storage groups three unit rows in each fibre.
    unchecked = torch_ops.delta_rule(probe, k, value)
    torch.testing.assert_close(unchecked[:, 1], -2 * unchecked[:, 0])
    assert core.transition_radius(op, of(op).defn(op)) is None
    with pytest.raises(DerivationError, match="physical"):
        of(op).decided(op)
    with pytest.raises(DerivationError, match="physical"):
        of(op).run(op, [probe, k, value], None, ctx)
    # Even a correct declaration cannot license misgrouped runtime data.
    q.layout = v.layout = raw.layout
    with pytest.raises(DerivationError, match="extent"):
        of(op).run(op, [probe, k, value], None, ctx)


def test_a_split_batch_scans_each_fibre_independently():
    from tensor_engine import torch_ops
    g = Graph()
    d, e = g.dim("d"), g.dim("e")
    xs = [g.input(s, w, encoding="dense") for s, w in zip("qkv", (d, d, e))]
    for x in xs:
        x.layout = ("batch", Mono(), "batch", *x.dims)
    op = g.delta_rule(*xs, None, None, "scan", erase=False).producer
    data = [torch.arange(36., dtype=torch.float64).reshape(2, 3, 2, 3) + i for i in range(3)]
    result = of(op).run(op, data, None, SimpleNamespace(dtype=torch.float64))
    expected = torch.stack([torch_ops.delta_rule(*(x[:, :, j] for x in data), erase=False)
                            for j in range(2)], dim=2)
    torch.testing.assert_close(result, expected)


def test_erasure_evidence_keeps_the_extra_leading_axis():
    from tensor_engine.assumptions import CONTRACTION_PREMISE
    g = Graph()
    d, e = g.dim("d"), g.dim("e")
    q, raw, v = [g.input(s, w, encoding="dense") for s, w in zip("qkv", (d, d, e))]
    for x in (q, raw, v):
        x.layout = ("batch", Mono(), "batch", *x.dims)
    key = g.norm(raw, "key", gain=False, kind="l2", over=(d,))
    op = g.delta_rule(q, key, v, None, None, "scan").producer
    assert CONTRACTION_PREMISE not in of(op).stated(op)
    assert any(read.name == CONTRACTION_PREMISE.name for read in of(op).decided(op))


def test_real_radius_is_not_an_executed_contraction_gap():
    from tensor_engine.defn.scan import certified_memory
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    arg = t.Input((t.B, t.P, t.feature(d)), 0)
    a = 1 - 2**-30
    assert torch.tensor(a, dtype=torch.float32).item() == 1

    def step(s, u):
        y = t.co("add", t.co("mul", t.Const((), a), s), u)
        return y, y

    rec = t.recurrence((arg,), (t.B, arg.labels[-1]), arg.labels, g.counts.seq, step, "near_unit")
    assert certified_memory(rec, (x,), g.counts) == g.counts.seq
    with pytest.raises(DerivationError, match="certified horizon"):
        certified_memory(replace(rec, memory=Mono()), (x,), g.counts)


def test_coherent_read_uses_the_propagation_cap(monkeypatch):
    from tensor_engine import claims
    from tensor_engine.defn.scan import certified_memory
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d")
    x = g.input("x", d, encoding="dense")
    rec, _, _ = _scan(g, x, "prefix", "direct")
    rec = replace(rec, memory=g.counts.seq)
    assert certified_memory(rec, (x,), g.counts) == g.counts.seq
    wrong = replace(claims.TRANSITION_PROPAGATION, terms=((("write", Fraction(1)), ("length", Fraction(2))),))
    monkeypatch.setattr(claims, "TRANSITION_PROPAGATION", wrong)
    with pytest.raises(DerivationError, match="certified horizon"):
        certified_memory(rec, (x,), g.counts)


def test_coherence_follows_the_trained_probe_across_reordered_ports():
    from tensor_engine import Assumptions
    from tensor_engine.defn.contract_premises import change_coherence
    from tests.test_recurrence import _premise_graph
    _, op = _premise_graph()
    r = of(op).defn(op).out
    trained = {x.name: x.name == "q" for x in op.inputs}
    actual = change_coherence(r, op, trained, Assumptions(), frozenset())
    other = replace(r, args=r.args[::-1], at=r.at[::-1])
    assert change_coherence(other, op, trained, Assumptions(), frozenset()) == actual


def test_a_shared_leading_position_axis_is_not_the_contracted_axis():
    g = Graph()
    d, v = g.dim("d", width=1), g.dim("v")
    xs = [g.input(s, a, encoding="dense") for s, a in zip("qkv", (d, d, v))]
    for x in xs:
        x.layout = ("batch", Mono(), Mono(), *x.dims)
    op = g.delta_rule(*xs, None, None, "scan", erase=False).producer
    assert core.transition_radius(op, of(op).defn(op)) == 1
    assert of(op)._rules(op) is of(op).rule_set
    assert CROSS_TERM not in of(op).stated(op)


def test_failed_erasure_proofs_do_not_suppress_unit_scaling():
    from tensor_engine import Assumptions
    from tests.test_recurrence import _premise_graph
    for act, expected in (("identity", {"k", "held"}), ("relu", set())):
        _, op = _premise_graph(key_map=lambda g, k: g.act(k, act, "held"))
        p = of(op)
        assert core.transition_radius(op, p.defn(op)) == (1 if expected else None)
        from tensor_engine.defn import memo
        assert {o.output.name for o in p.fact_producers(op, Assumptions())} == expected
        with memo.scope():
            p.stated(op)
            assert {o.output.name for o in p.fact_producers(op, Assumptions())} == expected


def test_transition_cannot_follow_a_replaced_identity(monkeypatch):
    from tensor_engine import torch_ops
    from tests.test_recurrence import _premise_graph
    _, op = _premise_graph(key_map=lambda g, k: g.act(k, "identity", "held"))
    definition = of(op).defn(op)
    assert core.transition_radius(op, definition) == 1
    monkeypatch.setitem(torch_ops.ACTIVATIONS, "identity", torch.exp)
    assert core.transition_radius(op, definition) is None
    assert not of(op).decided(op)


def _bound_model(g, **sizes):
    from tensor_engine import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    d = derive_for(g, ADAM)
    return GraphModel(g, d, parameterize(d, ADAM), Shape(sizes, {"width": 1.0, "seq": 1.0}, {}))


def test_a_swap_does_not_reach_a_saved_scan_or_its_model(monkeypatch):
    from tensor_engine import torch_ops
    from tensor_engine.defn import memo
    from tensor_engine.defn.memo import term_for
    from tests.test_recurrence import _kda_graph
    g = _kda_graph(memory=Mono.of(seq=1), erase=False, decay_transforms=("identity",))
    model = _bound_model(g, **{"in": 4, "d": 4, "heads": 2, "dk": 4, "dv": 4, "hv": 8, "out": 4})
    held = next(op for op in g.ops if op.output.name == "decay_identity")
    saved = of(held).defn(held)
    x = torch.randn(2, 3, 4)
    expected = model(None, inputs={"x": x})[0][0]
    monkeypatch.setitem(torch_ops.ACTIVATIONS, "identity", torch.exp)
    torch.testing.assert_close(saved.executes_as([x], None, model.ctx), x)
    torch.testing.assert_close(model(None, inputs={"x": x})[0][0], expected)
    torch.testing.assert_close(of(held).run(held, [x], None, model.ctx), x)
    with memo.scope():      # a new reading binds the replacement; the model's does not take its memoised term
        torch.testing.assert_close(term_for(of(held), held).executes_as([x], None, model.ctx), x.exp())
        torch.testing.assert_close(of(held).run(held, [x], None, model.ctx), x)


def test_a_built_model_rebinds_its_recurrence_with_the_derived_cap(monkeypatch):
    from tensor_engine import torch_ops
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.torch_model import GraphModel
    from tests.test_recurrence import _kda_graph
    g = _kda_graph(memory=Mono.of(seq=1), erase=False)
    model = _bound_model(g, **{"in": 4, "d": 4, "heads": 2, "dk": 4, "dv": 4, "hv": 8, "out": 4})
    op = next(op for op in g.ops if op.kind == "delta_rule")
    xs = [torch.ones(1, 2, *(model._dim_size(d) for d in t.dims)) for t in op.inputs]   # the decay at 1: above its cap
    with pytest.raises(DerivationError, match="gate interval"):
        model.execute(op, xs, 0)
    monkeypatch.setitem(ACTIVATIONS, "bounded_decay", replace(ACTIVATIONS["bounded_decay"], torch=torch.ones_like))
    monkeypatch.setitem(torch_ops.ACTIVATIONS, "bounded_decay", torch.ones_like)
    for later in (model, GraphModel(g, model.derivation, model.rules, model.shape)):
        with pytest.raises(DerivationError, match="gate interval"):
            later.execute(op, xs, 0)


def _older_reading(g):
    from tensor_engine import parameterize, roles
    from tensor_engine.torch_model import Shape
    d = derive_for(g, ADAM)
    shape = Shape({n: 4 for n in g.dims}, {"width": 2.0}, {s: 1 for s in roles.blocks(g)})
    return d, parameterize(d, ADAM), shape


def test_an_older_derivations_forward_scales_read_its_tables(monkeypatch):
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.torch_model import GraphModel
    g = mlp(act="relu")
    d, rules, shape = _older_reading(g)
    grown = dict(rules, W_in=replace(rules["W_in"], init_std=rules["W_in"].init_std + Mono.of(width=1)))
    expected = GraphModel(g, d, grown, shape).forward_scale("h0")
    assert expected != Mono()
    monkeypatch.setitem(ACTIVATIONS, "relu", ACTIVATIONS["sigmoid"])        # bounded: it would read O(1)
    assert GraphModel(g, d, grown, shape).forward_scale("h0") == expected


@pytest.mark.parametrize("reading", ["parameterize", "init", "own_rows"])
def test_an_older_derivation_never_reads_the_live_tables(monkeypatch, reading):
    from tensor_engine import parameterize
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.model_zoo.models import mlp, tied_roundtrip
    from tensor_engine.torch_model import GraphModel
    g = tied_roundtrip() if reading == "own_rows" else mlp(act="relu")
    d, rules, shape = _older_reading(g)
    model = GraphModel(g, d, rules, shape)
    monkeypatch.setitem(ACTIVATIONS, "relu", None)          # any live read of it fails
    if reading == "parameterize":
        assert parameterize(d, ADAM).keys() == rules.keys()
    elif reading == "init":
        GraphModel(g, d, rules, shape, unit=True, seq_len=4)
    else:
        assert model.own_rows["Wf"].missing is None


def _other_relu(x):
    return torch.relu(x)


@pytest.mark.parametrize("table", ["activations", "torch_ops"])
def test_a_load_refuses_tables_replaced_since_the_dump(monkeypatch, table):
    from tensor_engine import activations, torch_ops
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.torch_model import GraphModel
    g = mlp(act="relu")
    model = GraphModel(g, *_older_reading(g))
    saved = pickle.dumps(model)
    assert pickle.loads(saved).executors.live()
    held = {"activations": activations, "torch_ops": torch_ops}[table].ACTIVATIONS
    other = replace(held["relu"], torch=_other_relu) if table == "activations" else _other_relu
    monkeypatch.setitem(held, "relu", other)
    with pytest.raises(DerivationError, match=rf"{table}\.ACTIVATIONS differs.*relu \(.*here [\w.]*\._other_relu\)"):
        pickle.loads(saved)


# the same names compiled to other bytecode, as on another Python or torch
_RECOMPILED = """
import pickle, sys
import torch.nn.functional as F
from tensor_engine import activations, torch_ops
for run in (activations._identity, activations._relu6, F.relu):
    scope = {}
    exec(f"def f({', '.join(run.__code__.co_varnames[:run.__code__.co_argcount])}):\\n    return None", scope)
    assert scope["f"].__code__.co_code != run.__code__.co_code
    run.__code__ = scope["f"].__code__
assert pickle.loads(sys.stdin.buffer.read()).executors.live()
"""

# torch_ops is first imported between the derivation and its pickle
_LATE_TABLE = """
import pickle, sys
from tensor_engine import ADAM, derive_for
from tensor_engine.model_zoo.models import mlp
d = derive_for(mlp(act="relu"), ADAM)
assert "tensor_engine.torch_ops" not in sys.modules
from tensor_engine import torch_ops
assert pickle.loads(pickle.dumps(d)).executors is d.executors
"""


def _fresh_process(script: str, stdin: bytes = b""):
    done = subprocess.run([sys.executable, "-c", script], input=stdin, capture_output=True,
                          cwd=Path(__file__).resolve().parents[1])
    assert done.returncode == 0, done.stderr.decode()


def test_a_saved_derivation_loads_where_the_same_functions_compile_differently():
    from tensor_engine.model_zoo.models import mlp
    d, _, _ = _older_reading(mlp(act="relu"))
    _fresh_process(_RECOMPILED, pickle.dumps(d))


def test_a_table_first_imported_after_a_derivation_does_not_refuse_its_pickle():
    _fresh_process(_LATE_TABLE)


def test_memoised_evidence_belongs_to_one_snapshot_of_the_executors(monkeypatch):
    from tensor_engine import executors, torch_ops
    from tensor_engine.activations import ACTIVATIONS, at_zero
    from tensor_engine.defn import memo
    from tests.test_recurrence import _premise_graph
    _, op = _premise_graph(key_map=lambda g, k: g.act(k, "identity", "held"))
    before = executors.capture()
    assert at_zero("identity") == (True, False)
    with memo.scope():
        definition = of(op).defn(op)
        assert core.transition_radius(op, definition) == 1
        monkeypatch.setitem(torch_ops.ACTIVATIONS, "identity", torch.exp)
        monkeypatch.setitem(ACTIVATIONS, "identity", replace(ACTIVATIONS["identity"], torch=torch.exp))
        assert core.transition_radius(op, definition) == 1      # one reading: it still runs the identity
        with executors.bound(None), memo.scope():
            assert core.transition_radius(op, definition) == 1
    assert core.transition_radius(op, definition) is None
    assert at_zero("identity") == (False, False)
    with executors.bound(before), memo.scope():
        assert core.transition_radius(op, definition) == 1
        with executors.bound(executors.Executors()):
            assert core.transition_radius(op, definition) is None


def test_short_memory_needs_the_executed_decay_gap(monkeypatch):
    from tensor_engine import torch_ops
    g = Graph(seq=Mono.of(seq=1))
    d = g.dim("d")
    q, k, v, raw = (g.input(s, d, encoding="dense") for s in "qkva")
    decay = g.act(raw, "bounded_decay", "gate")
    op = g.delta_rule(q, k, v, decay, None, "out", erase=False).producer
    definition = of(op).defn(op)
    assert definition.out.memory == Mono()
    x = torch.ones(1, 2, 1, dtype=torch.float16)
    ctx = SimpleNamespace(dtype=x.dtype)

    def run():
        gate = of(decay.producer).run(decay.producer, [x], None, ctx)
        return definition.executes_as([x, x, x, gate], None, ctx)

    assert run()[0, 1, 0] < 2
    monkeypatch.setitem(torch_ops.ACTIVATIONS, "bounded_decay", torch.ones_like)
    with pytest.raises(DerivationError, match="gate interval"):
        run()
    assert of(op).defn(op).out.memory == g.counts.seq


def test_rounded_key_can_expand_at_strength_two(monkeypatch):
    from tensor_engine.assumptions import CONTRACTION_PREMISE
    from tests.test_recurrence import _premise_graph
    g, op = _premise_graph(beta=lambda g, b: g.add(b, b, "twice"))
    _, key, _, gate = op.inputs
    # Supply the exact interval at the producer boundary: scalar doesn't propagate through add.
    monkeypatch.setitem(vars(of(gate.producer)), "value_bounds", lambda _: (0, 2))
    ctx = SimpleNamespace(dtype=torch.float32)
    k = of(key.producer).run(key.producer, [torch.ones(1, 2, 1, 7)], None, ctx)
    b = g.tensors["beta"].producer
    unit = of(b).run(b, [torch.full((1, 2, 1), 30.)], None, ctx)
    strength = of(gate.producer).run(gate.producer, [unit, unit], None, ctx)
    eigenvalue = 1 - strength * k.double().square().sum(-1)
    assert (eigenvalue < -1).all()
    primitive = of(op)
    definition = primitive.defn(op)
    impulse = torch.tensor([1., 0.]).view(1, 2, 1, 1)
    read = primitive.run(op, [k, k, impulse, strength], None, ctx)
    assert read[:, 1] < -read[:, 0]
    assert CONTRACTION_PREMISE in primitive.stated(op)
    assert not primitive.decided(op)
    assert core.transition_radius(op, definition) is None


@pytest.mark.parametrize("strength", [None, lambda g, b: b])
def test_erasure_reads_the_executed_guard_cap(monkeypatch, strength):
    from tensor_engine.assumptions import CONTRACTION_PREMISE
    from tests.test_recurrence import _premise_graph
    g, op = _premise_graph(beta=strength)
    primitive = of(op)
    definition = primitive.defn(op)
    assert core.transition_radius(op, definition) == 1
    assert CONTRACTION_PREMISE not in primitive.stated(op)
    decision, = primitive.decided(op)
    assert decision.name == CONTRACTION_PREMISE.name
    assert "squared-norm cap" in decision.reason
    key = g.tensors["k"].producer
    norm = of(key)
    original = norm.defn
    source = original(key)
    # A weaker (still valid) guarantee from the same kernel must withhold both verdicts.
    weaker = replace(source.l2_rounding, squared_cap=Fraction(5, 2))
    monkeypatch.setitem(vars(norm), "defn", lambda x: replace(source, l2_rounding=weaker) if x is key else original(x))
    assert core.transition_radius(op, definition) is None
    assert CONTRACTION_PREMISE in primitive.stated(op)
    assert not primitive.decided(op)
    monkeypatch.setitem(vars(norm), "defn", original)
    monkeypatch.setattr(core, "_LIB", None)
    assert CONTRACTION_PREMISE in primitive.stated(op)
    assert not primitive.decided(op)


def test_strength_interval_is_part_of_the_transition_reply(monkeypatch):
    from tests.test_recurrence import _premise_graph
    from tensor_engine.assumptions import CONTRACTION_PREMISE
    # Without erasure the gain is one even for a signed write. The radius alone
    # cannot prove the sign (likewise for an erasure with k = 0).
    g, op = _premise_graph(beta=lambda g, b: b)
    q, k, v, strength = op.inputs
    signed = g.act(strength.producer.inputs[0], "tanh", "signed")
    for gate, expected in ((signed, None), (strength, 1)):
        write = g.delta_rule(q, k, v, None, gate, gate.name + "_write", erase=False).producer
        definition = of(write).defn(write)
        assert core.transition_radius(write, definition) == 1
        assert core.transition_radius(write, definition, (write.inputs.index(k), write.inputs.index(gate))) == expected
    monkeypatch.setattr(core, "_LIB", None)
    assert core.transition_radius(write, definition, (write.inputs.index(k), write.inputs.index(strength))) is None
    assert CONTRACTION_PREMISE in of(op).stated(op)


def test_unencoded_probe_does_not_change_the_transition():
    g = Graph()
    d, e = g.dim("d"), g.dim("e")
    q, k, v = (g.input(s, w, encoding="dense") for s, w in zip("qkv", (d, d, e)))
    probe = g.act(q, "leaky_relu", "query", negative_slope=.2)
    op = g.delta_rule(probe, k, v, None, None, "scan", erase=False).producer
    rec = of(op).defn(op).out
    assert core.transition_radius(op, t.Defn(rec)) == 1
    args = tuple(replace(a, labels=(t.B, t.P, *a.labels[2:])) for a in rec.args)
    user = replace(rec, args=args, labels=(t.B, t.P, *rec.labels[2:]))
    assert g.define(t.Defn(user), op.inputs, "probe").dims == (e,)


def test_strict_replay_does_not_certify_an_unchecked_equation_binding():
    from tensor_engine import certificate
    from tests.test_recurrence import _premise_graph
    g, _ = _premise_graph(beta=lambda g, b: b)
    _, (e,) = certificate.emit(lambda: derive_for(g, ADAM))
    roles, bits = "ports=0;1;2;3;_", "properties=1;0;0"
    assert roles in e.text and bits in e.text
    # Even as a new bound graph, not just a mismatch with the original digest.
    for original, changed in ((roles, "ports=1;0;2;3;_"), (bits, "properties=0;0;0"),
                              (bits, "properties=1;1;0"), (bits, "properties=1;0;1"), (bits, bits)):
        text = e.text.replace(original, changed)
        digest = certificate.digest([line for line in text.splitlines() if line.startswith(certificate.BOUND)])
        report, = certificate.check([replace(e, text=text, bound_digest=digest)])
        assert report.verdicts and all("reads equation binding" in v for v in report.verdicts.values())


def test_wide_erasure_does_not_ignore_a_shared_scalar_write_factor():
    from tensor_engine.defn.scan import rank_one
    g = Graph()
    axes = tuple(g.dim(f"a{i}") for i in range(64))
    q, k = (g.input(s, axes, encoding="dense") for s in "qk")
    v = g.input("v", (*axes[:-1], g.dim("v")), encoding="dense")
    op = g.delta_rule(q, k, v, None, None, "scan").producer
    rec = of(op).defn(op).out
    transition = rank_one(rec)
    assert transition.erase
    scalar = t.red("sum", transition.key.labels[1:], transition.key)
    for _ in range(24):
        scalar = t.co("add", scalar, scalar)
    scaled = t.co("mul", rec.next, scalar)
    assert rank_one(replace(rec, next=scaled, out=t.ein(rec.out.labels, transition.probe, scaled))) is None


def test_an_erasure_chain_visits_each_producer_once(monkeypatch):
    g = Graph()
    d = g.dim("d")
    q, k, v = (g.input(s, d, encoding="dense") for s in "qkv")
    for j in range(5):
        k = g.delta_rule(q, k, v, None, None, f"out{j}")
    seen = []
    actual = core.transition_radius

    def trace(op, definition, *request):
        seen.extend(op.inputs)
        return actual(op, definition, *request)

    monkeypatch.setattr(core, "transition_radius", trace)
    of(k.producer).defn(k.producer)
    assert set(seen) == {g.tensors[n] for n in ("k", "out0", "out1", "out2", "out3")}
    assert len(seen) == len(set(seen))


@pytest.mark.parametrize("decay,clamp,eps", [(True, True, 1e-30), (True, False, 0.), (True, False, 1e-12),
                                           (False, False, 2**-149), (False, False, 1e-12)])
def test_erasure_checks_executed_rounding_even_at_full_memory(decay, clamp, eps):
    from tensor_engine.assumptions import CONTRACTION_PREMISE
    g = Graph(seq=Mono.of(seq=1) if decay else Mono())
    d = g.dim("d", width=1)
    q, raw, v, gate = (g.input(s, d, encoding="dense") for s in "qkva")
    k = g.norm(raw, "key", gain=False, kind="l2", over=(d,), eps=eps, clamp=clamp)
    a = g.act(gate, "bounded_decay", "decay") if decay else None
    op = g.delta_rule(q, k, v, a, None, "out").producer
    if not decay:
        assert CONTRACTION_PREMISE not in of(op).stated(op)
    ctx = SimpleNamespace(dtype=torch.float32)
    x = torch.tensor([(1.49 * 2**-149)**.5] + [(.49 * 2**-149)**.5] * 7, dtype=ctx.dtype).reshape(1, 1, 8)
    key = of(k.producer).run(k.producer, [x], None, ctx)
    xs = [key, key, x] + ([of(a.producer).run(a.producer, [x], None, ctx)] if decay else [])
    if eps == 1e-12:
        assert torch.isfinite(of(op).run(op, xs, None, ctx)).all()
        return
    assert key.square().sum() > 2
    with pytest.raises(DerivationError, match="does not round"):
        of(op).run(op, xs, None, ctx)


@pytest.mark.parametrize("flush", [False, True])
def test_erasure_guard_rejects_nonfinite_and_flushed_keys(flush, monkeypatch):
    from tensor_engine.assumptions import CONTRACTION_PREMISE
    g = Graph()
    d = g.dim("d")
    q, raw, v = (g.input(s, d, encoding="dense") for s in "qkv")
    tiny = torch.finfo(torch.float32).tiny
    key = g.norm(raw, "key", gain=False, kind="l2", over=(d,), eps=tiny if flush else 1e-12)
    op = g.delta_rule(q, key, v, None, None, "out").producer
    assert CONTRACTION_PREMISE not in of(op).stated(op)
    ctx = SimpleNamespace(dtype=torch.float32)
    definition = of(op).defn(op)
    monkeypatch.setattr(core, "transition_radius", lambda *_: None)
    x = torch.full((1, 1, 4), .75 * tiny**.5 if flush else float("inf"), dtype=ctx.dtype)
    previous = torch.tensor(tiny / 2, dtype=ctx.dtype).item() == 0
    try:
        if flush:
            assert torch.set_flush_denormal(True)
        k = of(key.producer).run(key.producer, [x], None, ctx)
        if flush:
            assert k.square().sum() == 2.25
        else:
            assert not k.isfinite().all()
        with pytest.raises(DerivationError, match="does not round"):
            definition.executes_as([k, k, torch.ones_like(k)], None, ctx)
    finally:
        if flush:
            torch.set_flush_denormal(previous)


@pytest.mark.parametrize("as_decay", [False, True])
def test_executed_gate_must_meet_its_producer_interval(as_decay, monkeypatch):
    from tensor_engine.assumptions import CONTRACTION_PREMISE
    g = Graph()
    d = g.dim("d")
    q, raw, v = (g.input(s, d, encoding="dense") for s in "qkv")
    key = g.norm(raw, "key", gain=False, kind="l2", over=(d,))
    gate = g.act(g.input("raw", (), encoding="dense"), "sigmoid", "gate")
    decay, strength = (gate, None) if as_decay else (None, gate)
    op = g.delta_rule(q, key, v, decay, strength, "out").producer
    assert CONTRACTION_PREMISE not in of(op).stated(op)
    ctx = SimpleNamespace(dtype=torch.float32)
    k = of(key.producer).run(key.producer, [torch.ones(1, 1, 4)], None, ctx)
    invalid = of(gate.producer).run(gate.producer, [torch.full((1, 1), float("nan"))], None, ctx)
    for value in (invalid, torch.full_like(invalid, 1.25)):
        with pytest.raises(DerivationError, match="gate interval"):
            of(op).run(op, [k, k, k, value], None, ctx)

    definition = of(op).defn(op)
    clean = [k, k, k, torch.full_like(invalid, .5)]
    expected = definition.executes_as(clean, None, ctx)
    monkeypatch.setattr(core, "_LIB", None)
    torch.testing.assert_close(definition.executes_as(clean, None, ctx), expected)
    with pytest.raises(DerivationError, match="gate interval"):
        definition.executes_as([k, k, k, torch.full_like(invalid, 1.25)], None, ctx)
    with pytest.raises(DerivationError, match="gate interval"):
        of(op).run(op, clean, None, ctx)  # A fresh binding lacks even the original interval.


@pytest.mark.parametrize("with_decay", [False, True])
def test_unit_scaling_respects_a_clamped_key_rounding_dependency(with_decay):
    from tensor_engine.assumptions import CONTRACTION_PREMISE
    from tensor_engine import UnitInit
    from tensor_engine.torch_model import GraphModel, Shape
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "lift")
    q = g.norm(g.linear(h, d, "probe"), "query", gain=False, kind="l2")
    k = g.norm(g.linear(h, d, "raw"), "key", gain=False, kind="l2", eps=1e-12, clamp=True)
    held = g.act(k, "identity", "held")
    a = g.act(g.linear(h, d, "gate"), "bounded_decay", "decay") if with_decay else None
    b = g.act(g.linear(h, (), "write"), "bounded_decay", "strength")
    y = g.delta_rule(q, held, g.linear(h, d, "value"), a, b, "scan")
    g.loss(g.linear(y, g.dim("out"), "read"), CROSS_ENTROPY)
    result = derive_for(g, ADAM)
    # A clamped denominator is not the positive additive floor certified by the core.
    assert CONTRACTION_PREMISE in result.stated
    dependencies = of(y.producer).fact_producers(y.producer, result.assumptions)
    assert {k.producer, held.producer, b.producer} <= dependencies
    if with_decay:
        assert a.producer in dependencies
    model = GraphModel(g, result, parameterize(result, ADAM, UnitInit()),
                       Shape({"d": 4, "in": 4, "out": 4}, {"width": 1}, {}), unit=True, seq_len=3)
    key = model.execute(k.producer, [torch.ones(1, 3, 4)], 0)
    actual = model.execute(held.producer, [key], 0)
    torch.testing.assert_close(actual.square().sum(-1), torch.ones(1, 3))
    strength = model.execute(b.producer, [torch.full((1, 3), -100.)], 0)
    assert (strength >= 0).all() and (strength <= 1).all()


def test_held_key_cannot_lose_its_rounding_guard_without_core(monkeypatch):
    from tensor_engine.assumptions import CONTRACTION_PREMISE
    g = Graph()
    d = g.dim("d")
    q, raw, v = (g.input(s, d, encoding="dense") for s in "qkv")
    k = g.norm(raw, "key", gain=False, kind="l2", over=(d,), eps=2**-149)
    op = g.delta_rule(q, g.act(k, "identity", "held"), v, None, None, "out").producer
    assert CONTRACTION_PREMISE not in of(op).stated(op)
    definition = of(op).defn(op)
    ctx = SimpleNamespace(dtype=torch.float32)
    x = torch.tensor([(1.49 * 2**-149)**.5] + [(.49 * 2**-149)**.5] * 7).reshape(1, 1, 8)
    key = of(k.producer).run(k.producer, [x], None, ctx)
    assert key.square().sum() > 2
    with pytest.raises(DerivationError, match="does not round"):
        definition.executes_as([key, key, x], None, ctx)
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.raises(DerivationError, match="round|guard"):
        definition.executes_as([key, key, x], None, ctx)
