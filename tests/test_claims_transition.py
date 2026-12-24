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
from tests.lean_runner import requires_lean


def test_upper_powers_keep_the_energy_obligation():
    w, length = Mono.of(width=-1), Mono.of(tokens=1)
    memory = claims.TRANSITION_MEMORY
    assert memory.bounds == Bounds.UPPER
    gains = claims.DELTA_RULE_READOUT_MOMENT.exponent(size=length, weight=Mono(), value=Mono())
    assert memory.exponent(write=w, length=length) == [w + 2 * gain for gain in gains]
    assert claims.transition.CROSS_TERM in claims.TRANSITION_ENERGY.rests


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
    raw = g.delta_rule(q, g.tensors["raw"], value, decay, strength, "raw_state", erase=True).producer
    assert core.transition_radius(raw, of(raw).defn(raw)) is None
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
        write = k if beta == 1 else mul(t.Const((), beta), k)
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


def test_unpacking_labels_would_hide_a_contraction():
    g = Graph()
    d, p = t.features((g.dim("rows"), g.dim("columns")))
    flat = t.Label("flat", t.FEATURE, packed=(d, p))
    args = t.Input((t.B, t.P, flat), 0), t.Input((t.B, t.P, d, p), 1)

    def update(s, u, x):
        z = t.ein(x.labels, t.co("sigmoid", x), s)
        y = t.co("add", t.ein(s.labels, t.co("sigmoid", u), z), u)
        return y, y

    definition = t.Defn(t.recurrence(args, (t.B, flat), args[0].labels, Mono(), update, "test"))
    u, x, y = (Tensor(n, (d.dim, p.dim)) for n in ("u", "x", "y"))
    op = Op("test", (u, x), y)
    impulse = torch.tensor([1., 0.]).view(1, 2, 1).expand(1, 2, 4)
    result = run(op, definition, impulse, torch.zeros(1, 2, 2, 2))
    torch.testing.assert_close(result[:, 1], 4 * result[:, 0])
    assert core.transition_radius(op, definition) is None


@pytest.mark.parametrize("batch", [False, True])
def test_a_singleton_cannot_broadcast_across_the_certified_fibre(batch):
    from tensor_engine.defn.run import UnboundLayout

    def step(row, s, u, x):
        axis = t.B if batch else row
        norm = t.co("add", t.red("sum", (axis,), t.co("sq", x)), t.Const((), .125))
        k = t.co("mul", x, t.co("rsqrt", norm))
        z = t.ein(tuple(l for l in x.labels if l != axis), k, s)
        return t.co("add", t.co("sub", s, t.co("mul", k, z)), u)

    op, definition = scan(step, (0, 1), (0, 1))
    size = (3, 2, 1, 1) if batch else (1, 2, 3, 1)
    u = torch.tensor([1., 0.], dtype=torch.float64).view(1, 2, 1, 1).expand(size)
    x = torch.ones(1, 2, 1, 1, dtype=u.dtype)
    repeated = (x / (x.square() + .125).sqrt()).expand_as(u)
    assert (1 - repeated[:, 0].square().sum()).abs() > 1
    assert core.transition_radius(op, definition) == (None if batch else 1)
    with pytest.raises(UnboundLayout, match="extent"):
        run(op, definition, u, x)
    actual = run(op, definition, u, x.expand_as(u))
    assert actual[:, 1].norm() <= actual[:, 0].norm()


def test_wide_unsupported_contraction_refuses_a_transition():
    def step(_, s, *args):
        return t.ein(s.labels, s, *args)

    assert core.transition_radius(*scan(step, *[(0, 1)] * 96)) is None


def test_wide_binary_join_preserves_all_retained_labels():
    g = Graph()
    dims = tuple(g.dim(f"d{i}") for i in range(160))
    axes = t.features(dims)
    x = t.Input((t.B, t.P, *axes), 0)

    def update(s, u):
        z = t.ein(s.labels, s, t.co("sigmoid", u))
        return z, z

    rec = t.recurrence((x,), (t.B, *axes), x.labels, Mono(), update, "wide")
    op = Op("wide", (Tensor("x", dims),), Tensor("y", dims))
    assert core.transition_radius(op, t.Defn(rec)) == 1


def test_deep_product_radius_crosses_the_wire_exactly():
    def step(_, s, u):
        factor = t.Const((), .1)
        for _ in range(270):
            s = t.co("mul", s, factor)
        return t.co("add", s, u)

    assert core.transition_radius(*scan(step, (0, 1))) == Fraction(.1) ** 270


def test_replaced_gate_and_shape_reduction_are_not_the_original_maps(monkeypatch):
    from dataclasses import replace
    from tensor_engine import torch_ops
    from tensor_engine.activations import ACTIVATIONS
    from tensor_engine.defn.diff import Differential

    def step(_, s, u):
        return t.co("mul", t.co("sigmoid", u), s)

    op, definition = scan(step, (0, 1))
    assert core.transition_radius(op, definition) == 1
    with monkeypatch.context() as patch:
        patch.setitem(torch_ops.ACTIVATIONS, "sigmoid", torch.exp)
        assert core.transition_radius(op, definition) is None
    monkeypatch.setitem(ACTIVATIONS, "sigmoid", replace(ACTIVATIONS["sigmoid"], torch=torch.exp))
    assert core.transition_radius(op, definition) is None

    def product(make):
        return scan(lambda _, s, u: t.co("add", u, make(s, u)), (0, 1))

    assert core.transition_radius(*product(lambda s, _: t.ein(s.labels, s, t.Const((), 1)))) == 1
    changed = product(lambda s, u: Differential(s.labels, (s, t.Const((), 1)), like=u))
    assert core.transition_radius(*changed) is None


def test_unplaced_storage_is_outside_the_transition_wire():
    d = t.feature(Graph().dim("channel"))
    state = (t.B, t.Label("storage", t.STORAGE), d)
    arg = t.Input((t.B, t.P, *state[1:]), 0)

    def update(s, u):
        y = t.co("add", s, u)
        return y, y

    definition = t.Defn(t.recurrence((arg,), state, arg.labels, Mono(), update, "test"))
    op = Op("test", (Tensor("u", (d.dim,)),), Tensor("y", (d.dim,)))
    x = data(3, 4)
    torch.testing.assert_close(run(op, definition, x), x.cumsum(1))
    assert core.transition_radius(op, definition) is None


def test_unit_axis_cannot_cross_the_position():
    g = Graph()
    d = t.feature(g.dim("rows"))
    u = g.input("write", (d.dim,))
    key = g.norm(g.input("raw", (d.dim,)), "key", gain=False, over=(d.dim,), kind="l2")
    op = Op("test", (u, key), Tensor("result", (d.dim,)))
    args = t.Input((t.B, t.P, d), 0), t.Input((t.B, d, t.P), 1)

    def update(s, write, x):
        z = t.ein((t.B,), s, x)
        y = t.co("add", t.co("sub", s, t.co("mul", x, z)), write)
        return y, y

    definition = t.Defn(t.recurrence(args, (t.B, d), args[0].labels, Mono(), update, "test"))
    raw = torch.zeros(1, 3, 3, dtype=torch.float64)
    raw[:, :, 1] = 1
    k = run(key.producer, of(key.producer).defn(key.producer), raw)
    impulse = torch.zeros_like(raw)
    impulse[:, 0] = 1
    result = run(op, definition, impulse, k)
    torch.testing.assert_close(result[:, 1], -2 * result[:, 0])
    assert core.transition_radius(op, definition) is None
    aligned = args[0], t.Input(args[0].labels, 1)
    clean = t.Defn(t.recurrence(aligned, (t.B, d), args[0].labels, Mono(), update, "test"))
    assert core.transition_radius(op, clean) == 1


def test_step_roll_needs_an_evaluable_shift():
    def rotated(shift):
        def step(axis, s, u):
            return t.co("add", u, t.move(s.labels, t.Mod(axis, axis, shift=shift), s))
        return scan(step, (0, 1))

    # Subtracting the whole shift in int64 would duplicate row 1 and give gain √2.
    shift = 1 - 2**63
    op, definition = rotated(shift)
    u = torch.zeros(1, 2, 3, 1)
    u[0, 0, 1] = 1
    assert core.transition_radius(op, definition) == 1
    torch.testing.assert_close(run(op, definition, u)[:, 1], u[:, 0].roll(shift % 3, 1))
    # TermEval can evaluate a literal, but a dimension name isn't a label extent.
    assert core.transition_radius(*rotated(Graph().dim("shift"))) is None


def test_step_refuses_an_unencoded_scatter():
    from tensor_engine.defn.diff import Transpose

    def step(axis, s, u):
        gather = t.move(s.labels, t.Mod(axis, axis, shift=1), s)
        return t.co("add", u, Transpose(s.labels, gather, s, 0))

    op, definition = scan(step, (0, 1))
    assert core.transition_radius(op, definition) is None


@requires_lean
@pytest.mark.parametrize("tied", [False, True])
def test_generated_rules_follow_numeric_roles_under_port_renaming_and_permutation(tied):
    from dataclasses import replace
    from tensor_engine import Assumptions, rulecheck_fields as rf, rules
    from tests.rulecheck_differential_shared import _call_fields, _expected_answer, _mismatches, delta_rule_variant
    g = delta_rule_variant(same_qk=tied)
    op = g.tensors["scan"].producer
    if not tied:
        # Alias the probe with the diagonal, not the key.
        op = replace(op, inputs=(*op.inputs[:-1], op.inputs[0]))
    permutation = (0, 4, 2, 1, 3)
    indices = tuple(permutation.index(i) for i in range(len(permutation)))
    moved = replace(op, inputs=tuple(op.inputs[i] for i in permutation),
                    attrs=dict(op.attrs, operand_indices=indices, slots=("red", "green", "blue", "white", "black")))
    assert (moved.inputs[0] is moved.inputs[1]) != tied
    assert of(moved)._rules(moved) is of(moved).rule_set
    # Distinct formal variables, not expected powers. Compare to the original live binding.
    xs = [Mono.of(**{f"x{i}": 1}) for i in range(len(op.inputs))]
    dxs = [Mono.of(**{f"d{i}": 1}) for i in range(len(op.inputs))]
    rest = Mono(), None, Mono(), None, Assumptions(), "shared"
    args = moved, [xs[i] for i in permutation], [dxs[i] for i in permutation], *rest
    queries = {}
    for fn in ("forward", "delta", "backward"):
        impl = {fn: getattr(rules, fn)}
        fields = _call_fields(fn, *args)
        expected = _expected_answer(impl, fn, op, xs, dxs, *rest)
        assert expected != "error"
        if fn == "backward":
            terms, req, emit = expected
            expected = tuple(terms[i] for i in permutation), req, emit
        assert _expected_answer(impl, fn, *args) == expected
        assert fields["ports"] == ";".join(map(str, indices))
        fields["slots"] = "fir|oak|elm|ash|yew"
        fields["erase"], fields["per"] = "0", "head"
        queries[rf.query(fn, fields)] = expected
    assert not _mismatches(queries)


def test_repeated_recurrence_binders_are_rejected_by_the_valued_parser():
    from dataclasses import replace
    from tensor_engine.defn.reads import valued

    op, definition = scan(lambda _, s, u, v: t.co("add", t.co("add", s, u), v), (0, 1), (0, 1))
    rec = definition.out
    assert core.transition_radius(op, definition) == 1
    for repeated in (rec.state, rec.at[0]):
        bad = replace(rec, at=(rec.at[0], repeated))
        wire, _ = valued(op, t.Defn(bad), "transition")
        with pytest.raises(core.CoreError, match="malformed term DAG"):
            core.ask(wire + " 0 0 0 0 0")


def test_standalone_adjoint_binds_its_recurrence_once(monkeypatch):
    from tensor_engine import Assumptions
    from tensor_engine.defn import scan
    from tensor_engine.rulelang import semantics
    from tests.rulecheck_differential_shared import delta_rule_variant
    op = delta_rule_variant().tensors["scan"].producer
    checked = []
    bind = scan.require_transition

    def trace(rec):
        checked.append(rec)
        return bind(rec)

    monkeypatch.setattr(scan, "require_transition", trace)
    xs = [Mono()] * len(op.inputs)
    grads = semantics.backward(of(op).rule_set, op, xs, Mono(), None, Mono(), Assumptions())
    assert len(checked) == 1 and checked[0].labels == of(op).defn(op).out.labels
    assert grads == [Mono.of(width=p) for p in (1, 2, 1, 3, 2)]
