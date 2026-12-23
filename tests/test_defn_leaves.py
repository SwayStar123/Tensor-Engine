"""Coefficient and execution boundary of pointwise user terms."""
import pytest
import torch

from tensor_engine import ADAM, DerivationError, Graph, Mono, core, derive_for, parameterize
from tensor_engine.assumptions import DRAW_ACTION, INDEPENDENT_FACTORS, MULTIPLIER_SCALE_BOUNDS, PRODUCT_CHANGE_MOMENTS
from tensor_engine.claims import MONOMIAL_EXPONENT
from tensor_engine.defn import rules, term as t
from tensor_engine.defn.term import co
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.primitives.base import parameter_law
from tensor_engine.torch_ops import Context


def _graph(branches):
    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    x = g.linear(g.input("x", g.dim("features", base_size=4), encoding="dense"), d, "lift")
    xs = [g.linear(x, d, k) for k in ("a", "b")] if branches else [x]
    return g, xs, [t.Input((t.B, t.P, *t.features(v.dims)), i) for i, v in enumerate(xs)]


def _execute(xs, ops, reference, dtype=torch.float64, **tolerance):
    rng = torch.Generator().manual_seed(7)

    def sample(*shape):
        return torch.randn(shape, generator=rng, dtype=dtype, requires_grad=True)

    values = {x: sample(2, 3, 8) for x in xs}
    args = list(values.values())
    ctx = Context(lambda d: d.base_size, lambda d: d.base_size, lambda op: op.attrs.get("base_factor", 1.),
                  lambda op: 1., lambda op: 1., lambda op: 1, {}, dtype=dtype)
    for op in ops:
        if op.param:
            args.append(sample(*(d.base_size for d in op.param.shape)))
        values[op.output] = of(op).run(op, [values[x] for x in op.inputs], args[-1] if op.param else None, ctx)
    actual = values[ops[-1].output]
    expected = reference(*args)
    torch.testing.assert_close(actual, expected, **tolerance)
    seed = sample(*actual.shape)
    for a, b in zip(torch.autograd.grad(actual, args, seed), torch.autograd.grad(expected, args, seed), strict=True):
        torch.testing.assert_close(a, b)


def _drawn_gain(g, x, name, dims):
    w = g.bias(g.zero(x, "carrier"), "draw", dims, zero_init=False)
    return g.mul(x, w, name)


def _reweighted(g, x):
    return g.lerp(x, g.act(x, "tanh", "end"), "probe", "w", x.dims)


def _difference(g, a, b):
    return g.add(a, g.scale(b, Mono(), "neg", base_factor=-1.), "diff")


def _coefficients(g, y):
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert not d.unsound and not d.issues and not d.unsettled
    from tensor_engine.assumptions import ORTHOGONAL_ADDENDS
    for op in g.ops:
        if len(op.inputs) > 1:
            assert ORTHOGONAL_ADDENDS not in d.op_stated.get(op.output.name, ())
    params = parameterize(d, ADAM)
    assert set(params) == set(g.params) and all(not r.refused for r in params.values())
    from tensor_engine.parameterization import PRODUCT_COEFFICIENTS
    from tensor_engine.sde import Undetermined
    coefficients = []
    for k, p in g.params.items():
        fields = tuple(getattr(params[k], name) for name in PRODUCT_COEFFICIENTS)
        assert not any(isinstance(v, Undetermined) for v in fields)
        assert all(v is not None or p.zero_init and name == "init_std"
                   for name, v in zip(PRODUCT_COEFFICIENTS, fields, strict=True))
        coefficients.append((parameter_law(p.init_use), d.params[k].grad, *fields))
    return d.forward[y.name], coefficients


WIRE = "the same computation and labelled axes"
SCALE = "a certified nonzero constant scale"
CHART = "verified core unavailable: cannot certify a scalar region"


@pytest.mark.parametrize("branches,formula,reference,build,fallback", [
    (True, lambda a, b, w: co("mul", a, co("tanh", b)), lambda a, b: a * b.tanh(),
     lambda g, a, b: g.mul(a, g.act(b, "tanh", "gate"), "probe"), None),
    (True, lambda a, b, w: co("add", a, co("mul", co("sigmoid", a), b)), lambda a, b: a + a.sigmoid() * b,
     lambda g, a, b: g.add(a, g.mul(g.act(a, "sigmoid", "gate"), b, "write"), "probe"), WIRE),
    (True, lambda a, b, w: co("add", co("gelu", a), co("tanh", b)),
     lambda a, b: torch.nn.functional.gelu(a) + b.tanh(),
     lambda g, a, b: g.add(g.act(a, "gelu", "l"), g.act(b, "tanh", "r"), "probe"), WIRE),
    (False, lambda x, w: co("add", x, co("mul", w, co("tanh", x))), lambda x, w: x + w * x.tanh(),
     lambda g, x: g.add(x, _drawn_gain(g, g.act(x, "tanh", "v"), "weight", x.dims), "probe"), WIRE),
    (False, lambda x, w: co("add", co("mul", x, co("sub", t.Const((), 1), w)), co("mul", w, co("tanh", x))),
     lambda x, w: torch.lerp(x, x.tanh(), w), _reweighted, WIRE),
    (False, lambda x, w: co("mul", co("add", x, t.Param(w.labels)), w), lambda x, b, w: (x + b) * w,
     lambda g, x: _drawn_gain(g, g.bias(x, "b"), "probe", x.dims), None),
    (True, lambda a, b, w: co("add", co("mul", co("sub", b, a), w), a), lambda a, b, w: a + w * (b - a),
     lambda g, a, b: g.lerp(a, b, "probe", "w", a.dims), SCALE),
    (False, lambda x, w: co("mul", t.Const((), 3.), co("mul", x, w)), lambda x, w: 3 * x * w,
     lambda g, x: g.scale(_drawn_gain(g, x, "w", x.dims), Mono(), "probe", base_factor=3.), SCALE),
    (False, lambda x, w: co("sub", x, co("sigmoid", x)), lambda x: x - x.sigmoid(),
     lambda g, x: _difference(g, x, g.act(x, "sigmoid", "s")), SCALE),
    (True, lambda a, b, w: co("mul", a, co("tanh", co("sub", a, b))), lambda a, b: a * (a - b).tanh(),
     lambda g, a, b: g.mul(a, g.act(_difference(g, a, b), "tanh", "gate"), "probe"), SCALE),
    (False, lambda x, w: co("add", t.Const((), 2.), co("mul", co("tanh", x), w)), lambda x, w: 2 + w * x.tanh(),
     lambda g, x: g.offset(_drawn_gain(g, g.act(x, "tanh", "t"), "w", x.dims), "probe", value=2.), SCALE),
    (False, lambda x, w: co("mul", t.Param(()), x), lambda x, w: w * x, lambda g, x: _drawn_gain(g, x, "probe", ()), WIRE),
    (False, lambda x, w: co("div", x, t.Const((), 4)), lambda x: x / 4,
     lambda g, x: g.scale(x, Mono(), "probe", base_factor=.25), CHART),
    (True, lambda a, b, w: co("sub", a, co("mul", co("sub", a, b), w)), lambda a, b, w: a - (a - b) * w,
     lambda g, a, b: g.lerp(a, b, "probe", "w", a.dims), SCALE),
    (False, lambda x, w: co("sub", x, t.Const((), -2.)), lambda x: x + 2,
     lambda g, x: g.offset(x, "probe", value=2.), CHART),
    (False, lambda x, w: co("mul", co("sigmoid", x), x), lambda x: x.sigmoid() * x,
     lambda g, x: g.act(x, "silu", "probe"), WIRE),
], ids=["glu_tanh", "gated_residual", "parallel_act", "scaled_residual", "lerp_rewritten",
        "bias_before_gain", "difference_first", "constant_outside", "sigmoid_correction",
        "contrast_gate", "offset_gate", "gain_swapped", "quarter_div", "reversed_difference",
        "subtract_negative", "silu_as_product"])
@pytest.mark.parametrize("native", [True, False])
def test_pointwise_coefficients(branches, formula, reference, build, fallback, native, monkeypatch):
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    g, xs, ports = _graph(branches)
    start = len(g.ops)
    out = formula(*ports, t.Param(ports[0].labels[-1:]))
    if not native and fallback:
        with pytest.raises(DerivationError, match=fallback):
            g.define(t.Defn(out), xs, "probe")
        assert len(g.ops) == start and set(g.params) == ({"lift", "a", "b"} if branches else {"lift"})
        return
    y = g.define(t.Defn(out), xs, "probe")
    _execute(xs, g.ops[start:], reference)
    ref, inputs, _ = _graph(branches)
    assert _coefficients(g, y) == _coefficients(ref, build(ref, *inputs))


@pytest.mark.parametrize("apart,native", [(True, True), (True, False), (False, True)])
def test_product_law(monkeypatch, apart, native):
    g, (a,), (x,) = _graph(False)
    data = g.input("ids", g.dims["features"], "position_index") if apart else g.tensors["x"]
    b = g.linear(data, a.dims, "other")
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    y = g.define(t.Defn(co("mul", x, t.Input(x.labels, 1))), [a, b], "product")
    g.loss(g.linear(y, g.dim("out"), "head"))
    result = derive_for(g, ADAM)
    # claims_read also logs symbolic, graph-free probes. Check the actual graph-bound row in isolation.
    from tensor_engine.claims.core import claims_used
    from tensor_engine.solve import _EvalContext
    ctx = _EvalContext(g, result.assumptions, result.evaluated_factors)
    with claims_used() as used:
        of(y.producer).forward(y.producer, [result.forward[v.name] for v in (a, b)], None, ctx)
    assert INDEPENDENT_FACTORS not in result.stated
    if apart and native:
        assert [c.name for c in used] == ["mul_forward"]
        from dataclasses import replace
        copied = replace(y.producer, inputs=(a, a))
        with claims_used() as reused:
            of(copied).forward(copied, [result.forward[a.name]] * 2, None, ctx)
        assert [c.name for c in reused] == ["monomial_exponent"]
        assert "mul_forward" in result.claims_read and "monomial_exponent" not in result.claims_read
    else:
        assert "monomial_exponent" in result.claims_read
        assert [c.name for c in used] == ["monomial_exponent"]
        assert set(MONOMIAL_EXPONENT.rests) <= set(result.row_regimes["forward", "product"])


def test_refuse_uncertified_denominator():
    g, xs, (a, b) = _graph(True)
    with pytest.raises(DerivationError, match="certified domain"):
        g.define(t.Defn(co("div", a, t.Const((), 0.))), xs, "zero")
    for denominator in (b, t.Const(a.labels, 0., like=a)):
        with pytest.raises(DerivationError, match="denominator"):
            g.define(t.Defn(co("div", a, denominator)), xs, "quotient")
    assert g.define(t.Defn(co("div", a, t.Const((), 2))), xs, "half").dims == xs[0].dims
    assert rules.read(t.Param(a.labels[-1:])).transfer.parameter is not None


def test_shared_storage_needs_a_common_pointwise_carrier():
    g, (x,), (a,) = _graph(False)
    w = t.Param(a.labels[-1:])
    shared = co("add", co("mul", a, w), w)
    with pytest.raises(DerivationError, match="pointwise use"):
        g.define(t.Defn(t.Stop(shared)), (x,), "bad")
    assert set(g.params) == {"lift"}
    g.define(t.Defn(shared), (x,), "out")
    assert len(g.params) == 2


def test_a_second_factor_is_not_a_unit_order_table():
    g, (x,), (a,) = _graph(False)
    op = g.scale(x, Mono.of(width=-1), "scale").producer
    declared = of(op).rule_set
    assert rules.instantiate(op, co("mul", a, t.Fac()), declared) is declared
    with pytest.raises(DerivationError, match="registered instruction"):
        rules.instantiate(op, co("mul", co("mul", a, t.Fac()), t.Fac()), declared)


def test_an_incorrect_negative_edge_is_not_subtraction(monkeypatch):
    g, xs, (a, b) = _graph(True)
    definition = t.Defn(co("sub", a, b))
    scale = g.scale
    with monkeypatch.context() as patch:
        patch.setattr(g, "scale", lambda x, k, n, **kw: scale(x, k, n, base_factor=-2.))
        with pytest.raises(DerivationError, match="same computation"):
            g.define(definition, xs, "out")
    assert "out_0" not in g.tensors
    assert g.define(definition, xs, "out").dims == xs[0].dims


def test_fused_action_proof_requires_the_composed_program():
    g, xs, (a, b) = _graph(True)
    op = g.lerp(*xs, "out", "weight", xs[0].dims).producer
    declared = of(op).rule_set

    def expression(operation):
        return co("add", a, co("mul", t.Param(a.labels[-1:]), co(operation, b, a)))

    assert rules.instantiate(op, expression("sub"), declared) is declared
    with pytest.raises(DerivationError, match="registered instruction"):
        rules.instantiate(op, expression("add"), declared)


@pytest.mark.parametrize("native", [False, True])
def test_leaf_premises(native, monkeypatch):
    g, (a, b), _ = _graph(True)
    ops = [g.gain(a, "gain", a.dims), g.bias(a, "bias", a.dims), g.offset(a, "offset", value=2.),
           g.scale(a, Mono(), "scale"), g.lerp(a, b, "blend", "w", a.dims)]
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    # f862425a54's statements, plus the two explicit hypotheses on a drawn action.
    bounded = (PRODUCT_CHANGE_MOMENTS, MULTIPLIER_SCALE_BOUNDS)
    expected = [bounded, (), (), () if native else (MULTIPLIER_SCALE_BOUNDS,), (*bounded, DRAW_ACTION)]
    for y, premises in zip(ops, expected, strict=True):
        op = y.producer
        p = of(op)
        assert rules.instantiate(op, p.defn(op).out, p.rule_set) is p.rule_set
        assert p.stated(op) == premises
        if not native:
            assert not p.decided(op)


def test_signed_merge_does_not_make_a_divisor_exact():
    from tensor_engine.claims.attainment import Unattained, InitStructure
    from tensor_engine.claims.core import claims_used
    from tensor_engine import rules as scales, Assumptions
    from tensor_engine.onset import zero_at_init
    g, xs, _ = _graph(True)
    op = g.lerp(*xs, "out", "weight", xs[0].dims).producer
    init = InitStructure(g, *zero_at_init(g, set()), Assumptions())
    with claims_used() as used:
        of(op).forward(op, [Mono(), Mono()], scales.ParamScales(Mono(), None), None)
    # The -w*a path can cancel a; its bound must mark consumers upper-only.
    assert Unattained(g, lambda: init).inputs(op, used, "forward") == {0, 1}


def test_product_selection_is_not_frozen_by_a_prior_rule_read(monkeypatch):
    from tensor_engine import measurable
    from tensor_engine.defn import memo
    g, (a,), (x,) = _graph(False)
    b = g.linear(g.input("ids", g.dims["features"], "position_index"), a.dims, "other")
    with memo.scope():
        y = g.define(t.Defn(co("mul", x, t.Input(x.labels, 1))), [a, b], "product")
        op = y.producer
        of(op)._rules(op)
        g.loss(g.linear(y, g.dim("out"), "head"))
        independent = derive_for(g, ADAM)
        assert "mul_forward" in independent.claims_read
        with monkeypatch.context() as patch:
            patch.setattr(measurable.Facts, "moments", property(lambda self: {}))
            unknown = derive_for(g, ADAM)
        assert "monomial_exponent" in unknown.claims_read
        assert independent.forward == unknown.forward
        for result in (independent, unknown):
            assert not result.unsound and not result.issues and not result.unsettled
        def coeffs(d):
            return {k: (v.init_std, v.multiplier, v.lr, v.eps) for k, v in parameterize(d, ADAM).items()}
        assert coeffs(independent) == coeffs(unknown)


def test_hand_rule_requires_both_adjoint_paths():
    from dataclasses import replace
    g, xs, (a, b) = _graph(True)
    op = g.add(*xs, "sum").producer
    declared = of(op).rule_set
    requested = rules.read(co("add", a, b))
    actual = of(op).defn(op).out
    assert rules.instantiate(op, actual, declared, requested=requested) is declared
    wrong = replace(requested.transfer, pull=lambda g: ((0, g),))
    with pytest.raises(DerivationError, match="same claim program"):
        rules.instantiate(op, actual, declared, requested=replace(requested, transfer=wrong))


def test_shared_subexpressions_evaluate_once_per_graph_instruction(monkeypatch):
    from tensor_engine.rulelang import semantics
    from tensor_engine import Assumptions
    from types import SimpleNamespace
    g, inputs, (a, b) = _graph(True)
    x = co("add", a, b)  # a genuine graph join, not a single-input scalar region
    for _ in range(19):
        x = co("add", x, x)
    with pytest.raises(DerivationError, match="shared expression"):
        rules.read(x, local=True)
    before = len(g.ops)
    from tensor_engine.defn import memo
    observe = memo._Scope.observe
    seen = []

    def observe_new(scope, op):
        observe(scope, op)
        seen.append(len(scope.objects))

    monkeypatch.setattr(memo._Scope, "observe", observe_new)
    y = g.define(t.Defn(x), inputs, "diamond")
    assert not seen
    evaluate = semantics.evaluate
    visits = []

    def count(node, env):
        visits.append(node)
        return evaluate(node, env)

    monkeypatch.setattr(semantics, "evaluate", count)
    ctx = SimpleNamespace(assumptions=Assumptions())
    values = dict.fromkeys(inputs, Mono())
    for op in g.ops[before:]:
        terms = of(op).forward(op, [values[v] for v in op.inputs], None, ctx)
        assert len(terms) == 2 and terms[0] == terms[1]
        values[op.output] = terms[0]
    assert values[y] == values[inputs[0]] and len(visits) == 3 * 20


def test_parameter_start_applies_before_graph_zero_starts():
    for fn in ("add", "mul"):
        g, xs, (x,) = _graph(False)
        for start in t.Start:
            definition = t.Defn(co(fn, x, t.Param(x.labels[-1:], start=start)))
            if start == t.Start.INVERSE_DEPTH or start == t.Start.ONES and fn == "add":
                with pytest.raises(DerivationError, match="initialization"):
                    g.define(definition, xs, "refused")
            else:
                op = g.define(definition, xs, start.name).producer
                stored = next(o for o in g.ops if o.param and o.output.name.startswith(start.name))
                # Start chooses the nonzero law; an additive shift is zero-initialized like the shipped builder.
                expected = "zero" if fn == "add" else "normal" if start == t.Start.DRAW else "const"
                assert parameter_law(stored) == expected


def test_registered_table_division_has_the_certified_reciprocal_scale():
    g, xs, _ = _graph(False)
    y = g.scale(*xs, Mono(), "quotient")
    op = y.producer
    op.attrs.update(table_value=[2., 4.] * 4, table_divide=True)
    assert MULTIPLIER_SCALE_BOUNDS not in of(op).stated(op)
    assert any(d.name == MULTIPLIER_SCALE_BOUNDS.name for d in of(op).decided(op))
    _execute(xs, [op], lambda x: x / x.new_tensor([2., 4.] * 4))
    ref, inputs, _ = _graph(False)
    z = ref.scale(*inputs, Mono(), "multiply")
    z.producer.attrs["table_value"] = [.5, .25] * 4
    assert _coefficients(g, y) == _coefficients(ref, z)


@pytest.mark.parametrize("operation", ["add", "sub"])
def test_a_zero_offset_has_no_nonzero_constant_scale(operation):
    g, xs, (a, b) = _graph(True)
    x = co("add", a, b)  # the offset builder, not the one-input identity chart
    with pytest.raises(DerivationError, match="nonzero"):
        g.define(t.Defn(co(operation, x, t.Const((), 0.))), xs, "out")
    assert g.define(t.Defn(co(operation, x, t.Const((), 1.))), xs, "out").dims == xs[0].dims


def test_negation_proposal_cannot_replace_the_source(monkeypatch):
    from tensor_engine.defn import canonical
    g, xs, (a, b) = _graph(True)
    source = t.Defn(co("sub", a, b))
    normal = canonical.canonical

    def wrong(node, **kwargs):
        if isinstance(node, t.Co) and node.fn == "neg":
            return co("mul", *node.args, t.Const((), -2.))
        return normal(node, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(canonical, "canonical", wrong)
        with pytest.raises(DerivationError, match="same computation"):
            g.define(source, xs, "out")
    assert g.define(source, xs, "out").dims == xs[0].dims


def test_replacing_value_by_change_is_not_the_same_claim():
    from dataclasses import replace
    from tensor_engine import rulelang as r

    g, xs, (a, b) = _graph(True)
    op = g.add(*xs, "sum").producer
    declared = of(op).rule_set
    requested = rules.read(co("add", a, b))
    actual = of(op).defn(op).out
    assert rules.instantiate(op, actual, declared, requested=requested) is declared
    for value in (r.claim("ADD_FORWARD", a=r.Change(0), b=r.Input(1)),
                  r.claim("ADD_FORWARD", a=r.Input(1), b=r.Input(1)),
                  r.Under((DRAW_ACTION,), requested.transfer.value)):
        wrong = replace(requested.transfer, value=value)
        with pytest.raises(DerivationError, match="same claim program"):
            rules.instantiate(op, actual, declared, requested=replace(requested, transfer=wrong))


@pytest.mark.parametrize("native", [False, True])
def test_unbounded_fixed_factors_cannot_claim_a_registered_table(monkeypatch, native):
    g, (x,), (a,) = _graph(False)
    op = g.scale(x, Mono(), "scale").producer
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    declared = of(op).rule_set
    assert rules.instantiate(op, co("mul", a, t.Fac()), declared) is declared
    for extra in (t.Const((), 0.), co("rsqrt", t.Const((), -1.)),
                  t.Const((), lambda ctx: 1., scale=Mono.of(width=1))):
        with pytest.raises(DerivationError):
            rules.instantiate(op, co("mul", co("mul", a, extra), t.Fac()), declared)


def test_dynamic_product_claim_is_visible_to_the_static_audit():
    from tensor_engine.claim_readers import readers
    assert MONOMIAL_EXPONENT.name in readers()


@pytest.mark.parametrize("native", [False, True])
def test_products_cannot_erase_an_unbound_table(monkeypatch, native):
    g, inputs, (x, y) = _graph(True)
    op = g.mul(*inputs, "product").producer
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    value = co("mul", x, y)
    declared = of(op).rule_set
    assert rules.instantiate(op, value, declared) is declared
    for fn, v in (("mul", 0.), ("div", 0.), ("mul", float("nan"))):
        table = t.Const((), v, table=t.Table(None))
        with pytest.raises(DerivationError, match="multiplier contract"):
            rules.instantiate(op, co(fn, value, table), declared)


def test_gain_builder_declares_its_initialization():
    g, (x,), _ = _graph(False)
    op = g.gain(x, "w", x.dims).producer
    leaf, = [a for a in t.walk(of(op).defn(op).out) if isinstance(a, t.Param)]
    assert leaf.start == t.Start.ONES and parameter_law(op) == "const"
    with pytest.raises(TypeError, match="start"):
        g.gain(x, "wrong", x.dims, start=t.Start.INVERSE_DEPTH)


@pytest.mark.parametrize("fn", ["add", "sub", "shared"])
def test_scalar_parameter_storage(fn):
    g, (x,), (a,) = _graph(False)
    w = t.Param(())
    expr = co("add", co("mul", a, w), w) if fn == "shared" else co(fn, a, w)
    expected = {"add": lambda u, v: u + v, "sub": lambda u, v: u - v, "shared": lambda u, v: u * v + v}
    start = len(g.ops)
    g.define(t.Defn(expr), [x], "out")
    _execute([x], g.ops[start:], expected[fn])
    p, = [op.param for op in g.ops[start:] if op.param is not None]
    assert p.shape == () and p.init_use.has_copies


def test_unrelated_parameter_axes_refuse_without_allocating():
    g, inputs, (x,) = _graph(False)
    before = len(g.ops)
    w = t.Param((t.feature(g.dim("unrelated", width=1)),))
    with pytest.raises(DerivationError, match="axis|axes"):
        g.define(t.Defn(co("add", x, w)), inputs, "wrong")
    assert len(g.ops) == before and set(g.params) == {"lift"}


@pytest.mark.parametrize("native", [False, True])
def test_scale_contract_binds_the_executed_divisor(native, monkeypatch):
    from tensor_engine.defn import memo
    g, (x,), _ = _graph(False)
    op = g.scale(x, Mono(), "scale").producer
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    with memo.scope():
        p = of(op)
        actual = memo.term_for(p, op).out
        assert rules.instantiate(op, actual, p.rule_set) is p.rule_set
        for v in (0., float("nan"), 2.):
            extra = t.Const((), v, table=t.Table(None))
            candidate = co("mul", co("div", actual.args[0], extra), t.Fac())
            with pytest.raises(DerivationError, match="executed multiplier"):
                rules.instantiate(op, candidate, p.rule_set)


def test_parameter_crop_is_an_injective_interval_not_padding():
    from dataclasses import replace
    from fractions import Fraction
    g, (x,), _ = _graph(False)
    stored = g.dim("stored", width=1, base_size=16)
    op = g.bias(x, "shift", x.dims, param_dims=(stored,), param_slice=(Fraction(0), Fraction(1, 2))).producer
    p = of(op)
    actual = p.defn(op).out
    a, crop = actual.args
    assert rules.instantiate(op, actual, p.rule_set) is p.rule_set
    axis = crop.ix.axis
    interval = replace(crop.ix, lo=("mul", -1, ("round", axis, 0)),
                       hi=("add", ("round", axis, Fraction(1, 2)), ("mul", -1, axis)))
    assert rules.instantiate(op, co("add", a, replace(crop, ix=interval)), p.rule_set) is p.rule_set
    for changes in (dict(hi=("round", axis, Fraction(-3, 4))), dict(lo=1, hi=-1), dict(lo=1),
                    dict(mode="replicate"), dict(fill=1.), dict(stride=2)):
        moved = replace(crop, ix=replace(crop.ix, **changes))
        with pytest.raises(DerivationError):
            rules.instantiate(op, co("add", a, moved), p.rule_set)


@pytest.mark.parametrize("native", [False, True])
def test_compound_product_needs_separate_graph_ports(native, monkeypatch):
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    a, b, c = (t.Input((), i) for i in range(3))
    for other in (b, c):
        expr = co("mul", co("add", a, b), other)
        with pytest.raises(DerivationError, match="product.*port"):
            rules.read(expr, local=True)
        assert rules.read(expr).build is not None


@pytest.mark.parametrize("native", [False, True])
def test_local_arithmetic_rejects_unbound_leaves(monkeypatch, native):
    g, (x,), (a,) = _graph(False)
    bias = g.bias(x, "bias").producer
    offset = g.offset(x, "offset", 1.).producer
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    for op, leaf in [(bias, t.Param((t.feature(g.dim("unrelated", width=1)),))),
                     (offset, t.Const((), 1., scale=Mono.of(width=1))),
                     (offset, t.Buf((), lambda _: 1., moving=True))]:
        primitive = of(op)
        assert primitive._rules(op) is primitive.rule_set
        with pytest.raises(DerivationError):
            rules.instantiate(op, co("add", a, leaf), primitive.rule_set)


@pytest.mark.parametrize("native,value", [(True, 0.), (True, float("nan")), (True, 1e-8), (True, 2. ** -20), (True, 1e9), (False, 2.)])
def test_executed_divisor_requires_certification(monkeypatch, native, value):
    g, (x,), _ = _graph(False)
    op = g.scale(x, Mono(), "scale").producer
    op.attrs.update(table_value=[value] * 8, table_divide=True)
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    p = of(op)
    with pytest.raises(DerivationError, match="certified nonzero denominator"):
        p._rules(op)
    a, = [v for v in t.walk(p.defn(op).out) if isinstance(v, t.Input)]
    with pytest.raises(DerivationError, match="executed multiplier"):
        rules.instantiate(op, co("mul", a, t.Fac()), p.rule_set)
    assert MULTIPLIER_SCALE_BOUNDS in p.stated(op)
    assert not p.decided(op)


def test_nested_actions_get_separate_change_environments():
    from tensor_engine import rules as scales, Assumptions
    from types import SimpleNamespace
    g, inputs, (x,) = _graph(False)
    for _ in range(20):
        x = co("mul", x, t.Param(x.labels[-1:], start=t.Start.ONES))
    with pytest.raises(DerivationError, match="separate graph"):
        rules.read(x, local=True)
    before = len(g.ops)
    g.define(t.Defn(x), inputs, "action")
    emitted = []
    ctx = SimpleNamespace(assumptions=Assumptions(), channel="prop",
                          emit=lambda channel, term: emitted.append((channel, term)))
    p = scales.ParamScales(Mono(), Mono(), Mono())
    for op in g.ops[before:]:
        assert of(op).delta(op, [Mono()], [Mono()], p, ctx) == [Mono(), Mono()]
    assert emitted == [("prop_grown", Mono())] * 20


@pytest.mark.parametrize("native", [False, True])
def test_local_weight_binds_storage_and_differential(monkeypatch, native):
    from dataclasses import replace
    g, (x,), _ = _graph(False)
    op = g.bias(x, "shift").producer
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    p = of(op)
    actual = p.defn(op).out
    a, w = actual.args
    assert rules.instantiate(op, actual, p.rule_set) is p.rule_set
    for bad in (replace(w, differential=t.Const((), 0.)), replace(w, slots=(("out_dims", 8),))):
        with pytest.raises(DerivationError, match="storage|differential"):
            rules.instantiate(op, co("add", a, bad), p.rule_set)


def test_hand_and_derived_sums_select_the_same_moment_law():
    from types import SimpleNamespace
    from tensor_engine.assumptions import INIT_SUM_SEPARATION
    from tensor_engine.claims.core import regimes_read
    g, (x,), (a,) = _graph(False)
    op = g.add(x, x, "sum").producer
    ctx = SimpleNamespace(graph=g)
    b = t.Input(a.labels, 1)
    for program in (of(op).rule_set, rules.arithmetic("sum", lambda: co("add", b, a))[0]):
        with regimes_read(None) as log:
            assert rules.forward(program, op, [Mono(), Mono()], None, ctx) == [Mono(), Mono()]
        assert [premise for _, premise in log] == [INIT_SUM_SEPARATION]


def test_signed_changes_need_separation_not_nonnegative_correlation():
    from tensor_engine.assumptions import NONCANCELLING_CHANGE_TERMS, SUM_SEPARATION
    from tensor_engine.claims import positivity
    g, inputs, (x, z) = _graph(True)
    y = g.define(t.Defn(co("sub", x, co("sigmoid", z))), inputs, "correction")
    g.loss(g.linear(y, g.dim("out"), "head"))
    d = derive_for(g, ADAM)
    assert SUM_SEPARATION in d.stated
    # The second port contributes a negative change path.
    for i in range(2):
        premises = positivity.READINGS[y.producer.kind, "delta", "add_bound", i, f"dx{i}"]
        assert SUM_SEPARATION in premises and NONCANCELLING_CHANGE_TERMS not in premises


def test_registered_hand_program_preserves_effects_and_arguments(monkeypatch):
    from dataclasses import replace
    from tensor_engine import rulelang as r
    g, inputs, (x, y) = _graph(True)
    op = g.add(*inputs, "sum").producer
    p = of(op)
    declared = p.rule_set
    requested = rules.read(co("add", x, y))
    actual = p.defn(op).out
    assert rules.instantiate(op, actual, declared, requested=requested) is declared
    for wrong in (replace(declared, forward=r.Under((DRAW_ACTION,), declared.forward)),
                  replace(declared, backward=declared.backward[:-1]),
                  replace(declared, reads_logits=True), replace(declared, ranks=1),
                  replace(declared, state_direction=DRAW_ACTION),
                  replace(declared, forward=r.claim("ADD_FORWARD", a=r.Input(1), b=r.Input(1)))):
        with monkeypatch.context() as patch:
            patch.setitem(vars(p), "rule_set", wrong)
            with pytest.raises(DerivationError, match="same claim program"):
                rules.instantiate(op, actual, wrong, requested=requested)


def test_random_action_does_not_claim_pathwise_gain_credit():
    from tensor_engine.verification import verified
    g, (x,), _ = _graph(False)
    y = _reweighted(g, x)
    g.loss(g.linear(y, g.dim("out"), "head"))
    d = derive_for(g, ADAM)
    assert {DRAW_ACTION, MULTIPLIER_SCALE_BOUNDS} <= set(d.stated)
    assert {"gain_forward", "gain_backward"} <= set(verified(d).uncredited)


@pytest.mark.parametrize("native", [False, True])
def test_local_offset_binds_the_fixed_operand(monkeypatch, native):
    g, (x,), _ = _graph(False)
    op = g.offset(x, "shift", 1.).producer
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
    p = of(op)
    actual = p.defn(op).out
    assert rules.instantiate(op, actual, p.rule_set) is p.rule_set
    for bad in (t.Const((), 0.), t.Const((), float("nan")), t.Const((), 1., table=t.Table(None))):
        with pytest.raises(DerivationError, match="executed fixed operands"):
            rules.instantiate(op, co("add", actual.args[0], bad), p.rule_set)


@pytest.mark.parametrize("factor", [1e-8, 1e9, 2.])
def test_multiplier_precision_does_not_erase_a_known_base(factor):
    from tensor_engine.primitives.base import floor_bound
    from types import SimpleNamespace
    g, (x,), _ = _graph(False)
    op = g.scale(x, Mono(), "scale", base_factor=factor).producer
    p = of(op)
    value = torch.tensor(factor, dtype=torch.float16)
    known = bool(value.isfinite() and value != 0)
    assert (MULTIPLIER_SCALE_BOUNDS not in p.stated(op)) == known
    assert any(d.name == MULTIPLIER_SCALE_BOUNDS.name for d in p.decided(op)) == known
    assert p.defn(op).origins == ((0,) if known else ())
    rows = SimpleNamespace(d=None, of=lambda source, over: "positive")
    norm = g.norm(op.output, "norm", gain=False, eps=1e-12).producer
    assert floor_bound(norm) == (factor ** 2 <= 1e-12)
    assert p.init_rows(op, x.dims, rows) == "positive"
    base = object()
    assert p.base_value(op, [base], g) is base


def test_sum_separation_does_not_authorize_the_nonnegative_inner_product_theorem():
    from dataclasses import replace
    from tensor_engine import certificate
    from tensor_engine.assumptions import NONCANCELLING_CHANGE_TERMS, SUM_SEPARATION
    from tensor_engine.model_zoo import models
    # The same ADD_BOUND lower replay as a signed merge, isolated using a bias update.
    _, (e,) = certificate.emit(lambda: derive_for(models.mlp(zero_bias=False), ADAM))
    clean, = certificate.check([e], certificate.DECIDED)
    assert any("add_bound" in claims for claims, _ in clean.reads.values())
    assert not any("add_bound" in why for why in clean.rejected.values())
    positive = "stated " + NONCANCELLING_CHANGE_TERMS.name.replace(" ", "%20")
    signed = "stated " + SUM_SEPARATION.name.replace(" ", "%20")
    lines = [signed if line == positive else line for line in e.text.split("\n")]
    assert signed in lines and positive not in lines
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    limited, = certificate.check([replace(e, text="\n".join(lines), bound_digest=bound)], certificate.DECIDED)
    assert any("add_bound's reading is not shown attained" in why for why in limited.rejected.values())
    assert limited.rows[0] < clean.rows[0]


def test_signed_shift_regrouping_keeps_its_storage_law():
    def coefficients(rewrite):
        g, inputs, (x, y) = _graph(True)
        w = t.Param(x.labels[-1:])
        expr = co("sub", x, co("sub", y, w)) if rewrite else co("add", co("sub", x, y), w)
        return _coefficients(g, g.define(t.Defn(expr), inputs, "shift"))
    assert coefficients(False) == coefficients(True)


def test_hand_replay_has_one_register_per_shared_instruction():
    from dataclasses import replace
    from tensor_engine import rulelang as r
    g, inputs, _ = _graph(True)
    program = of(g.add(*inputs, "sum").producer).rule_set
    node = r.Input(0)
    for _ in range(24):
        node = r.Cat(node, node)
    header, registers = rules._replay_program(replace(program, forward=node))
    ref = (r.Input, 0)
    assert registers[0] == (r.Input, (0,))
    for i in range(1, 25):
        assert registers[i] == (r.Cat, ((ref, ref),))
        ref = (r.Cat, i)
    assert header[1] == ref
    changed = replace(program, forward=r.Cat(node.parts[0], r.Input(1)))
    assert rules._replay_program(changed) != (header, registers)


@pytest.mark.parametrize("joined", [False, True])
@pytest.mark.parametrize("native", [True, False])
def test_tiny_offset_keeps_the_additive_law(joined, native, monkeypatch):
    g, inputs, ports = _graph(joined)
    source = co("add", *ports) if joined else ports[0]
    expr = t.Defn(co("add", source, t.Const((), 1e-8)))
    if not native:
        monkeypatch.setattr(core, "_LIB", None)
        with pytest.raises(DerivationError, match="core unavailable"):
            g.define(expr, inputs, "shift")
        assert "shift" not in g.tensors
        return
    start = len(g.ops)
    out = g.define(expr, inputs, "shift")
    for dtype in (torch.float16, torch.float64):
        _execute(inputs, g.ops[start:], lambda *xs: sum(xs) + 1e-8, dtype=dtype, atol=0, rtol=0)
    from tensor_engine.defn import regions
    assert regions.unit_only(of(out.producer).defn(out.producer).out)
    if joined:
        # The graph executes, but two producers need a joint support certificate.
        with pytest.raises(DerivationError, match="uniform-input onset"):
            _coefficients(g, out)
    else:
        ref, (source,), _ = _graph(False)
        assert _coefficients(g, out) == _coefficients(ref, ref.offset(source, "shift", value=1e-8))
        assert any("without relying on the shift" in premise.statement for premise in derive_for(g, ADAM).stated)


@pytest.mark.parametrize("operation,invalid", [
    ("add", (1e9, float("nan"))),
    ("mul", (1e-8, 1e9, float("nan"))),
])
def test_fixed_leaves_must_survive_execution_precision(operation, invalid):
    g, inputs, (x,) = _graph(False)
    for bad in invalid:
        with pytest.raises(DerivationError):
            g.define(t.Defn(co(operation, x, t.Const((), bad))), inputs, "bad")
    g.define(t.Defn(co(operation, x, t.Const((), .5))), inputs, "good")


@pytest.mark.parametrize("native", [True, False])
def test_distributing_a_tensor_factor_preserves_storage_and_coefficients(native, monkeypatch):
    if not native:
        monkeypatch.setattr(core, "_LIB", None)

    def coefficients(distributed):
        g, inputs, (x, y) = _graph(True)
        w = t.Param(x.labels[-1:])
        expression = (co("add", co("mul", x, y), co("mul", x, w)) if distributed
                      else co("mul", x, co("add", y, w)))
        start = len(g.ops)
        out = g.define(t.Defn(expression), inputs, "action")
        _execute(inputs, g.ops[start:], lambda a, b, weight: a * (b + weight))
        assert parameter_law(g.params["action"].init_use) == "normal"
        return _coefficients(g, out)

    assert coefficients(False) == coefficients(True)


def test_scalar_spelling_does_not_change_a_distributed_shift():
    def coefficients(fn, value):
        g, inputs, (x, y) = _graph(True)
        w = t.Param(x.labels[-1:])
        out = co("mul", x, co(fn, co("add", y, w), t.Const((), value)))
        start = len(g.ops)
        z = g.define(t.Defn(out), inputs, "action")
        _execute(inputs, g.ops[start:], lambda a, b, weight: a * ((b + weight) / 2))
        return _coefficients(g, z)

    assert coefficients("mul", .5) == coefficients("div", 2.)


@pytest.mark.parametrize("formula", [
    lambda x: co("div", x, t.Const((), 65536.)),
    lambda x: co("mul", co("mul", x, t.Const((), 255.9453125)), t.Const((), 255.953125)),
    lambda x: co("mul", co("neg", co("mul", x, t.Const((), 255.9453125))), t.Const((), 255.953125)),
    lambda x: co("mul", co("mul", x, t.Const((), 2. ** -26)), t.Const((), 1024.)),
    lambda x: co("mul", co("mul", co("mul", x, t.Const((), 256.)), t.Const((), 256.)), t.Const((), .5)),
])
def test_reassociation_cannot_hide_a_lost_source_scale(formula):
    from tensor_engine.defn.run import interpret
    g, inputs, (x,) = _graph(False)
    source = t.Defn(formula(x))
    v = torch.ones(2, 3, 8, dtype=torch.float16)
    ctx = Context(lambda d: d.base_size, lambda d: d.base_size, lambda op: 1.,
                  lambda op: 1., lambda op: 1., lambda op: 1, {}, dtype=v.dtype)
    actual = interpret(source, None, [v], None, ctx)
    assert not (actual.isfinite() & (actual != 0)).any()
    # The single-input chart executes the original expression. Across a join the
    # scale builder reassociates it, so its independent source-order guard must fire.
    with pytest.raises(DerivationError, match="precision"):
        g.define(source, inputs, "lost")
    g, inputs, (a, b) = _graph(True)
    joined = t.Defn(formula(co("add", a, b)))
    with pytest.raises(DerivationError, match="nonzero constant scale"):
        g.define(joined, inputs, "lost")
    assert "lost" not in g.tensors


def test_shared_scalar_under_a_constant_has_the_same_distributed_start():
    def coefficients(distributed):
        g, inputs, (x, y) = _graph(True)
        w, two = t.Param(()), t.Const((), 2.)
        body = (co("add", co("mul", x, y), co("mul", co("mul", x, w), two)) if distributed
                else co("mul", x, co("add", y, co("mul", w, two))))
        start = len(g.ops)
        out = g.define(t.Defn(co("add", body, w)), inputs, "action")
        _execute(inputs, g.ops[start:], lambda a, b, weight: a * (b + weight * 2) + weight)
        return _coefficients(g, out)

    assert coefficients(False) == coefficients(True)


@pytest.mark.parametrize("formula", [
    lambda x, c: co("add", c, x),
    lambda x, c: co("sub", x, co("neg", c)),
    lambda x, c: co("neg", co("sub", co("neg", x), c)),
])
def test_tiny_translation_respelling(formula):
    g, inputs, (x,) = _graph(False)
    start = len(g.ops)
    y = g.define(t.Defn(formula(x, t.Const((), 1e-8))), inputs, "shift")
    _execute(inputs, g.ops[start:], lambda u: u + 1e-8, atol=0, rtol=0)
    ref, (source,), _ = _graph(False)
    assert _coefficients(g, y) == _coefficients(ref, ref.offset(source, "shift", value=1e-8))


def test_a_shared_shift_cannot_be_a_vanishing_gain():
    g, inputs, (x,) = _graph(False)
    c = t.Const((), 1e-8)
    with pytest.raises(DerivationError, match="precision|nonzero"):
        g.define(t.Defn(co("add", co("mul", x, c), c)), inputs, "lost")
    assert "lost" not in g.tensors


def test_a_vanishing_shift_after_a_zero_join_cannot_open_an_update_path():
    from tensor_engine.onset import onset
    g, inputs, (x, y) = _graph(True)
    z = torch.ones(8, dtype=torch.float16, requires_grad=True)
    zero = torch.zeros_like(z)
    product = ((zero + zero) + 1e-8) * z
    assert torch.equal(torch.autograd.grad(product.sum(), z)[0], zero)
    out = g.define(t.Defn(co("add", co("add", x, y), t.Const((), 1e-8))), inputs, "shift")
    g.loss(g.linear(g.mul(out, g.tensors["lift"], "product"), g.dim("out"), "head"))
    with pytest.raises(DerivationError, match="uniform-input onset"):
        onset(g, zero={"a", "b"})


def test_tiny_shift_cannot_supply_a_shrinking_intercept():
    g, (h,), (x,) = _graph(False)
    small = g.scale(h, Mono.of(width=-1), "small")
    shifted = g.define(t.Defn(co("add", x, t.Const((), 1e-8))), [small], "shift")
    g.loss(g.linear(shifted, g.dim("out"), "head"))
    with pytest.raises(DerivationError, match="nonshrinking"):
        derive_for(g, ADAM)


def test_tiny_closed_shift_cannot_override_copied_support():
    g, (h,), _ = _graph(False)
    pair = g.dim("pair", base_size=2)
    logits = g.expand(h, (*h.dims, pair), "copies", new=(len(h.dims),))
    prob = g.feature_softmax(logits, pair, "prob")
    x = t.Input((t.B, t.P, *t.features(prob.dims)), 0)
    c = t.Const((), 1e-8)
    expr = co("add", co("sub", x, t.Const((), .5)), co("sub", c, c))
    out = g.define(t.Defn(expr), [prob], "center")
    g.loss(g.linear(out, g.dim("out"), "head"))
    # Copied logits give 1/2 identically, so the readout cannot have a live update.
    with pytest.raises(DerivationError, match="uniform-input onset"):
        derive_for(g, ADAM)


def test_closed_shifts_after_a_join_share_the_same_support_obligation():
    c = t.Const((), 1e-8)
    twice = co("add", c, c)
    for formula in (lambda j: co("add", j, t.Const((), 2e-8)), lambda j: co("add", j, twice),
                    lambda j: co("sub", j, co("neg", twice))):
        g, inputs, (x, y) = _graph(True)
        expr = formula(co("add", x, y))
        start = len(g.ops)
        out = g.define(t.Defn(expr), inputs, "shift")
        _execute(inputs, g.ops[start:], lambda a, b: (a + b) + 2e-8, atol=0, rtol=0)
        g.loss(g.linear(out, g.dim("out"), "head"))
        with pytest.raises(DerivationError, match="uniform-input onset"):
            derive_for(g, ADAM)


def test_shared_tiny_translation_feeding_distinct_readers():
    g, inputs, (x,) = _graph(False)
    shift = co("add", x, t.Const((), 1e-8))
    # One shifted source feeds both a cubic and a linear path; it cannot be
    # treated as a harmless terminal translation in a nonlinear composition.
    out = co("sub", co("pow", shift, t.Const((), 3)), shift)
    with pytest.raises(DerivationError, match="precision"):
        g.define(t.Defn(out), inputs, "nonlinear")
    assert "nonlinear" not in g.tensors


def test_split_shift_cancellation_cannot_mark_a_zero_readout_live():
    from types import SimpleNamespace
    g, inputs, (x,) = _graph(False)
    h, = inputs
    shift = g.define(t.Defn(co("add", x, t.Const((), 1e-8))), inputs, "shift")
    y = g.add(shift, g.scale(h, Mono(), "negative", base_factor=-1.), "cancel")
    g.loss(g.linear(y, g.dim("out"), "head"))
    a = torch.ones(1, 1, 8, dtype=torch.float16)
    w = torch.ones_like(a, requires_grad=True)
    shifted = of(shift.producer).run(shift.producer, [a], None, SimpleNamespace(dtype=a.dtype))
    assert not torch.autograd.grad(((shifted - a) * w).sum(), w)[0].any()
    with pytest.raises(DerivationError, match="precision.*join"):
        derive_for(g, ADAM)


def test_cast_cancellation_cannot_certify_dilation_before_a_norm():
    from types import SimpleNamespace
    g, (h,), (x,) = _graph(False)
    gain = g.gain(h, "gain", ())
    c, d = (t.Const((), 2. ** k) for k in (-25, -24))
    expr = co("add", x, co("sub", co("add", c, c), d))
    out = g.define(t.Defn(expr), [gain], "shift")
    g.loss(g.linear(g.norm(out, "norm", gain=False, eps=0.), g.dim("out"), "head"))
    value = torch.zeros(1, 1, 8, dtype=torch.float16)
    assert of(out.producer).run(out.producer, [value], None, SimpleNamespace(dtype=value.dtype)).ne(0).all()
    with pytest.raises(DerivationError, match="exact dilation law"):
        derive_for(g, ADAM)


@pytest.mark.parametrize("negative", [False, True])
def test_halfway_shift_after_a_zero_join(negative):
    from tensor_engine.onset import onset
    g, inputs, (x, y) = _graph(True)
    c = 2. ** -25 + 2. ** -51
    assert torch.tensor(c, dtype=torch.float32).half().item() == 0
    shift = t.Const((), c)
    if negative:
        shift = co("neg", shift)
    out = g.define(t.Defn(co("add", co("add", x, y), shift)), inputs, "shift")
    g.loss(g.linear(out, g.dim("out"), "head"))
    with pytest.raises(DerivationError, match="uniform-input onset"):
        onset(g, zero={"a", "b"})


@pytest.mark.parametrize("expr,reference", [
    # The signed area of two unit vectors is sin(c); rounding the phase away collapses the pair.
    (lambda x, c: co("sub", co("mul", co("sin", co("add", x, c)), co("cos", x)),
                     co("mul", co("cos", co("add", x, c)), co("sin", x))),
     lambda x, c: (x + c).sin() * x.cos() - (x + c).cos() * x.sin()),
    (lambda x, c: co("sub", co("sqrt", co("add", co("sq", x), c)), co("abs", x)),
     lambda x, c: (x.square() + c).sqrt() - x.abs()),
    (lambda x, c: co("sub", co("mul", x, co("sigmoid", co("sub", x, c))), co("mul", x, co("sigmoid", x))),
     lambda x, c: x * torch.sigmoid(x - c) - x * torch.sigmoid(x)),
])
def test_lost_shift_cannot_certify_a_nonlinear_difference(expr, reference):
    g, inputs, (x,) = _graph(False)
    a = torch.tensor([.5, 1.], dtype=torch.float64)
    assert reference(a, 1e-8).ne(0).all() and not reference(a.half(), 1e-8).any()
    with pytest.raises(DerivationError, match="precision|chart|support"):
        g.define(t.Defn(expr(x, t.Const((), 1e-8))), inputs, "gap")
