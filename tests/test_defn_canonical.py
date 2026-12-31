"""A respelling must give the same coefficient problem, not merely a readable graph."""
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import ADAM, DerivationError, Graph, Mono, core, derive_for, parameterize
from tensor_engine.assumptions import CLOSED_ARITHMETIC
from tensor_engine.defn import term as t
from tensor_engine.defn.canonical import canonical
from tensor_engine.defn.reads import valued
from tensor_engine.defn.run import interpret
from tensor_engine.defn.term import co
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives import of
from tensor_engine.torch_ops import Context
from tests.cached import cache


def c(q):
    return t.Const((), q)


def _rms(x, variant):
    square = co("mul", x, x) if variant == "rms_xx" else co("sq", x)
    ms = t.red("mean", x.labels[-1:], square)
    eps = c(1e-6)
    v = co("add", eps, ms) if variant == "rms_eps_first" else co("add", ms, eps)
    if variant == "rms_div":
        return co("div", x, co("sqrt", v))
    inv = co("rsqrt", v)
    return co("mul", inv, x) if variant == "rms_inverse_first" else co("mul", x, inv)


def _pair(g, xs, case):
    x, *rest = [t.Input((t.B, t.P, *t.features(a.dims)), i) for i, a in enumerate(xs)]
    if case.startswith("rms"):
        return _rms(x, case), lambda: g.norm(xs[0], "probe", gain=False, eps=1e-6)
    if case.startswith("linear"):
        j = x.labels[-1]
        i = t.feature(j.dim, "/out")
        args = (x, t.Param((j, i))) if case == "linear_transpose" else (t.Param((i, j)), x)
        return t.ein((*x.labels[:-1], i), *args), lambda: g.linear(xs[0], xs[0].dims, "probe")
    if rest:
        y, = rest
        if case == "quarter_skip":
            out = co("add", co("div", x, c(4)), y)
            return out, lambda: g.add(xs[1], g.scale(xs[0], Mono(), "probe_0", base_factor=.25), "probe")
        return co("add", *((x, y) if case == "residual_ab" else (y, x))), lambda: g.add(*xs, "probe")
    if case == "half_gain":
        # Match the reference gain's initialization; a draw now allocates its own broadcast storage.
        return (co("mul", c(.5), co("mul", x, t.Param(x.labels[-1:], start=t.Start.ONES))),
                lambda: g.scale(g.gain(xs[0], "probe_0", xs[0].dims), Mono(), "probe", base_factor=.5))
    variants = {"half_mul": co("mul", x, c(.5)), "half_left": co("mul", c(.5), x),
                "half_div": co("div", x, c(2)), "nested": co("mul", co("mul", c(.25), x), c(2))}
    return variants[case], lambda: g.scale(xs[0], Mono(), "probe", base_factor=.5)


def _expanded(ops, values, y, w=None):
    ctx = Context(lambda d: d.base_size, lambda d: d.base_size, lambda op: op.attrs.get("base_factor", 1.),
                  lambda op: 1., lambda op: 1., lambda op: 1, {}, dtype=next(iter(values.values())).dtype)
    for op in ops:
        values[op.output] = of(op).run(op, [values[x] for x in op.inputs], w if op.param else None, ctx)
    return values[y]


def _execution(case, source, xs, ops, y):
    rng = torch.Generator().manual_seed(7)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64, requires_grad=True)

    values = {a: sample(2, 3, 8) for a in xs}
    params = [x for x in t.walk(source) if isinstance(x, t.Param)]
    w = sample(*(l.dim.base_size for l in params[0].labels)) if params else None
    args = list(values.values())
    expected = interpret(t.Defn(source), None, args, w, SimpleNamespace(dtype=torch.float64))
    actual = _expanded(ops, values, y, w.mT if case == "linear_transpose" else w)
    torch.testing.assert_close(actual, expected)
    if w is not None:
        args.append(w)
    seed = sample(*actual.shape)
    for u, v in zip(torch.autograd.grad(actual, args, seed), torch.autograd.grad(expected, args, seed), strict=True):
        torch.testing.assert_close(u, v)


def _coefficients(case, define):
    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    h = g.linear(g.input("x", g.dim("features", base_size=4), encoding="dense"), d, "lift")
    xs = [g.linear(h, d, k) for k in ("a", "b")] if case in ("residual_ab", "residual_ba", "quarter_skip") else [h]
    source, reference = _pair(g, xs, case)
    start = len(g.ops)
    y = g.define(t.Defn(source), xs, "probe") if define else reference()
    if define:
        _execution(case, source, xs, g.ops[start:], y)
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    result = derive_for(g, ADAM)
    assert not result.unsettled and not result.issues and not result.unsound
    rules = parameterize(result, ADAM)
    assert set(rules) == set(g.params) and all(not r.refused for r in rules.values())
    return {k: (r.init_std, r.multiplier, r.lr) for k, r in rules.items()}, result.numeric_scales


@cache
def _reference(case):
    return _coefficients(case, False)


# Solve the identical shipped graph only once per family of respellings.
@pytest.mark.parametrize("case, reference", [
    pytest.param(case, family[0], id=case)
    for family in (
        ("rms_user", "rms_div", "rms_eps_first", "rms_xx", "rms_inverse_first"),
        ("half_mul", "half_div", "half_left", "nested"),
        ("residual_ab", "residual_ba"), ("linear_transpose", "linear_weight_first"),
        ("quarter_skip",), ("half_gain",),
    )
    for case in family
])
def test_coefficients(case, reference):
    assert _coefficients(case, True) == _reference(reference)


X, Y = (t.Input((t.B, t.P), i) for i in range(2))
ROOT = co("sqrt", Y)


@pytest.mark.parametrize("expr", [
    co("neg", X), co("add", X, co("neg", Y)), co("mul", X, X),
    *(co("pow", X, c(n)) for n in (2, .5, -.5, -1)),
    co("reciprocal", ROOT), co("div", c(1), ROOT), co("div", X, ROOT), co("div", X, c(3)),
    co("mul", c(3), co("mul", X, c(2))), *(co(fn, Y, X) for fn in ("mul", "add", "min", "max")),
    t.ein((t.B,), Y, X), co("mul", co("mul", X, c(2)), t.Param((t.P,))),
    co("mul", X, co("mul", c(2), t.Param((t.P,)))),
    t.red("sum", (t.P,), co("mul", X, t.Param((t.P,)))),
])
def test_normal_form_execution(expr):
    rng = torch.Generator().manual_seed(7)
    xs = [torch.rand(3, 5, generator=rng, dtype=torch.float64) + .1 for _ in range(2)]
    w = torch.randn(5, generator=rng, dtype=torch.float64)

    def run(out):
        return interpret(t.Defn(out), None, xs, w, SimpleNamespace(dtype=w.dtype))

    torch.testing.assert_close(run(canonical(expr)), run(expr))


def test_shared_diamond_and_zero_slope():
    x = co("sqrt0", X)
    for _ in range(20):
        x = co("add", x, x)
    out = canonical(x)
    for _ in range(20):
        assert out.args[0] is out.args[1]
        out = out.args[0]
    assert out.fn == "sqrt0"


@pytest.mark.parametrize("fn", ["div", "sq", "sqrt0"])
def test_core_against_torch(fn):
    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    op = g.scale(x, Mono(), "scale").producer
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    left, right = {"div": (co("div", a, c(2)), co("mul", c(.5), a)),
                   "sq": (co("mul", a, a), co("sq", a)),
                   "sqrt0": (co("sqrt0", a), co("sqrt", a))}[fn]
    data = torch.arange(8, dtype=torch.float64, requires_grad=True).view(1, 2, 4)

    def run(out):
        y = interpret(t.Defn(out), op, [data], None, SimpleNamespace(dtype=data.dtype))
        return y, torch.autograd.grad(y.sum(), data)[0]

    def wire(out):
        return valued(op, t.Defn(out), "", axes=a.labels)[0]

    assert core.available()
    assert core.equivalent(wire(left), wire(right)) == all(torch.equal(u, v) for u, v in zip(run(left), run(right)))


def test_no_core_requires_exact_spelling(monkeypatch):
    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    monkeypatch.setattr(core, "available", lambda: False)
    with pytest.raises(DerivationError, match="same computation"):
        g.define(t.Defn(_rms(a, "rms_div")), [x], "refused")
    assert not g.ops
    assert g.define(t.Defn(_rms(a, "rms_user")), [x], "exact").dims == x.dims


def test_a_wrong_proposal_cannot_replace_the_source(monkeypatch):
    from tensor_engine.defn import rules

    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    monkeypatch.setattr(rules, "canonical", lambda out, **kw: co("mul", a, c(.25)))
    with pytest.raises(DerivationError, match="same computation"):
        g.define(t.Defn(co("div", a, c(2))), [x], "wrong")
    assert not g.ops


def test_closed_scales_match_literals(monkeypatch):
    from tensor_engine.defn.closed import fold_closed
    from tests.generality_probes import Probe, half_softmax, temperature
    from tests.test_generality import run

    def scaled(x):
        return t.softmax(co("div", x, co("exp", co("log", c(2.)))), x.labels[-1])

    assert core.available()
    assert run(Probe(scaled, temperature, shipped=half_softmax)) is None
    unit = co("log", co("log", co("exp", co("exp", c(1.)))))
    three = co("log", co("exp", c(3.)))
    assert run(Probe(lambda x: co("mul", co("mul", x, unit), three), lambda x: 3*x,
                     shipped=lambda g, x: g.scale(x, Mono(), "probe", base_factor=3.))) is None
    monkeypatch.setattr(core, "_LIB", None)
    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    for source in (scaled(a), co("mul", co("mul", a, unit), three)):
        assert fold_closed(source) is source
        with pytest.raises(DerivationError, match=core.UNAVAILABLE.name):
            g.define(t.Defn(source), [x], "refused")
        assert not g.ops


def test_unproved_constant_is_not_a_scale():
    from tensor_engine.defn.closed import fold_closed

    assert core.available()
    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    factors = (
        co("log", c(1.)), co("sin", c(torch.pi)), co("exp", co("log", c(-2.))),
        co("exp", co("log", t.red("mean", a.labels, a))),  # scalar, not closed
    )
    for factor in factors:
        source = co("div", a, factor)
        assert fold_closed(source) is source
        with pytest.raises(DerivationError, match="scalar chart|precision|denominator"):
            g.define(t.Defn(source), [x], "refused")
        assert not g.ops
    assert CLOSED_ARITHMETIC not in g.stated


def test_closed_value_is_platform_independent():
    from tensor_engine.defn.canonical import number
    from tensor_engine.defn.closed import fold_closed

    assert core.available()
    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    # exp(20) overflows float16 and exp(log(4)) rounds in bfloat16: the proved value, not the kernel, is folded.
    for factor, value in ((co("log", co("exp", c(20.))), 20.), (co("exp", co("log", c(4.))), 4.)):
        folded = fold_closed(co("div", a, factor))
        assert type(folded.args[1]) is t.Const and number(folded.args[1]) == value
    g.define(t.Defn(co("div", a, c(3.))), [x], "plain")
    assert CLOSED_ARITHMETIC not in g.stated
    y = g.define(t.Defn(co("div", a, co("log", co("exp", c(20.))))), [x], "folded")
    g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
    assert CLOSED_ARITHMETIC in derive_for(g, ADAM).stated


def test_closed_substitution_checks_original_constructors_and_axes():
    class UnknownStop(t.Stop):
        pass

    assert core.available()
    g = Graph()
    x = g.input("x", g.dim("d", base_size=4), encoding="dense")
    a = t.Input((t.B, t.P, *t.features(x.dims)), 0)
    z = co("div", a, co("exp", co("log", c(2.))))
    shift = UnknownStop(t.red("max", a.labels[-1:], z))
    e = co("exp", co("sub", z, shift))
    with pytest.raises(DerivationError, match="execution law for this constructor"):
        g.define(t.Defn(co("div", e, t.red("sum", a.labels[-1:], e))), [x], "refused")
    assert not g.ops
    invalid = t.Red(a.labels, "mean", (t.P,), z, groups=2)
    with pytest.raises(DerivationError, match="labelled axes"):
        g.define(t.Defn(invalid), [x], "unplaced")
    assert not g.ops
def test_row_equivalence_requires_the_same_fibre_and_exponential():
    g = Graph()
    d = g.dim("d", base_size=4)
    h = g.input("x", (d, d), encoding="dense")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    other, axis = x.labels[-2:]
    e = co("exp", x)
    shifted = co("sub", x, t.red("mean", (axis,), x))

    def norm(z):
        a = co("exp", z)
        return co("div", a, t.red("sum", (axis,), a))

    for bad in (norm(co("sub", x, x)),
                norm(co("sub", x, t.red("sum", (other,), x))),
                norm(co("sub", x, t.red("mean", (other,), x))),
                co("div", e, t.red("sum", (axis,), co("exp", shifted))),
                norm(co("div", co("sub", x, t.red("mean", (axis,), x)), x)),
                norm(co("div", x, t.red("sum", (other,), t.softmax(x, axis))))):
        with pytest.raises(DerivationError):
            g.define(t.Defn(bad), (h,), "bad")
    assert g.define(t.Defn(norm(shifted)), (h,), "ok").dims == h.dims


_PRODUCERS = {
    "softmax_bias": lambda x: co("add", x, t.Param(x.labels[-1:])),
    "learned_temperature": lambda x: co("mul", x, t.Param((), start=t.Start.ONES)),
    "softmax_capped": lambda x: co("tanh", x),
}


def _compound(name):
    from dataclasses import replace
    from tests.generality_probes import NOVEL, probabilities
    return replace(NOVEL[name], term=lambda x: probabilities(_PRODUCERS[name](x), shift="mean"))


def test_new_row_equivalences_need_the_core(monkeypatch):
    from tests.test_generality import PROBES
    g = Graph()
    h = g.input("x", g.dim("d", base_size=4), encoding="dense")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    core.clear_cache()
    monkeypatch.setattr(core, "_LIB", None)
    for name in ("softmax_noshift", "softmax_mean_shift", "softmax_live_max",
                 "softmax_temp_hand", "temp_reordered", "temp_inner_simplex", *_PRODUCERS):
        probe = _compound(name) if name in _PRODUCERS else PROBES[name]
        with pytest.raises(DerivationError):
            g.define(t.Defn(probe.term(x)), (h,), name)
    with pytest.raises(DerivationError, match="simplex"):
        g.define(t.Defn(t.red("sum", x.labels[-1:], t.softmax(x, x.labels[-1]))), (h,), "mass")
    with pytest.raises(DerivationError):
        g.define(t.Defn(t.Const(x.labels, 0., like=t.Stop(x))), (h,), "shape")
    with pytest.raises(DerivationError):
        g.define(t.Defn(co("add", t.Const(x.labels, 0., like=x), c(1))), (h,), "ones")
    assert not g.stated
    from tensor_engine import rules
    zero = g.zero(h, "zero").producer
    ctx = SimpleNamespace(assumptions=rules.Assumptions(), saturate=lambda op, value, cap: value.min(cap))
    assert rules.forward(zero, [Mono.of(width=1)], None, ctx) == [Mono()]
    assert rules.forward(zero, [Mono.of(width=-1)], None, ctx) == [Mono.of(width=-1)]


def test_simplex_sum_does_not_step_logits():
    from tensor_engine.assumptions import CHART_LAW, ROW_SLOPE_ARITHMETIC, SPREAD_MEMBERS_DERIVATIVE
    from tensor_engine.parameterization import Status
    from tests.generality_probes import probabilities
    g = Graph()
    d = g.dim("d", width=1, base_size=8)
    k = g.dim("k", base_size=4)
    h = g.linear(g.input("x", g.dim("features", base_size=4), encoding="dense"), (d, k), "W_logits")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    mass = t.red("sum", x.labels[-1:], probabilities(x, shift="mean"))
    start = len(g.ops)
    with pytest.raises(DerivationError, match="simplex"):
        g.define(t.Defn(t.red("sum", mass.over, co("mul", mass.arg, c(2)))), (h,), "scaled_mass")
    assert len(g.ops) == start and not g.stated
    y = g.define(t.Defn(mass), (h,), "mass")
    assert y.dims == (d,)
    z = torch.arange(64., requires_grad=True).reshape(1, 2, 8, 4)
    actual = _expanded(g.ops[start:], {h: z}, y)
    torch.testing.assert_close(actual, torch.ones_like(z[..., 0]))
    assert not actual.requires_grad
    g.loss(g.linear(y, g.dim("classes", base_size=4), "W_out"), CROSS_ENTROPY)
    result = derive_for(g, ADAM)
    assert result.stepped == {"W_out"}
    assert parameterize(result, ADAM)["W_logits"].status is Status.UNSTEPPED
    assert result.stated.count(ROW_SLOPE_ARITHMETIC) == 1
    assert not {CHART_LAW, SPREAD_MEMBERS_DERIVATIVE}.intersection(result.stated)
    # A new definition sees only an input, not a local fixed-root proof.
    p = g.define(t.Defn(mass.arg), (h,), "probabilities")
    with pytest.raises(DerivationError, match="simplex"):
        g.define(t.Defn(t.red("sum", mass.over, x)), (p,), "split_mass")
    regrouped = g.reshape(p, (k, d), "regrouped")
    with pytest.raises(DerivationError, match="simplex"):
        g.feature_reduce(regrouped, (d,), (k,), "regrouped_mass", "sum", (3,), False)


def test_live_max_ties_preserve_source_value_and_pull():
    from tests.generality_probes import probabilities
    g = Graph()
    h = g.input("x", g.dim("d", base_size=4), encoding="dense")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    definition = t.Defn(probabilities(x, shift="max"))
    y = g.define(definition, (h,), "probabilities")
    z = torch.tensor([[[2., -1., 2., 0.]]], dtype=torch.float64, requires_grad=True)
    seed = z.new_tensor([[[3., -2., 1., 4.]]])
    source = interpret(definition, None, [z], None, SimpleNamespace(dtype=z.dtype))
    actual = _expanded(g.ops, {h: z}, y)
    torch.testing.assert_close(actual, source)
    torch.testing.assert_close(torch.autograd.grad(actual, z, seed), torch.autograd.grad(source, z, seed))


def test_simplex_sum_against_copies_needs_a_pull_certificate():
    from tests.generality_probes import probabilities
    g = Graph()
    d, k = g.dim("d", width=1, base_size=8), g.dim("k", base_size=4)
    h = g.linear(g.input("x", d, encoding="dense"), k, "W_logits")
    v = g.input("v", d, encoding="dense")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    value = t.Input((t.B, t.P, *t.features(v.dims)), 1)
    copies = t.move((*x.labels, value.labels[-1]), t.Bc(x.labels[-1], k), value)
    out = t.ein(value.labels, probabilities(x), copies)
    with pytest.raises(DerivationError, match="simplex"):
        y = g.define(t.Defn(out), (h, v), "mix")
        g.loss(g.linear(y, g.dim("classes", base_size=4), "head"), CROSS_ENTROPY)
        derive_for(g, ADAM)


def test_simplex_carrier_stays_outside_charts_when_a_draw_is_lifted():
    from tensor_engine.assumptions import CHART_LAW, ROW_SLOPE_ARITHMETIC
    g = Graph()
    d, k = g.dim("d", base_size=3), g.dim("k", base_size=4)
    h = g.input("x", (d, k), encoding="dense")
    b = g.input("b", d, encoding="dense")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    mass = t.red("sum", x.labels[-1:], t.softmax(x, x.labels[-1]))
    scaled = co("mul", t.Input(mass.labels, 1), t.Param(mass.labels[-1:]))
    g.define(t.Defn(co("add", mass, scaled)), (h, b), "shifted")
    assert ROW_SLOPE_ARITHMETIC in g.stated
    assert all(CHART_LAW not in of(op).stated(op) for op in g.ops)


def test_row_shift_states_real_arithmetic_when_source_rounds_away_a_difference():
    from tensor_engine.assumptions import ROW_SLOPE_ARITHMETIC
    g = Graph()
    h = g.input("x", g.dim("d", base_size=4), encoding="dense")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    definition = t.Defn(t.softmax(co("sub", x, t.red("mean", x.labels[-1:], x)), x.labels[-1]))
    y = g.define(definition, (h,), "probabilities")
    z = torch.tensor([[[-8192., -8192., 0., 1.]]], dtype=torch.float16)
    source = interpret(definition, None, [z], None, SimpleNamespace(dtype=z.dtype))
    actual = _expanded(g.ops, {h: z}, y)
    assert not torch.allclose(actual, source)
    torch.testing.assert_close(actual, z.softmax(-1))
    assert ROW_SLOPE_ARITHMETIC in g.stated


@pytest.mark.parametrize("name", _PRODUCERS)
def test_row_shift_preserves_compound_producer_coefficients(name):
    from tests.test_generality import run
    assert run(_compound(name)) is None


@pytest.mark.parametrize("case,dtype,values", [
    ("repeat", torch.float16, [1.5, 2., 2., 2.]),
    ("mass", torch.float16, [2., 2.25, 2.5, 2.75]),
    ("expand", torch.float16, [512.] * 4),
    ("expand", torch.bfloat16, [-4., -4., 1., 1. + 1/128]),
])
def test_row_offsets_cannot_amplify_a_common_mode(case, dtype, values):
    g = Graph()
    h = g.input("x", g.dim("d", base_size=4), encoding="dense")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    axis = x.labels[-1]
    if case == "repeat":
        logits = x
        for _ in range(10):
            logits = co("add", logits, t.Stop(t.red("max", (axis,), logits)))
    elif case == "mass":
        logits = co("sub", x, co("mul", t.red("sum", (axis,), x), c(256)))
    else:
        logits = co("mul", co("sub", x, t.red("mean", (axis,), x)), c(128))
    source = t.Defn(t.softmax(logits, axis))
    z = torch.tensor([[values]], dtype=dtype, requires_grad=True)
    actual = interpret(source, None, [z], None, SimpleNamespace(dtype=z.dtype))
    collapsed = (z * 128 if case == "expand" else z).softmax(-1)
    assert actual.isfinite().all() and not torch.allclose(actual, collapsed)
    assert not torch.equal(torch.autograd.grad(actual[..., -1], z)[0],
                           torch.autograd.grad(collapsed[..., -1], z)[0])
    with pytest.raises(DerivationError):
        g.define(source, [h], "unsafe")


@pytest.mark.parametrize("dtype", [torch.float64, torch.float16])
def test_row_shifts_do_not_hide_scalar_precision_failures(dtype):
    g = Graph()
    h = g.input("x", g.dim("d", base_size=4), encoding="dense")
    x = t.Input((t.B, t.P, *t.features(h.dims)), 0)
    z = torch.arange(4, dtype=dtype).reshape(1, 1, 4).requires_grad_()
    if dtype == torch.float64:
        source = co("add", x, c(2.**56))
        collapsed = z.softmax(-1)
    else:
        source = x
        for q in (128, 128, 2**-13, 2**-13):
            source = co("mul", source, c(q))
        collapsed = (z * 2**-12).softmax(-1)
    definition = t.Defn(t.softmax(source, x.labels[-1]))
    actual = interpret(definition, None, [z], None, SimpleNamespace(dtype=dtype))
    if dtype == torch.float64:
        assert not torch.allclose(actual, collapsed)
    else:
        assert not torch.equal(torch.autograd.grad(actual[..., 0], z)[0],
                               torch.autograd.grad(collapsed[..., 0], z)[0])
    with pytest.raises(DerivationError, match="precision"):
        g.define(definition, [h], "unsafe")
