"""Bound direction at the reading level (`claims.core.bound_sides`, `Assumptions.without`): a reading its regime-free upper
bound is at most (`upper <= reading`) is upper-free, its regime only attains it; read without the regime it takes that
upper bound, and a reading with none refuses."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, claims, derive_for, parameterize, rules
from tensor_engine.assumptions import (ACTIVATION_ALIGNMENT, BACKWARD_ALIGNMENT, COEFFICIENT_GRADIENT_INDEPENDENCE,
                                       PRODUCT_CHANGE_MOMENTS, TESTED_USE_NONCANCELLATION, Assumptions, Stated)
from tensor_engine.claims.core import LOWER_MARK, bound_sides, reading_at, reading_without, regimes_read, unmarked
from tensor_engine.errors import NoUpperReading
from tensor_engine.primitives import linear
from tensor_engine.exponents import ONE, Mono, axes_carried, mono_max, swept
from tensor_engine.rulelang import DX, G, Var, X, RuleSet, Sum, Under, activation_gains, semantics
from tensor_engine.rules_data import COEFFICIENTS
from tensor_engine.bounds import UPPER, bounds
from tensor_engine.solve import evaluate_resolved, gradient_attainment
from tests.derivation_grid import ASSUMPTIONS, GRAPHS
from tests.rulecheck_differential_shared import growing_shortconv_graph

N = Mono.of(width=1)


def _backward(d, op, marked: bool = True):
    """``op``'s input gradients at the derivation's parameter scales and unit tensor scales (`backward_regimes`'
    reading), with the regimes logged, the sides and the marks (``marked``)."""
    p = d.scales[op.param.name] if op.param is not None else None
    with regimes_read(len(op.inputs)) as regimes, bound_sides(marked) as (sides, marks):
        grads = rules.backward(op, [ONE] * len(op.inputs), ONE, p, ONE if op.has_factor else None, d.assumptions)
    return grads, regimes, sides, marks


def _plain(d, op):
    p = d.scales[op.param.name] if op.param is not None else None
    return rules.backward(op, [ONE] * len(op.inputs), ONE, p, ONE if op.has_factor else None, d.assumptions)


def _sides_by_op(model: str, optimizer, stated: Stated) -> dict:
    """(op, input) -> sides of ``stated``'s readings in each backward of ``model``."""
    d = derive_for(GRAPHS[model](), optimizer, ASSUMPTIONS["default"])
    out = {}
    for op in d.graph.ops:
        for use, free in _backward(d, op)[2]:
            if stated in use.stated:
                out.setdefault((use.op, use.input), set()).add(free)
    return out


def test_an_upper_free_reading_is_marked_and_records_no_upper_use():
    """SGD's aligned grown part (claims.LINEAR_BACKWARD_ALIGNED, `Claim.upper_terms`) is its Frobenius bound: every
    backward-alignment reading is upper-free, tagged with marks naming it at its op and input, and the tags change no
    value. The regime is still logged where read (this step's conservative attribution)."""
    d = derive_for(GRAPHS["mlp2_relu"](), SGD, ASSUMPTIONS["default"])
    checked = 0
    for op in d.graph.ops:
        grads, regimes, sides, marks = _backward(d, op)
        aligned = [(use, free) for use, free in sides if BACKWARD_ALIGNMENT in use.stated]
        assert all(free and (use.op, use.phase) == (op.output.name, "backward") for use, free in aligned)
        tagged = {i for i, g in enumerate(grads) if g is not None and axes_carried(g, LOWER_MARK)}
        assert {use.input for use, _ in aligned} == tagged
        assert {(i, BACKWARD_ALIGNMENT) for i in tagged} <= set(regimes)
        assert {marks[int(axis[len(LOWER_MARK):])].input for i in tagged for axis in axes_carried(grads[i], LOWER_MARK)
                } == tagged
        assert [None if g is None else unmarked(g) for g in grads] == _plain(d, op)
        checked += len(tagged)
    assert checked


def test_a_reading_below_its_upper_bound_logs_its_regime_and_records_the_upper_use():
    """Muon's flat update acts min(fan_in, fan_out)/2 below the Frobenius bound (`linear.transposed_gains`): W_h1 (both
    fans grow) uses backward alignment's upper side, logged and recorded, not marked; W_in (fixed fan-in) loses
    nothing, so its reading is upper-free."""
    assert _sides_by_op("mlp2_relu", MUON, BACKWARD_ALIGNMENT) == {("W_in", 0): {True}, ("W_h1", 0): {False}}


def test_a_tested_use_premise_is_a_two_sided_reading_refused_at_the_read():
    """The tested-use conditions under the transposed gains have no upper bound free of them: logged two-sided, and
    read without one the op refuses at the reading (not only the derivation's final check)."""
    assert _sides_by_op("mlp2_relu", ADAM, TESTED_USE_NONCANCELLATION) and all(
        sides == {False} for sides in _sides_by_op("mlp2_relu", ADAM, TESTED_USE_NONCANCELLATION).values())
    with pytest.raises(NoUpperReading, match=f"^linear W_h1: no reading without {TESTED_USE_NONCANCELLATION.name}$"):
        derive_for(GRAPHS["mlp2_relu"](), ADAM, replace(ASSUMPTIONS["default"],
                                                        without=(TESTED_USE_NONCANCELLATION.name,)))


@pytest.mark.parametrize("model, optimizer", [("transformer", ADAM), ("attn_plain", ADAM)])
def test_the_sides_do_not_depend_on_the_marks(model, optimizer):
    """A comparison reads its terms without nested marks: the sides are the same with marks on and off."""
    d = derive_for(GRAPHS[model](), optimizer, ASSUMPTIONS["default"])
    for op in d.graph.ops:
        assert _backward(d, op, True)[2] == _backward(d, op, False)[2]


def test_a_comparison_inside_a_sweep_answers_on_every_ray():
    """Inside a swept step (`exponents.swept`) the upper bound's comparison is no read of the slices: a gradient
    growing along the swept axis, below its upper bound there, is two-sided, not refused (`NotUniform`)."""
    graph = GRAPHS["mlp2_relu"]()
    op = next(op for op in graph.ops if op.kind == "linear")
    regime = Stated("test sweep regime", "a premise of the test rule")
    rs = RuleSet("test", forward=X, delta=DX, backward=(Under((regime,), G, over=X, upper=Sum(G, G)),))
    g = Mono.of(s=1)
    with swept(["s"]), bound_sides() as (sides, _):
        assert semantics.backward(rs, op, [N], g, None, None, Assumptions()) == [g]
    assert [(use.op, free) for use, free in sides] == [(op.output.name, False)]


def _rules(d) -> tuple:
    return ({name: (r.sigma, r.mu, r.activation) for name, r in d.params.items()}, dict(d.factors))


def _sides(model: str, optimizer, assumptions, stated: Stated) -> set[bool]:
    with bound_sides() as (sides, _):
        derive_for(GRAPHS[model](), optimizer, assumptions)
    return {free for use, free in sides if stated in use.stated}


def test_without_reads_the_upper_bound_where_the_upper_side_is_used():
    """Independent activations (beta values) read attention's sums below the aligned gain: without activation alignment
    every such reading takes the aligned gain, which is the derivation at aligned activations, and differs from the
    maximal one."""
    a = ASSUMPTIONS["indep_act_beta_half"]
    assert False in _sides("attn_plain", ADAM, a, ACTIVATION_ALIGNMENT)
    maximal = derive_for(GRAPHS["attn_plain"](), ADAM, a)
    safe = derive_for(GRAPHS["attn_plain"](), ADAM, replace(a, without=(ACTIVATION_ALIGNMENT.name,)))
    assert ACTIVATION_ALIGNMENT in maximal.stated and ACTIVATION_ALIGNMENT not in safe.stated
    assert _rules(safe) != _rules(maximal)
    assert _rules(safe) == _rules(derive_for(GRAPHS["attn_plain"](), ADAM, replace(a, activation_alignment="aligned")))


def test_without_changes_nothing_where_every_reading_is_upper_free():
    """At aligned activations every activation-alignment reading is its own upper bound: the rule is the same without
    it, and no longer states it."""
    a = ASSUMPTIONS["default"]
    assert _sides("transformer", ADAM, a, ACTIVATION_ALIGNMENT) == {True}
    maximal = derive_for(GRAPHS["transformer"](), ADAM, a)
    safe = derive_for(GRAPHS["transformer"](), ADAM, replace(a, without=(ACTIVATION_ALIGNMENT.name,)))
    assert ACTIVATION_ALIGNMENT in maximal.stated and ACTIVATION_ALIGNMENT not in safe.stated
    assert _rules(safe) == _rules(maximal)


@pytest.mark.parametrize("model, optimizer, name", [("mlp2_relu", SGD, "random backward independence"),
                                                    ("attn_plain", ADAM, "values-gradient independence")])
def test_without_refuses_a_reading_with_no_upper_bound_free_of_it(model, optimizer, name):
    """A claim's regime with no `upper_terms`, an `Under` with no `upper`: no reading free of it."""
    with pytest.raises(NoUpperReading, match="no reading without"):
        derive_for(GRAPHS[model](), optimizer, replace(ASSUMPTIONS["default"], without=(name,)))


def test_without_names_only_stated_assumptions():
    with pytest.raises(ValueError, match="must name stated assumptions"):
        Assumptions(without=("no such assumption",))


def test_a_claims_upper_terms_bound_it_without_its_regime():
    """Of a claim whose term 0 bounds without its regime, a reading of term 0 alone is upper-free and read without the
    regime logs nothing; a reading of both terms uses the regime's upper side, and without it refuses."""
    regime = Stated("test regime", "attains term 0")
    claim = replace(claims.COEFFICIENT_GRADIENT, regime=regime, upper_terms=(0,))
    inputs = dict(grad=ONE, count=N, mean=ONE, noise=ONE, factor=ONE)
    with reading_at("op", "delta"), regimes_read(None) as regimes, bound_sides(True) as (sides, marks):
        (bound,) = claim.restricted((0,)).exponent(**inputs)
        both = claim.exponent(**inputs)
    assert regimes == [(None, regime)] * 2 and [free for _, free in sides] == [True, False]
    assert len(marks) == 1 and marks[0].op == "op" and axes_carried(bound, LOWER_MARK) == {f"{LOWER_MARK}0"}
    assert both == claims.COEFFICIENT_GRADIENT.exponent(**inputs)
    with reading_without(frozenset({regime.name})), regimes_read(None) as regimes, bound_sides(True) as (sides, marks):
        assert claim.restricted((0,)).exponent(**inputs) == claims.COEFFICIENT_GRADIENT.restricted((0,)).exponent(
            **inputs)
        with pytest.raises(NoUpperReading):
            claim.exponent(**inputs)
    assert regimes == [] and sides == [] and marks == []
    with bound_sides() as (sides, _), pytest.raises(RuntimeError, match="outside a rule"):
        claim.restricted((0,)).exponent(**inputs)
    with pytest.raises(ValueError, match="without a regime"):
        replace(claims.COEFFICIENT_GRADIENT, upper_terms=(0,))


# ----- the upper bounds, numerically: random and attaining operands at growing sizes --------------------------------

SIZES = (16, 128, 1024)


def _at(reading: list, size: int) -> float:
    """The engine's reading (terms over `N`) at width ``size``."""
    return mono_max(reading).value({"width": size})


def _rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


@pytest.mark.parametrize("size", SIZES)
def test_the_frobenius_upper_bounds_any_transposed_action(size):
    """rms(W^T g) <= fan_out rms(W) rms(g) (claims.LINEAR_BACKWARD_ALIGNED's reading with grown, g, factor at 1:
    `upper_terms`, `linear.transposed_gains`' upper): Gaussian, sign and flat W, and the aligned W = g x^T attaining it."""
    rng = np.random.default_rng(size)
    bound = _at(claims.LINEAR_BACKWARD_ALIGNED.exponent(grown=ONE, fan_out=N, g=ONE, factor=ONE), size)
    g, x = rng.standard_normal(size), rng.standard_normal(32)
    gaussian = rng.standard_normal((size, 32))
    flat = np.linalg.qr(rng.standard_normal((size, 32)))[0]
    for w in (gaussian, np.sign(gaussian), flat, np.outer(g, x)):
        assert _rms(w.T @ g) <= bound * _rms(w) * _rms(g) * (1 + 1e-9)
    assert _rms(np.outer(g, x).T @ g) == pytest.approx(bound * _rms(np.outer(g, x)) * _rms(g), rel=1e-9)


@pytest.mark.parametrize("claim", [claims.COEFFICIENT_GRADIENT, claims.ATTEND_BACKWARD_PROBS, claims.SHORTCONV_WINDOW])
@pytest.mark.parametrize("size", SIZES)
def test_the_aligned_reading_bounds_any_contraction(claim, size):
    """|sum_c g_c v_c| <= K rms(g) rms(v) (Cauchy-Schwarz): the aligned reading of the coefficient gradients (mean at
    v's scale) and the coherent window term, at unit scales, bounds independent, anti-correlated and sparse operands and
    is attained by v = g."""
    rng = np.random.default_rng(size)
    names = {name for term in claim.terms for name, _ in term}
    count = "taps" if "taps" in names else "count"
    reading = claim.exponent(**{name: N if name == count else ONE for name in names})
    bound = _at(reading if claim is not claims.SHORTCONV_WINDOW else reading[:1], size)
    g = rng.standard_normal(size)
    sparse = np.where(np.arange(size) < 3, rng.standard_normal(size), 0.0)
    for v in (rng.standard_normal(size), -g + 0.1 * rng.standard_normal(size), sparse, g):
        assert abs(g @ v) <= bound * _rms(g) * _rms(v) * (1 + 1e-9)
    assert abs(g @ g) == pytest.approx(bound * _rms(g) ** 2, rel=1e-9)


@pytest.mark.parametrize("size", SIZES)
def test_the_aligned_gain_bounds_any_sum(size):
    """|sum_k x_k| <= K rms(x) (`rules.sum_gains` aligned, `activation_gains`' upper): attained by equal terms."""
    rng = np.random.default_rng(size)
    bound = _at(rules.sum_gains(N, "aligned"), size)
    for x in (rng.standard_normal(size), np.abs(rng.standard_normal(size)), np.ones(size)):
        assert abs(x.sum()) <= bound * _rms(x) * (1 + 1e-9)
    assert np.ones(size).sum() == pytest.approx(bound, rel=1e-9)


def test_a_regime_declaration_is_no_reading():
    """hdit's norms declare their regime reads on unit scales (`semantics.regime_reads`, read by the graph's canonical
    classes): no side is logged there, so the derivation runs in a `bound_sides` block and derives the same rule."""
    with bound_sides() as (sides, _):
        sided = derive_for(GRAPHS["hdit"](), SGD, ASSUMPTIONS["default"])
    assert sides and _rules(sided) == _rules(derive_for(GRAPHS["hdit"](), SGD, ASSUMPTIONS["default"]))


def _coefficients(d, optimizer) -> dict:
    return {(name, c): getattr(rule, c) for name, rule in parameterize(d, optimizer).items() for c in COEFFICIENTS}


# moves: a regression pin of which assumptions move a coefficient here (the invariants hold whatever it is)
@pytest.mark.parametrize("model, optimizer, assumptions, moves", [
    ("attn_plain", ADAM, "indep_act_beta_half", {ACTIVATION_ALIGNMENT.name}),
    ("mlp2_relu", MUON, "default", {BACKWARD_ALIGNMENT.name}), ("transformer", ADAM, "default", set()),
    ("transformer", SGD, "init_grads", {COEFFICIENT_GRADIENT_INDEPENDENCE.name})])
def test_the_safe_rule_differs_only_where_an_upper_side_is_used_and_the_maximal_rule_fails_without_it(
        model, optimizer, assumptions, moves):
    """Of every assumption a reading of the derivation rests on, the rule without it (`Derivation.safe_rule`) moves a
    coefficient only if `upper_uses` names it. The maximal scales evaluated without it violate a row (or do not settle)
    exactly where the safe scales differ; where they agree, that evaluation's gradients are the safe rule's, which
    the coefficients moved (eps, a gradient-linear lr) are read off."""
    with bound_sides() as (sides, _):
        d = derive_for(GRAPHS[model](), optimizer, ASSUMPTIONS[assumptions])
    maximal, uses = _coefficients(d, optimizer), d.upper_uses()

    def evaluated(a):
        return evaluate_resolved(d.graph, d.scales, a, d.evaluated_factors, unsettled=True)

    base = evaluated(d.assumptions)
    moved = set()
    for name in sorted({s.name for use, _ in sides for s in use.stated}):
        try:
            safe = d.safe_rule(name)
        except NoUpperReading:
            continue
        assert name not in {s.name for s in safe.stated}
        if _coefficients(safe, optimizer) == maximal:
            continue
        moved.add(name)
        without = evaluated(replace(d.assumptions, without=(name,)))
        violated = not without.settled or bool(set(without.issues) - set(base.issues))
        assert violated == (_rules(safe) != _rules(d))
        if not violated:
            assert {p: r.grad for p, r in safe.params.items()} == {p: r.grad for p, r in without.params.items()}
    assert moved <= set(uses)
    assert moved == moves


def test_upper_uses_are_the_derivations_own_two_sided_readings():
    """`upper_uses` re-runs the derivation's call inside `bound_sides`: exactly the readings a derive logs two-sided
    (none replayed from a memo), by assumption."""
    with bound_sides() as (sides, _):
        d = derive_for(GRAPHS["attn_plain"](), ADAM, ASSUMPTIONS["indep_act_beta_half"])
    logged = {}
    for use, upper_free in sides:
        for stated in () if upper_free else use.stated:
            logged.setdefault(stated.name, set()).add(use)
    assert logged and {name: set(uses) for name, uses in d.upper_uses().items()} == logged


def test_an_upper_use_without_an_assumption_free_reading_derives_no_safe_rule():
    """Of transformer/adam's two-sided readings, random backward independence has no upper bound free of it:
    `safe_rule` raises, each time afresh from its memo."""
    d = derive_for(GRAPHS["transformer"](), ADAM, ASSUMPTIONS["default"])
    name = "random backward independence"
    assert name in d.upper_uses()
    errors = []
    for _ in range(2):
        with pytest.raises(NoUpperReading) as error:
            d.safe_rule(name)
        errors.append(error.value)
    assert errors[0] is not errors[1] and str(errors[0]) == str(errors[1])


@pytest.mark.parametrize("model", ["moe", "moe_unnormalized"])
@pytest.mark.parametrize("optimizer", ["muon", "hyperp"])
def test_the_safe_rule_reads_the_upper_bound_alike_on_the_cone_and_its_rays(model, optimizer):
    """Without backward alignment the transposed gains read their Frobenius bound whatever the summed count: a
    routed expert's flat update over growing positions reads above that bound at a fixed fan-out, so reading it only
    where the count grows made the single-axis graphs' gradients differ from the cone's (no certificate)."""
    from tests.derivation_grid import OPTIMIZERS
    d = derive_for(GRAPHS[model](), OPTIMIZERS[optimizer], ASSUMPTIONS["default"])
    safe = d.safe_rule(BACKWARD_ALIGNMENT.name)
    assert safe.settled and BACKWARD_ALIGNMENT not in safe.stated


def test_the_safe_rule_states_the_premises_of_the_upper_it_reads():
    """The window's Cauchy-Schwarz upper reads one inner product tensor-wide (`Under.upper_rests_on`): the base rule
    still states activation alignment, so its upper replaces no reading and product change moments is not stated (no
    other part of this graph rests on it); the rule without activation alignment reads the upper and states it."""
    d = derive_for(growing_shortconv_graph(), SGD, ASSUMPTIONS["default"])
    assert PRODUCT_CHANGE_MOMENTS not in d.stated
    assert PRODUCT_CHANGE_MOMENTS in d.safe_rule(ACTIVATION_ALIGNMENT.name).stated


def test_an_upper_free_cauchy_schwarz_reading_logs_its_premises_two_sided():
    """At aligned activations the window readings are their own upper bound (upper-free), yet log the bound's premise
    as a two-sided reading; the derivation does not state it."""
    with bound_sides() as (sides, _):
        d = derive_for(growing_shortconv_graph(), SGD, ASSUMPTIONS["default"])
    assert {(use.op, use.phase, free) for use, free in sides if PRODUCT_CHANGE_MOMENTS in use.stated} == {
        ("conv", "backward", False), ("conv", "delta", False)}
    assert PRODUCT_CHANGE_MOMENTS not in d.stated


def test_uppers_that_hold_for_any_reading_log_no_such_premise():
    """Linear's Frobenius upper and `activation_gains`' aligned gain bound by their own algebra, not a tensor-wide
    inner product: neither states or logs product change moments."""
    with bound_sides() as (sides, _):
        d = derive_for(GRAPHS["mlp2_relu"](), SGD, ASSUMPTIONS["default"])
    assert BACKWARD_ALIGNMENT in {s for use, _ in sides for s in use.stated}
    assert PRODUCT_CHANGE_MOMENTS not in {s for use, _ in sides for s in use.stated}
    assert PRODUCT_CHANGE_MOMENTS not in d.stated and PRODUCT_CHANGE_MOMENTS not in d.safe_rule(
        BACKWARD_ALIGNMENT.name).stated
    assert linear.transposed_gains(Var("a"), Var("b")).upper_rests_on == ()
    assert activation_gains(Var("n")).upper_rests_on == ()


def test_reading_without_product_change_moments_refuses_an_upper_that_rests_on_it():
    without = (ACTIVATION_ALIGNMENT.name, PRODUCT_CHANGE_MOMENTS.name)
    with pytest.raises(NoUpperReading, match=f"no reading without {PRODUCT_CHANGE_MOMENTS.name}"):
        derive_for(growing_shortconv_graph(), SGD, replace(ASSUMPTIONS["default"], without=without))


def test_a_coefficient_read_of_a_regime_claim_is_a_two_sided_reading():
    """A coefficient read knows no use of its value: it logs its regime two-sided at the op it is read in, and outside
    a rule it raises like any reading."""
    regime = Stated("test regime", "attains term 0")
    claim = replace(claims.COEFFICIENT_GRADIENT, regime=regime, upper_terms=(0,))
    with reading_at("op", "delta"), bound_sides() as (sides, _):
        claim.coef(0, "grad")
    assert [(use.stated, use.op, use.phase, free) for use, free in sides] == [((regime,), "op", "delta", False)]
    with bound_sides(), pytest.raises(RuntimeError, match="outside a rule"):
        claim.coef(0, "grad")


# ----- an upper read without its assumption: unattained, its premises stated (executed) -----------------------------

def _through(conv: bool) -> Graph:
    """x -> W_in -> W (``conv``: a one-tap shortconv, else a width x width linear) -> W_out: W_in's gradient is W's
    transposed action on W_out's."""
    g = Graph()
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in")), width, "W_in")
    h = g.shortconv(h, g.dim("kernel", base_size=1), "W") if conv else g.linear(h, width, "W")
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    return g


def _grown_backward(d, name: str, grown: Mono) -> Mono:
    """Op ``name``'s input gradient read on a grown part of entry scale ``grown`` alone, at unit g and factor."""
    op = next(op for op in d.graph.ops if op.output.name == name)
    (read,) = rules.backward(op, [ONE], ONE, rules.ParamScales(None, ONE, grown), ONE if op.has_factor else None,
                             d.assumptions)
    return read


@pytest.mark.parametrize("optimizer", [ADAM, SGD])
def test_an_upper_read_without_its_assumption_certifies_no_gradient_attained(optimizer):
    """Without backward alignment W's transposed action reads its Frobenius bound N rms(W) rms(g), which W = I does not
    attain (autograd: rms(W^T g) = rms(g), sqrt(N) below it). The gradients resting on such a read, W_in's (and W's,
    through W_out's bound at its fixed fan-out), are weak, reported upper bounds and stated one-sided; W_out's is
    attained."""
    d = derive_for(_through(conv=False), optimizer, Assumptions(without=(BACKWARD_ALIGNMENT.name,)))
    weak, _ = gradient_attainment(d)
    assert {name for kind, name in weak if kind == "param"} == {"W_in", "W"}
    assert {name for (kind, name), bound in bounds(d, d, "width", False).items()
            if kind == "param" and bound.side == UPPER} == {"W_in", "W"}
    assert sorted(name for name, stated in d.param_stated.items()
                  if any(s.name == "one-sided gradient coefficients" for s in stated)) == ["W", "W_in"]
    reading = _grown_backward(d, "W", Mono.of(width=Fraction(-1, 2)))      # rms(I) = N^-1/2
    torch.manual_seed(0)
    for size in SIZES:
        w, g = torch.eye(size), torch.randn(1, size)
        h = torch.randn(1, size, requires_grad=True)
        torch.nn.functional.linear(h, w).backward(g)
        actual, frobenius = _rms(h.grad.numpy()), size * _rms(w.numpy()) * _rms(g.numpy())
        assert reading.value({"width": size}) == pytest.approx(size * _rms(w.numpy()), rel=1e-6)
        assert actual == pytest.approx(_rms(g.numpy()), rel=1e-6)
        assert actual == pytest.approx(frobenius / size ** 0.5, rel=1e-6)


def test_the_tensorwide_upper_states_its_premises_at_one_tap():
    """A one-tap conv's grown window reads tap x cotangent per channel tensor-wide (`Under.upper_rests_on`), resting on
    product change moments though no growing count is summed: with both peaked on one channel autograd's rms(w g) is
    sqrt(N) at rms(w) = rms(g) = 1, above the read bound 1. Read without backward alignment the premise is stated on
    W_in's gradient; without it too the reading refuses."""
    without = (BACKWARD_ALIGNMENT.name,)
    d = derive_for(_through(conv=True), SGD, Assumptions(without=without))
    assert PRODUCT_CHANGE_MOMENTS in d.stated and PRODUCT_CHANGE_MOMENTS in d.param_stated["W_in"]
    with pytest.raises(NoUpperReading, match=f"no reading without {PRODUCT_CHANGE_MOMENTS.name}$"):
        derive_for(_through(conv=True), SGD, Assumptions(without=without + (PRODUCT_CHANGE_MOMENTS.name,)))
    reading = _grown_backward(d, "W", ONE)
    for size in SIZES:
        peak = torch.zeros(1, size, 1)
        peak[0, 0, 0] = size ** 0.5
        x = torch.randn(1, size, 1, requires_grad=True)
        torch.nn.functional.conv1d(x, peak.reshape(size, 1, 1), groups=size).backward(peak)
        assert _rms(peak.numpy()) == pytest.approx(1.0) and reading.value({"width": size}) == 1
        assert _rms(x.grad.numpy()) == pytest.approx(size ** 0.5, rel=1e-6)
