"""Bound direction at the reading level (`claims.core.lower_marks`, `bound_sides`, `Assumptions.without`): a reading at
most its regime-free upper bound is upper-free, its regime only makes it attained; reading without the regime takes that
upper bound, and a reading with none refuses."""
from dataclasses import replace

import pytest

from tensor_engine import ADAM, MUON, SGD, derive_for, parameterize, rules
from tensor_engine.assumptions import (ACTIVATION_ALIGNMENT, BACKWARD_ALIGNMENT, COEFFICIENT_GRADIENT_INDEPENDENCE,
                                       Stated)
from tensor_engine.claims.core import (LOWER_MARK, bound_sides, lower_marks, reading_at, reading_without,
                                       regimes_read)
from tensor_engine.claims.streammix import COEFFICIENT_GRADIENT
from tensor_engine.errors import NoUpperReading
from tensor_engine.exponents import ONE, Mono, axes_carried, without_axes
from tensor_engine.rules_data import COEFFICIENTS
from tensor_engine.solve import evaluate_resolved
from tests.derivation_grid import ASSUMPTIONS, GRAPHS

N = Mono.of(width=1)


def _backward(d, op, logs: bool):
    """``op``'s input gradients at the derivation's parameter scales and unit tensor scales (`backward_regimes`'
    reading), with (regimes logged, lower marks, bound sides) if ``logs``."""
    p = d.scales[op.param.name] if op.param is not None else None
    run = lambda: rules.backward(op, [ONE] * len(op.inputs), ONE, p, ONE if op.has_factor else None, d.assumptions)
    if not logs:
        return run()
    with regimes_read(len(op.inputs)) as regimes, lower_marks() as marks, bound_sides() as sides:
        grads = run()
    return grads, regimes, marks, sides


def _aligned_reads(model: str, optimizer):
    """Per op of ``model`` whose backward reads `BACKWARD_ALIGNMENT`: (op, plain gradients, its `_backward` logs)."""
    d = derive_for(GRAPHS[model](), optimizer, ASSUMPTIONS["default"])
    out = []
    for op in d.graph.ops:
        grads, regimes, marks, sides = _backward(d, op, True)
        if any(BACKWARD_ALIGNMENT in use.stated for use, _ in sides):
            out.append((op, _backward(d, op, False), grads, regimes, marks, sides))
    assert out, f"no backward of {model} reads {BACKWARD_ALIGNMENT.name}"
    return out


def test_an_upper_free_reading_is_marked_and_records_no_upper_use():
    """SGD's aligned grown part (claims.LINEAR_BACKWARD_ALIGNED, `Claim.upper_terms`) is its Frobenius bound: every
    reading of backward alignment is upper-free, tagged with a mark naming it at its op and input, and the tags change
    no value. The regime is still logged where read (the conservative attribution of this step)."""
    for op, plain, grads, regimes, marks, sides in _aligned_reads("mlp2_relu", SGD):
        aligned = [(use, free) for use, free in sides if BACKWARD_ALIGNMENT in use.stated]
        assert all(free for _, free in aligned)
        assert {(use.op, use.phase) for use, _ in aligned} == {(op.output.name, "backward")}
        tagged = {i for i, g in enumerate(grads) if g is not None and axes_carried(g, LOWER_MARK)}
        assert tagged and {(i, BACKWARD_ALIGNMENT) for i in tagged} <= set(regimes)
        assert {marks[int(axis[len(LOWER_MARK):])].input for i in tagged for axis in axes_carried(grads[i], LOWER_MARK)
                } == tagged
        assert [None if g is None else without_axes(g, LOWER_MARK) for g in grads] == plain


def test_a_reading_below_its_upper_bound_logs_its_regime_and_records_the_upper_use():
    """Muon's flat grown part acts on g below the Frobenius bound (`linear.transposed_gains`): backward alignment's
    upper side is used, so it is logged as read, recorded as an upper use, and not marked."""
    found = 0
    for op, plain, grads, regimes, marks, sides in _aligned_reads("mlp2_relu", MUON):
        upper = {use for use, free in sides if BACKWARD_ALIGNMENT in use.stated and not free}
        found += len(upper)
        assert all(use.op == op.output.name and (use.input, BACKWARD_ALIGNMENT) in regimes for use in upper)
        assert not upper & set(marks)
        unmarked = {i for i, g in enumerate(grads) if g is not None and not axes_carried(g, LOWER_MARK)}
        assert {use.input for use in upper} <= unmarked and all(grads[i] == plain[i] for i in unmarked)
    assert found


def _rules(d) -> tuple:
    return ({name: (r.sigma, r.mu, r.activation) for name, r in d.params.items()}, dict(d.factors))


def _sides(model: str, optimizer, assumptions, stated: Stated) -> set[bool]:
    with bound_sides() as sides:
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


def test_a_claims_upper_terms_bound_it_without_its_regime():
    """Of a claim whose term 0 bounds without its regime, a reading of term 0 alone is upper-free and read without the
    regime logs nothing; a reading of both terms uses the regime's upper side, and without it refuses."""
    regime = Stated("test regime", "attains term 0")
    claim = replace(COEFFICIENT_GRADIENT, regime=regime, upper_terms=(0,))
    inputs = dict(grad=ONE, count=N, mean=ONE, noise=ONE, factor=ONE)
    with reading_at("op", "delta"), regimes_read(None) as regimes, lower_marks() as marks, bound_sides() as sides:
        (bound,) = claim.restricted((0,)).exponent(**inputs)
        both = claim.exponent(**inputs)
    assert regimes == [(None, regime)] * 2 and [free for _, free in sides] == [True, False]
    assert len(marks) == 1 and marks[0].op == "op" and axes_carried(bound, LOWER_MARK) == {f"{LOWER_MARK}0"}
    assert both == COEFFICIENT_GRADIENT.exponent(**inputs)
    with reading_without(frozenset({regime.name})), regimes_read(None) as regimes, lower_marks() as marks:
        assert claim.restricted((0,)).exponent(**inputs) == COEFFICIENT_GRADIENT.restricted((0,)).exponent(**inputs)
        with pytest.raises(NoUpperReading):
            claim.exponent(**inputs)
    assert regimes == [] and marks == []
    with pytest.raises(ValueError, match="without a regime"):
        replace(COEFFICIENT_GRADIENT, upper_terms=(0,))


def _coefficients(d, optimizer) -> dict:
    return {(name, c): getattr(rule, c) for name, rule in parameterize(d, optimizer).items() for c in COEFFICIENTS}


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
    with bound_sides() as sides:
        d = derive_for(GRAPHS[model](), optimizer, ASSUMPTIONS[assumptions])
    maximal, uses = _coefficients(d, optimizer), d.upper_uses()
    evaluate = lambda a: evaluate_resolved(d.graph, d.scales, a, d.evaluated_factors, unsettled=True)    # noqa: E731
    base = evaluate(d.assumptions)
    moved = set()
    for name in sorted({s.name for use, _ in sides for s in use.stated}):
        try:
            safe = d.safe_rule(name)
        except NoUpperReading:
            continue
        if _coefficients(safe, optimizer) == maximal:
            continue
        moved.add(name)
        assert name in uses
        without = evaluate(replace(d.assumptions, without=(name,)))
        violated = not without.settled or bool(set(without.issues) - set(base.issues))
        assert violated == (_rules(safe) != _rules(d))
        if not violated:
            assert {p: r.grad for p, r in safe.params.items()} == {p: r.grad for p, r in without.params.items()}
    assert moved == moves


def test_an_upper_use_without_an_assumption_free_reading_derives_no_safe_rule():
    """transformer/adam's two-sided readings have no upper bound free of their assumption: `safe_rule` raises, and
    every assumption it states at an upper use is one of these."""
    d = derive_for(GRAPHS["transformer"](), ADAM, ASSUMPTIONS["default"])
    assert d.upper_uses()
    for name in d.upper_uses():
        with pytest.raises(NoUpperReading):
            d.safe_rule(name)
