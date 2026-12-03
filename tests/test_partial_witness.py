"""Desiderata on a partial witness (`solve._necessary_retry`): every partly witnessed row asked at its necessary form
at once, what the returned rules leave conditional or unmet stated on the coefficients moved for it, and lint
surfacing both."""
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, derive_for, lint, parameterize, solve
from tensor_engine.bound_types import lower, upper_only
from tensor_engine.desiderata import Below, Desideratum
from tensor_engine.exponents import ONE, Affine, Mono, Var
from tests.test_tied_head_gauge import shared_free


def _row(name: str) -> Desideratum:
    """A partly witnessed nondegenerate row: sigma[name] witnesses it, mu[name] only bounds it."""
    sigma, mu = Affine.var(Var("sigma", name)), Affine.var(Var("mu", name))
    witness = lower([sigma, upper_only(mu)], f"{name} read")
    return Desideratum.of("nondegenerate", f"{name} read", witness, Below(), None)


def test_every_partly_witnessed_row_is_asked_at_its_necessary_form_at_once():
    """Whichever conflict an infeasible witnessed system would name first, the retry asks every row at its necessary
    condition (the order-independent policy), so the point cannot hang on the conflict's order."""
    rows = (_row("x"), _row("y"), _row("z"))
    asked_with = []

    def asked(necessary):
        return tuple(row.at_bound for row in rows) if necessary else rows

    def solve_with(system):
        asked_with.append(system)
        if not all(item.upper for item in system):
            raise solve.Infeasible("witnessed forms infeasible")
        return {Var("sigma", "x"): Fraction(0)}

    point, opening = solve._necessary_retry(solve_with, lambda system: {}, asked)
    assert asked_with == [rows, tuple(row.at_bound for row in rows)]
    assert opening.items == tuple(row.at_bound for row in rows) and opening.moved == frozenset({Var("sigma", "x")})


def test_the_necessary_conditions_are_checked_where_the_witnessed_forms_are_feasible():
    """The necessary conditions are the one feasibility check, whatever the witnesses: a requirement with no witnessed
    term is absent from the witnessed system, so a feasible witnessed system does not stop its necessary condition from
    refuting the desiderata (else adding a witness would create the only check)."""
    unwitnessed = Desideratum.of("nondegenerate", "w read", lower([upper_only(Affine.var(Var("mu", "w")))], "w read",
                                                                  unwitnessed=True), Below(), None)
    rows = (_row("x"),)

    def asked(necessary):
        return (rows[0].at_bound, unwitnessed) if necessary else rows

    def solve_with(system):
        if unwitnessed in system:
            raise solve.Infeasible("the unwitnessed requirement's bound is infeasible")
        return {}

    with pytest.raises(solve.Infeasible):
        solve._necessary_retry(solve_with, lambda system: None if unwitnessed in system else {}, asked)
    point, opening = solve._necessary_retry(lambda system: {}, lambda system: {}, lambda necessary: rows)
    assert opening is None


def test_an_unnamed_conflict_still_tries_the_necessary_system(monkeypatch):
    """The fixed scores' read opens whether or not the infeasible witnessed system's conflict is named (a conflict
    search out of budget names none): the necessary system is asked all the same."""
    monkeypatch.setattr(solve.Infeasible, "conflict", property(lambda self: None))
    fixed = derive_for(shared_free(ONE), ADAM, init={"W_s": ONE})
    assert not fixed.desiderata_conflicts
    assert [item.why for item in fixed.opened["width=1"].items] == ["scores is Theta(1) in training (read by probs)"]


def test_an_opened_read_qualifies_the_coefficients_moved_for_it_and_lint_reports_it():
    """The opened scores read rests on its upper-only terms reaching its bound: the premise qualifies every coefficient
    its necessary row moved (`Opening.moved`, multipliers included), not the read's nearest parameters, and lint
    reports it as conditional on them."""
    graph = shared_free(ONE)
    fixed = derive_for(graph, ADAM, init={"W_s": ONE})
    (opening,) = fixed.opened.values()
    owners = {o for v in opening.moved for o in solve._rule_owners(fixed.graph, v)}
    assert owners
    (stated,) = [s for s in fixed.stated if s.name == "partly witnessed desiderata open"]
    assert {name for name, premises in fixed.param_stated.items() if stated in premises} == owners
    rules = parameterize(fixed, ADAM)
    assert {name for name, rule in rules.items() if stated in rule.qualified_by} == owners & set(rules)
    (found,) = [f for f in lint(graph, ADAM, derivation=fixed) if f.kind == "conditional"]
    assert set(found.params) == owners and found.reason.startswith("scores is Theta(1) in training (read by probs)")


def test_lint_reports_a_ray_kept_at_the_orders_point():
    """A ray whose enforced point fails the exact check keeps the order's point (`Derivation.coupled_unmet`): its
    coefficients fail a desideratum, so lint reports it on the coefficients the dropped point moved, and the premise
    qualifies them."""
    graph = shared_free(ONE)
    fixed = derive_for(graph, ADAM, init={"W_s": ONE})
    assert fixed.coupled_unmet
    found = [f for f in lint(graph, ADAM, derivation=fixed) if f.kind == "unresolved"]
    assert {(f.reason, f.scaling) for f in found} == {
        (u.why, f"the order's point kept on the ray {ray}") for ray, u in fixed.coupled_unmet.items()}
    for f, unresolved in zip(found, fixed.coupled_unmet.values()):
        assert set(f.params) == {o for v in unresolved.moved for o in solve._rule_owners(fixed.graph, v)}
    (stated,) = [s for s in fixed.stated if s.name == "desiderata unresolved"]
    assert all(stated in fixed.param_stated[name] for f in found for name in f.params)


def test_a_joint_opening_is_kept_only_where_the_returned_rules_take_its_point():
    """An opening recorded on a joint ray (`RayBinding.opening`) describes the returned rules only where they take its
    solution there: one whose point they do not take (a floated diagonal discarded, a product kept) is dropped."""
    d = derive_for(shared_free(ONE), ADAM, init={"W_s": ONE})
    opening = next(iter(d.opened.values()))
    rates = {axis: Fraction(1) for axis in d.graph.scaling_axes}
    name = next(iter(d.params))
    kept = {Var("sigma", name): d.params[name].sigma.at(rates)}
    off = {Var("sigma", name): d.params[name].sigma.at(rates) + 1}
    d.ray_binding = [solve.RayBinding("taken", rates, kept, {}, opening),
                     solve.RayBinding("not taken", rates, off, {}, opening)]
    d.coupled = {}
    solve._at_returned_rules(d.graph, d)
    assert "taken" in d.opened and "not taken" not in d.opened


def test_one_diverging_round_does_not_end_the_copy_deviation_rounds(monkeypatch):
    """A stream divergence derived at one round's deviations establishes that round only: the rounds go on, and a
    later one reaching the fixed point is returned."""
    rounds = [SimpleNamespace(diverged=True, unsettled=["diverges"], unsettle=lambda why: None),
              SimpleNamespace(diverged=False, unsettled=[], unsettle=lambda why: None)]
    contexts = iter(rounds)
    monkeypatch.setattr(solve.copies, "flows", lambda graph: [])
    monkeypatch.setattr(solve, "_sweep_changes", lambda *args, **kwargs: (next(contexts), {}, {}, {}))
    monkeypatch.setattr(solve, "_trained_deviations", lambda *args, **kwargs: {"x": ONE})
    ctx, *_ = solve._sweep(None, {}, None, {})
    assert ctx is rounds[1]


def test_streams_the_coupled_rules_grow_decide_the_op_order_shortcut_again(monkeypatch):
    """Where the coupled rules make a stream's start outgrow its init, the stream is read at its start's change and
    the solve repeated: whether the op order attains every stream's change is decided again under those reads."""
    from tests.test_routing import _consensus_stream
    calls = []
    same = solve._same_scales
    monkeypatch.setattr(solve, "_same_scales", lambda *args: calls.append(args) or same(*args))
    d = derive_for(_consensus_stream("expanded", 0.1), ADAM)
    assert d.assumptions.grown_starts == ("stream",) and len(calls) == 2
