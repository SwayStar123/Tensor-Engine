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


def test_the_point_does_not_hang_on_the_order_the_desiderata_are_asked_in(monkeypatch):
    """The fixed tied head's witnessed forms are infeasible, so every partly witnessed row is asked at its necessary
    condition at once: asked in reverse order, the same rules, openings and stated premises."""
    def derived():
        d = derive_for(shared_free(ONE), ADAM, init={"W_s": ONE})
        return ({name: (r.sigma, r.mu) for name, r in d.params.items()}, dict(d.factors),
                {ray: set(opening.items) for ray, opening in d.opened.items()}, set(d.stated))

    forward = derived()
    asked = solve.Build.asked
    monkeypatch.setattr(solve.Build, "asked", lambda self, necessary=False: asked(self, necessary)[::-1])
    assert forward[2] and derived() == forward


def test_the_necessary_conditions_are_the_feasibility_check_whatever_the_witnesses():
    """A requirement with no witnessed term is asked at its necessary condition in both systems: infeasible there, the
    desiderata are refuted (a conflict) though the other rows' witnessed forms are feasible, so adding a witness
    cannot create the only check; with no row asked only at its bound, nothing is opened."""
    unwitnessed = Desideratum.of("nondegenerate", "w read", lower([upper_only(Affine.var(Var("mu", "w")))], "w read",
                                                                  unwitnessed=True), Below(), None)
    rows = (_row("x"), unwitnessed)

    def solve_with(system):
        if unwitnessed in system:
            raise solve.Infeasible("the unwitnessed requirement's bound is infeasible")
        return {}

    with pytest.raises(solve.Infeasible):
        solve._necessary_retry(solve_with, lambda system: {},
                               lambda necessary: (rows[0].at_bound, unwitnessed) if necessary else rows)
    point, at_bound, opening = solve._necessary_retry(lambda system: {}, lambda system: {}, lambda necessary: rows[:1])
    assert not at_bound and opening is None


def test_a_requirement_no_witnessed_term_reaches_is_asked_and_conditional_on_the_witnessed_system():
    """A requirement with no witnessed term is asked at its necessary condition beside the witnessed forms (so a point
    the witnessed forms admit cannot fail it, unchecked) and is conditional there too: the `Opening` names it and the
    rules it moved."""
    unwitnessed = Desideratum.of("nondegenerate", "w read", lower([upper_only(Affine.var(Var("mu", "w")))], "w read",
                                                                  unwitnessed=True), Below(), None)
    rows = (_row("x"), unwitnessed)
    moved = {Var("mu", "w"): Fraction(1)}
    point, at_bound, opening = solve._necessary_retry(
        lambda system: moved if unwitnessed in system else {}, lambda system: moved if unwitnessed in system else {},
        lambda necessary: (rows[0].at_bound, unwitnessed) if necessary else rows)
    assert (point, at_bound, opening) == (moved, False, solve.Opening((unwitnessed,), frozenset(moved)))


def test_the_witnessed_system_carries_the_requirements_no_witnessed_term_reaches(monkeypatch):
    """On a real build (the fixed tied head: W_q / W_k / W_v's own changes have no witnessed term), the witnessed
    system holds those requirements' necessary conditions."""
    calls = []
    asked = solve.Build.asked
    monkeypatch.setattr(solve.Build, "asked", lambda self, necessary=False: calls.append(
        (self.unwitnessed, necessary, rows := asked(self, necessary))) or rows)
    derive_for(shared_free(ONE), ADAM, init={"W_s": ONE})
    witnessed = [(unwitnessed, rows) for unwitnessed, necessary, rows in calls if not necessary and unwitnessed]
    assert witnessed and all(set(unwitnessed) <= set(rows) for unwitnessed, rows in witnessed)


def test_an_unnamed_conflict_still_tries_the_necessary_system(monkeypatch):
    """The fixed scores' read opens whether or not the infeasible witnessed system's conflict is named (a conflict
    search out of budget names none): the necessary system is asked all the same."""
    monkeypatch.setattr(solve.Infeasible, "conflict", property(lambda self: None))
    fixed = derive_for(shared_free(ONE), ADAM, init={"W_s": ONE})
    assert not fixed.desiderata_conflicts
    assert "scores is Theta(1) in training (read by probs)" in [item.why for item in fixed.opened["width=1"].items]


def test_an_opening_qualifies_the_coefficients_moved_for_it_and_lint_reports_it():
    """A row met only at its necessary condition rests on its upper-only terms reaching its bound: the premise
    qualifies every coefficient that row moved (`Opening.moved`, a multiplier's too), not its read's nearest
    parameters, and lint reports it as conditional on them."""
    graph = shared_free(ONE)
    d = derive_for(graph, ADAM, init={"W_s": ONE})
    (opening,) = d.opened.values()
    (own,) = [s for s in d.stated if s.name == "partly witnessed desiderata open"]     # the engine's own record
    assert {name for name, premises in d.param_stated.items() if own in premises} == solve._moved_owners(
        d, opening.moved)
    moved = frozenset({Var("mu", "W_v"), Var("alpha", "scores")})     # one with a multiplier, to pin where it lands
    d.opened = {"width=1": opening._replace(moved=moved)}
    d.stated = tuple(s for s in d.stated if s.name != "partly witnessed desiderata open")
    d.param_stated = {name: tuple(s for s in premises if s.name != "partly witnessed desiderata open")
                      for name, premises in d.param_stated.items()}
    solve._state_left(d)
    (stated,) = [s for s in d.stated if s.name == "partly witnessed desiderata open"]
    owners = {o for v in moved for o in solve._rule_owners(d.graph, v)}
    assert {name for name, premises in d.param_stated.items() if stated in premises} == owners
    assert {name for name, rule in parameterize(d, ADAM).items() if stated in rule.qualified_by} == owners & set(
        d.params)
    found = [f for f in lint(graph, ADAM, derivation=d) if f.kind == "conditional"]
    assert {f.reason.split(":")[0] for f in found} == {item.why for item in opening.items}
    assert all(set(f.params) == owners for f in found)


@pytest.mark.parametrize("moved", [frozenset({Var("mu", "W_q"), Var("alpha", "scores")}), None])
def test_lint_reports_a_ray_kept_at_the_orders_point(moved):
    """A ray whose enforced point fails the exact check keeps the order's point (`Derivation.coupled_unmet`): its
    coefficients fail a desideratum, so lint reports it on the coefficients the dropped point moved (with no enforced
    point, or one moving none, every coefficient), and the premise qualifies the same ones."""
    graph = shared_free(ONE)
    d = derive_for(graph, ADAM, init={"W_s": ONE})
    assert not d.coupled_unmet
    unresolved = solve.Unresolved("order solution kept: its maximum still violates a desideratum", moved)
    d.coupled_unmet = {"width=1": unresolved}
    solve._state_left(d)
    owners = solve._moved_owners(d, moved)
    assert owners == ({"W_q", "scores"} if moved else {*d.graph.params, *d.factors})
    (found,) = [f for f in lint(graph, ADAM, derivation=d) if f.kind == "unresolved"]
    assert (found.reason, found.scaling) == (unresolved.why, "the order's point kept on the ray width=1")
    assert set(found.params) == owners
    (stated,) = [s for s in d.stated if s.name == "desiderata unresolved"]
    assert {name for name, premises in d.param_stated.items() if stated in premises} == owners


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
    d.coupled, d.opened = {}, {}
    d.stated = tuple(s for s in d.stated if s.name != "partly witnessed desiderata open")
    solve._at_returned_rules(d.graph, d)
    assert set(d.opened) == {"taken"}
    assert len([s for s in d.stated if s.name == "partly witnessed desiderata open"]) == 1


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
    assert d.assumptions.grown_starts == ("stream",)
    assert ("stream",) in [args[0].assumptions.grown_starts for args in calls]
