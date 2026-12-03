"""Desiderata on a partial witness (`solve._necessary_retry`): every partly witnessed row asked at its necessary form
at once, what the returned rules leave conditional or unmet stated on the coefficients moved for it, and lint
surfacing both."""
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for, lint, parameterize, solve
from tensor_engine.bound_types import lower, upper_only
from tensor_engine.desiderata import Below, Desideratum, met, violates
from tensor_engine.errors import ScaleTooComplex
from tensor_engine.exponents import ONE, Affine, Var
from tensor_engine.graph import Param, along_scale
from tensor_engine.model_zoo.models import mlp
from tensor_engine.solve import _in_stream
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
    desiderata are refuted (a conflict) whatever the witnessed rows admit, so adding a witness cannot create the only
    check; with no row asked only at its bound, nothing is opened."""
    unwitnessed = Desideratum.of("nondegenerate", "w read", lower([upper_only(Affine.var(Var("mu", "w")))], "w read",
                                                                  unwitnessed=True), Below(), None)
    rows = (_row("x"), unwitnessed)

    def solve_with(system):
        if unwitnessed in system:
            raise solve.Infeasible("the unwitnessed requirement's bound is infeasible")
        return {}

    with pytest.raises(solve.Infeasible):
        solve._necessary_retry(solve_with, lambda system: {},
                               lambda necessary: (rows[0].at_bound, unwitnessed) if necessary else rows,
                               lambda necessary: (rows[0].at_bound, unwitnessed) if necessary else rows[1:])
    point, at_bound, opening = solve._necessary_retry(lambda system: {}, lambda system: {}, lambda necessary: rows[:1],
                                                      lambda necessary: ())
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
        lambda necessary: (rows[0].at_bound, unwitnessed) if necessary else rows,
        lambda necessary: (rows[0].at_bound, unwitnessed) if necessary else rows[1:])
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


def test_rows_pruned_from_the_necessary_system_are_still_checked_at_it(monkeypatch):
    """x, y, z <= 0 with each pair summing to at most -a; each row witnessed by its own exponent reaching 0, with an
    upper-only term at 0. The witnessed forms are infeasible; the necessary forms are tautological, so pruned from
    the LP, whose point is (0, -a, -a): y and z are met only at their bound. The exact check reads them there (their
    unpruned identities), so the retry's point is returned, with y and z conditional."""
    graph = Graph()
    mu = {name: Var("mu", name) for name in "xyz"}
    rows = [(Affine(Mono(), ((v, Fraction(1)),)), f"{v} <= 0") for v in mu.values()]
    rows += [(Affine(Mono.of(a=1), ((mu[p], Fraction(1)), (mu[q], Fraction(1)))), f"{p} + {q} <= -a")
             for p, q in ("xy", "yz", "xz")]
    for name in mu:
        graph.params[name] = Param(name, ())
        sigma = Var("sigma", name)
        rows += [(Affine(Mono(), ((sigma, Fraction(1)),)), "sigma <= 0"),
                 (Affine(Mono(), ((sigma, Fraction(-1)),)), "sigma >= 0")]
    witnessed = tuple(Desideratum.of("nondegenerate", f"{name} read", lower(
        [Affine.var(v), upper_only(Affine(Mono(), ()))], f"{name} read"), Below(), name) for name, v in mu.items())
    assert all(row.partial for row in witnessed)
    assert not solve._pruned([row.at_bound for row in witnessed]).after     # every necessary form pruned
    order = [*mu.values(), *(Var("sigma", name) for name in mu)]
    built = solve.Build(rows=rows, stability=(), desiderata=witnessed, reads=(), exempt=(), divided=frozenset(),
                        forward_attainment={}, imposed=(), pruning=solve.Pruning(witnessed, witnessed, ()), terms={},
                        frozen_terms=frozenset(), pieces={}, held=frozenset(), frozen_reads=frozenset(),
                        frozen_params=frozenset(), capped=frozenset(), known_read=frozenset(), carried_reads={},
                        met={}, unwitnessed=())

    def evaluated(g, scales, assumptions, factors, unsettled=False):
        return solve.Derivation(g, assumptions, {name: SimpleNamespace(mu=scales[name].mu, grad=Mono())
                                                 for name in mu}, {}, {}, {}, {})

    def value(d, name, weights):
        return d.params[name].mu.at(weights)

    def violates(d, reads, exempt, assumptions, weights, opened=()):     # met at its witness or, opened, its bound
        upper = {item.subject for item in opened}
        return ("nondegenerate",) if any(value(d, name, weights) < 0 for name in mu if name not in upper) else ()

    monkeypatch.setattr(solve, "build", lambda *args, **kwargs: built)
    monkeypatch.setattr(solve, "_objective_segments", lambda *args: [(None, list(order))])
    monkeypatch.setattr(solve, "_violates", violates)
    monkeypatch.setattr(solve, "_attained", lambda item, d, weights: value(d, item.subject, weights) >= 0)
    monkeypatch.setattr(solve, "_met", lambda item, d, weights: True)     # each upper-only term is 0
    monkeypatch.setattr(solve, "_evaluated", evaluated)
    d = solve._solve(graph, solve.Assumptions(desiderata=("nondegenerate",)), (), {}, set(), {}, {}, frozenset())
    assert {name: d.params[name].mu for name in mu} == {"x": Mono(), "y": Mono.of(a=-1), "z": Mono.of(a=-1)}
    assert not d.unmet() and not d.coupled_unmet
    assert {item.subject for opening in d.opened.values() for item in opening.items} == {"y", "z"}


def test_a_read_with_no_attained_scale_is_checked_at_its_upper_bound():
    """An enforced read no attained alternative reaches still has a necessary condition: its upper bound falling below
    the threshold violates it, so the order's point cannot pass on it."""

    class Unattained:
        enforced = True

        def scale(self, d):
            return Mono.of(a=-1)

        def attained_scale(self, d):
            return None

    d = SimpleNamespace(graph=Graph())
    assert violates(d, (Unattained(),), (), SimpleNamespace(desiderata=("nondegenerate",)), {"a": Fraction(1)}) == (
        "nondegenerate",)


class _Read:
    """An enforced read stub: its upper bound and attained scale (None: no attained alternative)."""
    enforced = True

    def __init__(self, upper: Mono, attained: Mono | None):
        self.upper, self.attained = upper, attained

    def scale(self, d):
        return self.upper

    def attained_scale(self, d):
        return self.attained


RAYS = [(("a",), {"a=1"}), (("a", "b"), {"a=1", "b=1", "a=1, b=1"})]


def _order_solve(monkeypatch, axes, names, desiderata, unwitnessed, violates, met, family, attained=None):
    """`_solve` over parameters ``names`` (mu in [-axes, 0], sigma 0; each a tensor of natural scale 1 with no own
    channel, its attained change as in ``attained``), the desiderata built as given and the exact check
    (``violates``), bound check (``met``) stubbed. The returned rules' derivation."""
    graph = Graph()
    order, rows = [], []
    for name in names:
        graph.params[name] = Param(name, ())
        mu, sigma = Var("mu", name), Var("sigma", name)
        order += [mu, sigma]
        rows += [(Affine(Mono(), ((mu, Fraction(1)),)), "mu <= 0"),
                 (Affine(Mono.of(**{axis: -1 for axis in axes}), ((mu, Fraction(-1)),)), "mu >= -axes"),
                 (Affine(Mono(), ((sigma, Fraction(1)),)), "sigma <= 0"),
                 (Affine(Mono(), ((sigma, Fraction(-1)),)), "sigma >= 0")]
    built = solve.Build(rows=rows, stability=(), desiderata=desiderata, reads=(), exempt=(), divided=frozenset(),
                        forward_attainment={}, imposed=(), pruning=solve.Pruning(desiderata, desiderata, ()), terms={},
                        frozen_terms=frozenset(), pieces={}, held=frozenset(), frozen_reads=frozenset(),
                        frozen_params=frozenset(), capped=frozenset(), known_read=frozenset(), carried_reads={},
                        met={}, unwitnessed=unwitnessed)

    alongs = []      # each joint ray's projected graph and its rates (`along_graph`), to map the attained changes

    def along(g, rates):
        alongs.append((g.along(rates), rates))
        return alongs[-1][0]

    def evaluated(g, scales, assumptions, factors, unsettled=False):
        rates = next((r for projected, r in alongs if projected is g), None)
        return solve.Derivation(g, assumptions, {name: SimpleNamespace(mu=scales[name].mu, sigma=scales[name].sigma,
                                                                       grad=Mono()) for name in names},
                                dict.fromkeys(names, Mono()), dict.fromkeys(names), dict.fromkeys(names), {},
                                attained_delta={name: m if rates is None else along_scale(m, rates)
                                                for name, m in (attained or {}).items()})

    monkeypatch.setattr(solve, "build", lambda *args, **kwargs: built)
    monkeypatch.setattr(solve, "_objective_segments", lambda *args: [(None, list(order))])
    monkeypatch.setattr(solve, "_violates", violates)
    monkeypatch.setattr(solve, "_met", met)
    monkeypatch.setattr(solve, "_evaluated", evaluated)
    monkeypatch.setattr(solve, "along_graph", along)
    return solve._at_returned_rules(graph, solve._solve(graph, solve.Assumptions(desiderata=family), (), {}, set(),
                                                        {}, {}, frozenset(), couplings=len(axes) > 1))


def _at_bound(d, weights) -> bool:
    return d.params["w"].mu.at(weights) >= 0


def _own_row(witnessed=()) -> Desideratum:
    """w's non-lazy row: its own change's upper-only term mu (bounded by 1) beside the ``witnessed`` terms."""
    return Desideratum.of("non_lazy", "w's own change is not below its init scale",
                          lower([*witnessed, upper_only(Affine.var(Var("mu", "w")))], "w", unwitnessed=True), Below(),
                          "w")


def _conditional(d, rays, row):
    """``row`` is all ``d`` leaves conditional, on every ray of ``rays``, moving no rule."""
    assert set(d.opened) == rays and all(opening == solve.Opening((row,), frozenset()) for opening in d.opened.values())
    (stated,) = [s for s in d.stated if s.name == "partly witnessed desiderata open"]
    assert not any(stated in premises for premises in d.param_stated.values())


@pytest.mark.parametrize("axes, rays", RAYS)
def test_the_orders_point_meeting_a_row_only_at_its_bound_opens_it(monkeypatch, axes, rays):
    """A non-lazy row no witnessed term reaches (w's own change, an upper bound at its threshold) is met by the
    order's point only where that bound is reached: checked there on every ray, the point is kept and the row opened
    (moving no rule), so the premise and lint report it."""
    row = _own_row()
    checked = []

    def violates(d, reads, exempt, assumptions, weights, opened=()):    # read at its bound only where opened
        checked.append(row in opened)
        return () if row in opened and _at_bound(d, weights) else ("non_lazy",)

    d = _order_solve(monkeypatch, axes, ["w"], (), (row,), violates, lambda item, d, weights: _at_bound(d, weights),
                     ("non_lazy",))
    assert d.params["w"].mu == Mono() and all(checked)
    assert not d.unmet() and not d.coupled_unmet and not d.enforced
    _conditional(d, rays, row)


@pytest.mark.parametrize("axes, rays", RAYS)
@pytest.mark.parametrize("opened", [True, False])
def test_the_orders_point_meeting_a_partly_witnessed_row_only_at_its_bound_opens_it(monkeypatch, axes, rays, opened):
    """w's own change attained at the axes' product^-1 (below its natural scale on every ray of them) beside an
    upper-only term bounded by 1: the exact check reads the change bound, so the order's point passes, yet it meets the
    row only through the upper-only term. It is opened at its necessary condition on every ray, moving no rule. With
    the attained change at 1 (`desiderata.attained`) the row is met outright: nothing is opened."""
    change = Mono.of(**{axis: -1 for axis in axes}) if opened else Mono()
    row = _own_row([Affine(change, ())])
    assert row.partial

    def violates(d, reads, exempt, assumptions, weights, opened=()):     # the change bound reaches the threshold
        return () if _at_bound(d, weights) else ("non_lazy",)

    d = _order_solve(monkeypatch, axes, ["w"], (row,), (), violates, lambda item, d, weights: _at_bound(d, weights),
                     ("non_lazy",), {"w": change})
    assert d.params["w"].mu == Mono() and not d.unmet() and not d.coupled_unmet and not d.enforced
    if opened:
        _conditional(d, rays, row.at_bound)
    else:
        assert not d.opened


@pytest.mark.parametrize("axes, rays", RAYS)
def test_a_kept_orders_point_still_reports_the_rows_it_meets_at_their_bound(monkeypatch, axes, rays):
    """w's own-change row met exactly at its bound beside a read of r failing on the same ray, the enforced point
    too: the order's point is kept (unresolved), and the own-change row it meets at its bound stays conditional; the
    failing read is unmet, not conditional."""
    row = _own_row()
    read = Desideratum.of("nondegenerate", "r read", lower([Affine.var(Var("mu", "r"))], "r read"), Below(),
                          _Read(ONE, Mono.of(**{axis: -1 for axis in axes})))

    def violates(d, reads, exempt, assumptions, weights, opened=()):
        return ("nondegenerate",)

    d = _order_solve(monkeypatch, axes, ["w", "r"], (read,), (row,), violates,
                     lambda item, d, weights: item.subject == "w" and _at_bound(d, weights),
                     ("non_lazy", "nondegenerate"))
    assert d.params["w"].mu == Mono() and set(d.coupled_unmet) == rays
    _conditional(d, rays, row)


def test_a_joint_rays_failure_describes_the_returned_rules_only_where_they_take_its_point(monkeypatch):
    """A joint ray kept at the order's point (`RayBinding.unresolved`) describes the returned rules only where they
    take that point: the coupled rules failing their evaluation, the per-axis product is returned, the joint solves'
    bindings are dropped, and their failure records kept only where the product takes their point."""
    d = derive_for(shared_free(ONE), ADAM, init={"W_s": ONE})
    assert not d.coupled_unmet
    rates = {axis: Fraction(1) for axis in d.graph.scaling_axes}
    name = "W_v"
    v = Var("mu", name)
    kept, off = {v: d.params[name].mu.at(rates)}, {v: d.params[name].mu.at(rates) + 1}
    unresolved = solve.Unresolved("order solution kept: the enforced solution still violates nondegenerate", None)
    opening = solve.Opening((_row("x").at_bound,), frozenset({v}))
    d.ray_binding = [solve.RayBinding("taken", rates, kept, {"non_lazy": frozenset({v})}, opening, unresolved),
                     solve.RayBinding("not taken", rates, off, {}, opening, unresolved)]
    d.coupled = {str(v): SimpleNamespace(owners=(name,))}     # fitted rules, which fail their evaluation

    def fails(*args, **kwargs):
        raise ScaleTooComplex("outgrew")

    monkeypatch.setattr(solve, "_evaluated", fails)
    solve._at_returned_rules(d.graph, d)
    assert not d.coupled and d.coupled_unmet == {"taken": unresolved}
    assert d.opened["taken"] == opening._replace(moved=frozenset()) and "not taken" not in d.opened
    assert "non_lazy" not in d.bound     # the discarded joint solve moved nothing the product returns


def test_an_exempt_tensors_opened_row_is_checked_at_its_change_bounds():
    """An `exempt` tensor (no witnessed term reaches its change) is read by no desideratum, unless its non-lazy row is
    opened: then at its change bounds, as every other tensor's, so a bound below its natural scale violates it."""
    graph = mlp()
    name = next(t.name for t in graph.tensors.values() if t.producer is not None and not _in_stream(t.producer))
    names = [t.name for t in graph.tensors.values()]
    d = SimpleNamespace(graph=graph, forward={name: Mono()}, own=dict.fromkeys(names),
                        delta={t: Mono.of(width=-1) if t == name else None for t in names})
    row = Desideratum.of("non_lazy", f"{name}'s own change is not below its init scale",
                         lower([upper_only(Affine.var(Var("mu", "w")))], name, unwitnessed=True), Below(), name)
    assumptions, weights = SimpleNamespace(desiderata=("non_lazy",)), {"width": Fraction(1)}
    assert violates(d, (), (name,), assumptions, weights) == ()
    assert violates(d, (), (name,), assumptions, weights, (row,)) == ("non_lazy",)


@pytest.mark.parametrize("upper, attained", [(ONE, Mono.of(width=-1)), (ONE, None), (Mono.of(width=-1), None),
                                             (ONE, ONE)])
def test_met_reads_a_read_as_the_exact_check_does_on_the_orders_point(upper, attained):
    """`desiderata.met`, what the order's point leaves conditional, agrees with `violates` on a read: its attained scale
    where it has one (a partly witnessed read attained below its threshold fails, its upper bound notwithstanding),
    else its upper bound."""
    read = _Read(upper, attained)
    row = Desideratum.of("nondegenerate", "r read", lower([upper_only(Affine(Mono(), ()))], "r read", unwitnessed=True),
                         Below(), read)
    d, weights = SimpleNamespace(graph=Graph()), {"width": Fraction(1)}
    failing = violates(d, (read,), (), SimpleNamespace(desiderata=("nondegenerate",)), weights)
    assert met(row, d, weights) is not bool(failing)
    assert met(row, d, weights) is ((upper if attained is None else attained) == ONE)


@pytest.mark.parametrize("exempt", [False, True])
@pytest.mark.parametrize("change, own", [(ONE, None), (Mono.of(width=-1), None), (ONE, Mono.of(width=-1)), (ONE, ONE)])
def test_met_reads_a_tensor_at_its_change_bounds_as_the_exact_check_does(change, own, exempt):
    """`desiderata.met` agrees with `violates` on a non-lazy row: the tensor's change bound, and its own channels' with
    its budget, against its natural scale; an `exempt` tensor's row read so where opened."""
    graph = mlp()
    name = next(t.name for t in graph.tensors.values() if t.producer is not None and not _in_stream(t.producer))
    names = [t.name for t in graph.tensors.values()]
    d = SimpleNamespace(graph=graph, forward={name: Mono()}, own={t: own if t == name else None for t in names},
                        delta={t: change if t == name else None for t in names},
                        _own_budget=lambda t: solve._own_budget(graph.tensors[t].producer, {}))
    row = Desideratum.of("non_lazy", f"{name}'s own change is not below its init scale",
                         lower([upper_only(Affine.var(Var("mu", "w")))], name, unwitnessed=True), Below(), name)
    weights = {"width": Fraction(1)}
    failing = violates(d, (), (name,) if exempt else (), SimpleNamespace(desiderata=("non_lazy",)), weights,
                       (row,) if exempt else ())
    assert met(row, d, weights) is not bool(failing)
    assert met(row, d, weights) is (change == ONE and own in (None, ONE))
