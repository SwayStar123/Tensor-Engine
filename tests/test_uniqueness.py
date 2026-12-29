"""Uniqueness analysis of the lexicographic solves (`tensor_engine/uniqueness.py`, claim
`uniqueness_certificate`).

`solve._solve_axis` maximises the objectives (sigma, mu, alpha, ...) one after another over the stability rows and the
desiderata (nondegenerate reads, non-lazy tensors: `Assumptions.desiderata`). Here: for every certified derivation
(tests/solver_corpus.py) each solve's choices and gauge directions are classified, its uniqueness data is accepted by
the verified core (`Solver.uniqueOk`), the pivots and the symmetry
directions are what the analysis says they are, and the engine's solver agrees with the gauge-fixed corollary on random
priority orders. Then the analysis on small synthetic LPs (a gauge, a choice, a rigid pivot, a case split, a forced
violation), the hook that lets `report` re-run a derivation's solves, and the derivation's own report."""
import dataclasses
import random
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Assumptions, Graph, Mono, derive_for, parameterize, solve
from tensor_engine import primitives, rules
from tensor_engine.primitives.base import RegimeRead
from tensor_engine import uniqueness as uq
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.errors import CaseSplitLimitError, CertificateValidationError
from tensor_engine.exponents import Affine, Var
from tensor_engine.lp import carriers, complete_point, satisfies, verify
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tests.cached import cache
from tests.witnessed_rows import witnessed
from tests.solver_corpus import CERTIFIED, analyses, certificates, derivations, solve_verdict, uniqueness

F = Fraction


def _in_space(cert, point):
    """``point`` is in S: the rows of the solve (not the desiderata's carriers) and one alternative of each disjunction."""
    rows = cert.rows[:cert.base_row_count] if cert.base_row_count is not None else cert.rows
    return satisfies(rows, point) and all(any(satisfies([r], point) for r in d) for d in cert.disjunctions)


# ----- every certified derivation --------------------------------------------------------------------

# Expected lexicographic choices after regime-read scales are pinned.
CHOICES = {"DeepTiedAdam": {"width": ["sigma[embed]"]}, "PrenormTanhHalfSgd": {"width": ["sigma[U]"]},
           "AttentionScaledAdam": {axis: ["sigma[ln]", "sigma[W_v]"] for axis in ("seq", "width")}}


def _gauge_cone_problems(analysis, point):
    """Explain why an objective point is not in the certified nonnegative gauge cone."""
    call = analysis.call
    coefficients = []
    for gauge in analysis.gauge:
        step = gauge.direction[gauge.pivot]
        coefficient = (point[gauge.pivot] - call.solution[gauge.pivot]) / step
        if coefficient < 0:
            return [f"{gauge.pivot}: gauge coefficient {coefficient} is negative"]
        coefficients.append(coefficient)
    problems = []
    for objective in call.order:
        expected = call.solution[objective] + sum(
            coefficient * gauge.direction.get(objective, F(0))
            for coefficient, gauge in zip(coefficients, analysis.gauge)
        )
        if point[objective] != expected:
            problems.append(f"{objective}: expected {expected} on the gauge cone, got {point[objective]}")
    return problems


@pytest.mark.parametrize("name", CERTIFIED)
def test_every_certified_solve_classifies_each_pivot(name):
    for a in analyses(name):
        axis = uq.axis_name(a.call.axis)
        assert [str(t.objective) for t in a.tradeoffs] == CHOICES.get(name, {}).get(axis, []), (name, axis)
        assert {str(v) for v in a.pivots} == ({str(g.pivot) for g in a.gauge} | {str(v) for v in a.rigid}
                                              | {str(t.objective) for t in a.tradeoffs})


def test_an_uncapped_value_path_can_rescale_without_preserving_every_held_alternative():
    """Both old directions rescale the tensors. The interior of a free multiplier has target min(F, 0):
    F - D and -D are both tight at merge. Lowering V preserves the first but not the second. A certified
    gauge must keep *every* held alternative, so these two pivots are trades on each unpinned axis."""
    name = "AttentionScaledAdam"
    d = certificates(name)[1]
    checked = set()
    for a in analyses(name):
        axis = a.call.axis
        if not isinstance(axis, str):
            continue
        for pivot in ("ln", "W_v"):
            direction = {Var(kind, owner): F(sign) for kind in ("sigma", "mu")
                         for owner, sign in ((pivot, -1), ("W_o", 1))}
            if pivot == "ln":
                if axis == "seq":
                    direction.update({Var(kind, qk): F(1) for kind in ("sigma", "mu") for qk in ("W_q", "W_k")})
                else:
                    direction[Var("alpha", "scores")] = F(2)
            assert not uq.symmetry_problems(d, a.call, direction)
            moved = {v: a.call.solution[v] + step for v, step in direction.items()}
            effects = uq.effects_at(d, a.call, moved)
            assert effects["forward[merge]"] == effects["delta[merge]"] == -1
            assert all(not (k.startswith("delta[") and v > 0) for k, v in effects.items())
            checked.add((axis, pivot))
    assert checked == {(axis, p) for axis in ("seq", "width") for p in ("ln", "W_v")}


@pytest.mark.parametrize("name", CERTIFIED)
def test_uniqueness_certificates_are_accepted_by_the_core(name):
    """The uniqueness data of every solve (with its certificate and pruning trace) passes the core's `solve` check."""
    assert len(uniqueness(name)) == len(certificates(name)[3])
    for a in analyses(name):
        assert solve_verdict(a).startswith("ok")


@pytest.mark.parametrize("name", CERTIFIED)
def test_every_objective_has_its_bound_and_every_pivot_its_reason(name):
    for a in analyses(name):
        u, order = a.certificate, a.lp.order
        position = {p: k for k, p in enumerate(u.pivots)}
        for t in order:
            earlier = u.pivots[:position.get(t, len(u.pivots))]
            assert any(b.form == {t: F(1)} and b.extra in ([], earlier) for b in u.bounds)
        assert set(u.pivots) <= set(order)
        determined = {a.call.variables.index(v) for v in a.determined}
        for t in order:
            if t not in determined and t not in u.pivots:     # gauge-fixed: determined once the pivots are fixed
                assert any(b.form == {t: F(1)} and b.extra == u.pivots for b in u.bounds)
        for p in u.pivots:
            assert (any(g.pivot == p for g in u.gauge) or any(w.pivot == p for w in u.tradeoffs)
                    or any(b.form == {p: F(-1)} for b in u.bounds))


@pytest.mark.parametrize("name", CERTIFIED)
def test_the_pivots_are_minimal(name):
    """Dropping any of the last pivots leaves an objective that is not determined by the rest (no pivot is arbitrary)."""
    for a in analyses(name):
        u, space = a.certificate, uq.Space(a.lp)
        determined = {a.call.variables.index(v) for v in a.determined}
        for p in u.pivots[-3:]:
            rest = [q for q in u.pivots if q != p]
            unresolved = [t for t in a.lp.order if t not in determined and t not in rest and
                          not space.provable({t: F(1)}, tuple(rest))]
            unresolved += [q for q in rest if not space.provable({q: F(1)}, tuple(rest[:rest.index(q)]))]
            assert unresolved, (name, a.call.variables[p])


@pytest.mark.parametrize("name", CERTIFIED)
def test_gauge_directions_are_symmetries_of_the_rows(name):
    """A gauge direction lowers its pivot, raises an objective, moves no pin or other pivot, keeps every row (every row of
    two or more variables not built from the previous solve's scales exactly) and the desiderata, now and far along."""
    for a in analyses(name):
        cert, x = a.lp, a.lp.point
        for g in a.certificate.gauge:
            d = g.dir
            assert d[g.pivot] < 0 and any(d[i] > 0 for i in cert.order)
            assert all(d[i] == 0 for i in cert.pins) and all(d[q] == 0 for q in a.certificate.pivots if q != g.pivot)
            for r, (form, _) in enumerate(cert.rows):
                value = sum(c * d[i] for i, c in form.items())
                assert value <= 0 and (len(form) < 2 or r in cert.frozen or value == 0), cert.whys[r]
            for t in (1, 1000):
                moved = [xi + t * di for xi, di in zip(x, d)]
                assert satisfies(cert.rows, moved)
                assert all(any(satisfies([r], moved) for r in alternatives) for alternatives in cert.disjunctions)


def _direction(a, g) -> dict[Var, F]:
    return {v: g.dir[a.call.variables.index(v)] for v in a.call.order if g.dir[a.call.variables.index(v)] != 0}


@pytest.mark.parametrize("name", CERTIFIED)
def test_gauge_directions_are_symmetries_of_the_derivations_tensors(name):
    """Every certified gauge direction of every solve (single axes and rays), on the derivation's tensors
    (`solve.evaluate` at x* + direction, exact scales, not the LP): every tensor read against an O(1) scale (a norm's eps
    included) and every tensor the loss reads keeps its forward scale, its change and its gradient; at every op whose forward rule has several terms
    (a sum, a max) all terms move together with the output; the direction does move some tensor. Only tensors that power-law
    ops (linear, gain, norm, ...) read alone move, each as a rescaling (forward and change by c, gradient by 1/c), and
    every parameter's init and update move together."""
    _, d, _, _ = certificates(name)
    checked = 0
    for a in analyses(name):
        for g in a.certificate.gauge:
            direction = _direction(a, g)
            problems = uq.symmetry_problems(d, a.call, direction)
            assert problems == [], (name, g.pivot)
            moved = {v: a.call.solution[v] + c for v, c in _direction(a, g).items()}
            effects = uq.effects_at(d, a.call, moved)
            assert effects and all(not (k.startswith("delta[") and v > 0) for k, v in effects.items()), g.pivot
            checked += 1
    assert checked or not any(a.certificate.gauge for a in analyses(name))


def test_the_symmetry_check_rejects_what_is_not_one():
    """The check can fail: the relu MLP's gauge moves a tanh MLP's pre-activations (which the tanh reads), and lowering one
    weight's scale alone moves one term of the bias's sum and not the other."""
    a = analyses("MlpAdam")[0]
    g = a.certificate.gauge[0]
    tanh = derive_for(mlp(act="tanh"), ADAM)
    (call,) = sc.capture(lambda: solve.derive(tanh.graph, tanh.assumptions, *tanh.derived_with))
    problems = uq.symmetry_problems(tanh, call, _direction(a, g))
    assert any("b_in" in p or "b_h1" in p for p in problems), problems
    alone = {Var("sigma", "W_in"): F(-1)}
    relu = certificates("MlpAdam")[1]
    assert any("terms move" in p for p in uq.symmetry_problems(relu, a.call, alone))


def test_the_symmetry_check_rejects_a_lazier_update_and_an_unrescaled_tensor():
    """A rescaling moves a parameter's init and update together, and a tensor's forward, change and inverse gradient
    together: lowering a hidden weight's update alone (its change dominated, no tensor scale moves) breaks the first;
    lowering the input layer's update moves its output's change and not its forward, which breaks the second."""
    a = analyses("MlpAdam")[0]
    relu = certificates("MlpAdam")[1]
    assert uq.symmetry_problems(relu, a.call, {Var("mu", "W_h1"): F(-1)}) == [
        "W_h1's init and update move apart: t^(-1/2), t^-1 to t^(-1/2), t^-2"]
    problems = uq.symmetry_problems(relu, a.call, {Var("mu", "W_in"): F(-1)})
    assert any(p.startswith("W_in is not rescaled") for p in problems), problems


def test_symmetry_check_rejects_one_term_rule_disagreeing_with_output():
    analysis = analyses("MlpAdam")[0]
    gauge = analysis.certificate.gauge[0]
    derivation = certificates("MlpAdam")[1]
    graph, _, evaluate = uq._along(derivation, analysis.call)
    base, _, _ = evaluate(analysis.call.solution)
    direction = _direction(analysis, gauge)
    shifted = {**analysis.call.solution,
               **{var: analysis.call.solution[var] + change for var, change in direction.items()}}
    alt, _, _ = evaluate(shifted)
    op = next(op for op in graph.ops if op.kind == "act")
    assert alt.forward[op.output.name].get("t") - base.forward[op.output.name].get("t") == -1
    problem = uq._forward_term_problem(
        op, [Mono()], [Mono()], base.forward[op.output.name], alt.forward[op.output.name])
    assert problem == "act h0: terms move by [Fraction(-1, 1), Fraction(0, 1)]"


def test_certified_forward_inventory_is_the_shipped_inventory():
    assert primitives.FORWARD_HOMOGENEITY_CERTIFICATES == (
        ("stream", "forwardPrim_stream_homogeneous"),
        ("stop_gradient", "forwardPrim_stopGradient_homogeneous"),
        ("depth_stack", "forwardPrim_depthStack_homogeneous"),
    )


@pytest.mark.parametrize("kind,theorem", primitives.FORWARD_HOMOGENEITY_CERTIFICATES)
def test_certified_forward_rule_mutation_fails_shape_check(monkeypatch, kind, theorem):
    graph = Graph()
    d = graph.dim("d", width=1)
    x = graph.input("x", d)
    if kind == "stream":
        output = graph.stream(x, "out", depth=Mono())
    elif kind == "depth_stack":
        output = graph.depth_stack(x, "out", depth=Mono())
    else:
        output = graph.stop_gradient(x, "out")
    primitive = primitives.PRIMITIVES[kind]

    def changed(op, xs, p, ctx):
        return [Mono()]

    monkeypatch.setitem(vars(primitive), "forward", changed)
    with pytest.raises(
            RuntimeError,
            match=rf"^{kind} out: forward rule is inconsistent with {theorem}$"):
        rules.forward(output.producer, [Mono.of(width=1)], None, None)


def test_certified_forward_rule_mutation_fails_effect_check(monkeypatch):
    graph = Graph()
    d = graph.dim("d", width=1)
    output = graph.stream(graph.input("x", d), "out", depth=Mono())
    primitive = primitives.PRIMITIVES["stream"]

    def changed(op, xs, p, ctx):
        ctx.effects.append(xs[0].get("width"))
        return [xs[0]]

    monkeypatch.setitem(vars(primitive), "forward", changed)
    ctx = uq.solve._EvalContext(graph, Assumptions(), {})
    ctx.effects = []
    with pytest.raises(
            RuntimeError,
            match="^stream out: forward rule accesses context, inconsistent with forwardPrim_stream_homogeneous$"):
        rules.forward(output.producer, [Mono.of(width=2)], None, ctx)
    assert ctx.effects == []


@pytest.mark.parametrize("kind,theorem", primitives.FORWARD_HOMOGENEITY_CERTIFICATES)
def test_certified_forward_rule_declaring_a_regime_read_is_rejected(monkeypatch, kind, theorem):
    graph = Graph()
    d = graph.dim("d", width=1)
    x = graph.input("x", d)
    output = (graph.stream(x, "out", depth=Mono()) if kind == "stream" else
              graph.depth_stack(x, "out", depth=Mono()) if kind == "depth_stack" else
              graph.stop_gradient(x, "out"))
    monkeypatch.setitem(vars(primitives.PRIMITIVES[kind]), "declared_regime_reads",
                       lambda op: (RegimeRead(0, "probe", False, Mono()),))
    with pytest.raises(RuntimeError, match=rf"^{kind} out: certified forward rule declares regime reads, "
                                           rf"inconsistent with {theorem}$"):
        rules.forward(output.producer, [Mono.of(width=1)], None, None)


@pytest.mark.parametrize("kind,theorem", primitives.FORWARD_HOMOGENEITY_CERTIFICATES)
def test_certified_forward_inventory_mutation_fails_linkage(monkeypatch, kind, theorem):
    changed = tuple((entry_kind, theorem + "_stale" if entry_kind == kind else entry_theorem)
                    for entry_kind, entry_theorem in primitives.FORWARD_HOMOGENEITY_CERTIFICATES)
    monkeypatch.setattr(primitives, "FORWARD_HOMOGENEITY_CERTIFICATES", changed)
    graph = Graph()
    d = graph.dim("d", width=1)
    x = graph.input("x", d)
    output = (graph.stream(x, "out", depth=Mono()) if kind == "stream" else
              graph.depth_stack(x, "out", depth=Mono()) if kind == "depth_stack" else
              graph.stop_gradient(x, "out"))
    with pytest.raises(RuntimeError, match=rf"{kind} out: .*stale"):
        rules.forward(output.producer, [Mono.of(width=1)], None, None)


@pytest.mark.parametrize("name", CERTIFIED)
def test_the_gauge_cone_stays_in_S_with_the_slack_of_every_exact_row(name):
    """x* plus nonnegative multiples of all the gauge directions together (not one at a time) is in S, keeps the pins and the
    loss's tensors, and keeps the slack of every row of two or more variables that is not frozen exactly
    (Lean: the one-sided cone conjunct of `Uniqueness.Sound`)."""
    rng = random.Random(3)
    for a in analyses(name):
        cert, x, gauge = a.lp, a.lp.point, a.certificate.gauge
        for _ in range(3):
            c = [F(rng.randint(0, 4), rng.randint(1, 3)) for _ in gauge]
            z = [x[i] + sum(ck * g.dir[i] for ck, g in zip(c, gauge)) for i in range(len(x))]
            assert _in_space(cert, z)
            assert all(z[i] == x[i] for i in cert.pins + cert.loss)
            for r, (form, _) in enumerate(cert.rows):
                if len(form) >= 2 and r not in cert.frozen:
                    assert sum(k * z[i] for i, k in form.items()) == sum(k * x[i] for i, k in form.items())


@pytest.mark.parametrize("name", ["MlpAdam", "DeepTransformerAdam", "NgptAdam", "DeepTiedAdam", "AttentionScaledAdam",
                                  "PrenormTanhHalfSgd"])
def test_maximising_the_pivots_first_returns_the_engine_point(name):
    """For the solve's actual feasible set, maximising its analysed pivots first and the remaining objectives in any
    order gives the engine point (the pivots are maximised, not fixed)."""
    rng = random.Random(1)
    checked = 0
    for call in certificates(name)[2]:
        a = uq.analyse(dataclasses.replace(call, desiderata=call.requested))
        plain = [(d.alternatives[0], d.why) for d in call.requested if len(d.alternatives) == 1]
        choices = tuple(d for d in call.requested if len(d.alternatives) > 1)
        pivots = [call.variables[p] for p in a.certificate.pivots]
        others = [v for v in call.order if v not in pivots and v not in call.pinned]
        for _ in range(4):
            order = pivots + rng.sample(others, len(others))
            got = solve._solve_axis(call.rows + plain, call.variables, order, call.axis, call.pinned, choices)
            assert all(got[v] == call.solution[v] for v in call.order if v not in call.pinned), (name, order[:3])
            checked += 1
    assert checked


def test_imposed_scale_remains_in_the_certified_solve_feasible_set():
    calls = sc.capture(derivations()["PrenormTanhHalfSgd"][1])
    call = next(call for call in calls if call.axis == "depth")
    sigma = Var("sigma", "W")
    order = [Var("mu", "U"), Var("sigma", "v"), Var("sigma", "U"),
             Var("mu", "v"), Var("mu", "W"), sigma]
    plain = [(item.alternatives[0], item.why) for item in call.requested if len(item.alternatives) == 1]
    constrained = solve._solve_axis(call.rows + plain, call.variables, order, call.axis, call.pinned)
    assert constrained[sigma] == 0
    imposed = [term for item in call.requested if item.family == "imposed_scale" for term in item.alternatives]
    at_solution = [term.const.get("depth") + sum(c * constrained[v] for v, c in term.coeffs) for term in imposed]
    at_shifted = [term.const.get("depth") + sum(c * (Fraction(-1, 2) if v == sigma else constrained[v])
                                                  for v, c in term.coeffs) for term in imposed]
    assert at_solution == [0]
    assert at_shifted == [Fraction(1, 2)]


@pytest.mark.parametrize("name", ["MlpAdam", "DeepTransformerAdam", "NgptAdam", "AttentionScaledAdam"])
def test_sampled_orders_that_have_an_optimum_land_on_the_gauge_cone(name):
    """A measurement on shipped derivations, not the false general all-orders claim."""
    rng = random.Random(7)
    for call, a in zip(certificates(name)[2], analyses(name)):
        if not a.certificate.gauge:
            continue
        plain = [(d.alternatives[0], d.why) for d in call.desiderata if len(d.alternatives) == 1]
        choices = tuple(d for d in call.desiderata if len(d.alternatives) > 1)
        checked = unbounded = 0
        for _ in range(40):
            order = list(call.order)
            for _ in range(rng.randint(1, 12)):
                k = rng.randrange(len(order) - 1)
                order[k], order[k + 1] = order[k + 1], order[k]
            try:
                y = solve._solve_axis(call.rows + plain, call.variables, order, call.axis, call.pinned, choices)
            except solve.Unbounded:
                unbounded += 1
                continue
            assert _gauge_cone_problems(a, y) == []
            checked += 1
        assert checked > 0, (name, unbounded)


def test_an_orders_lexicographic_maximum_can_be_off_the_certified_gauge_cone():
    """A finite lexicographic maximum can lie outside the certified gauge cone."""
    c = Var("mu", "c")
    call = _lp([A, B, c], [({B: -1}, 0), ({A: 1, B: 1}, 0), ({A: -1, B: -1}, 1),
                            ({c: 1, A: 1, B: 2}, 0), ({c: -1, A: -1, B: -2}, 0)])
    analysis = uq.analyse(call)
    alternative = solve._solve_axis(call.rows, call.variables, [c, A, B], "width", {})

    assert analysis.has_no_tradeoffs
    assert analysis.gauge == [uq.GaugeDirection(A, {A: F(-1), B: F(1), c: F(-1)})]
    assert solve_verdict(analysis).startswith("ok")
    assert alternative == {c: 1, A: -1, B: 0}
    assert _gauge_cone_problems(analysis, alternative) == [
        "mu[b]: expected 1 on the gauge cone, got 0",
        "mu[c]: expected -1 on the gauge cone, got 1",
    ]


def test_gauge_cone_check_rejects_a_perturbed_solution():
    analysis = analyses("MlpAdam")[0]
    perturbed = dict(analysis.call.solution)
    objective = analysis.call.order[-1]
    perturbed[objective] += 1
    assert _gauge_cone_problems(analysis, perturbed) == [
        f"{objective}: expected {analysis.call.solution[objective]} on the gauge cone, got "
        f"{analysis.call.solution[objective] + 1}"
    ]


def test_the_gauge_cone_is_not_a_product():
    """Why the quotient claim (every point of S reaches the cone) is not what the certificate says: with a pivot lowered, the
    other objectives are not simultaneously maximal. MlpAdam: lower sigma[W_in] by 1/2 (the other pivot at x*): sigma[W_out]
    can rise by 1/2, but only if mu[W_in] is lowered with it; with mu[W_in] held at x* it stays at x*. The cone point lowers
    both, a Pareto-optimal compromise among many, so a lexicographic maximum over S need not be the cone point (the
    obstruction to proving that every order's optimum lies in the cone)."""
    a = analyses("MlpAdam")[0]
    space, x = uq.Space(a.lp), a.lp.point
    ix = {n: i for i, n in enumerate(a.lp.names)}

    def best(var, **fixed):
        pinned = {**space.pins, ix["sigma[W_h1]"]: x[ix["sigma[W_h1]"]],
                  ix["sigma[W_in]"]: x[ix["sigma[W_in]"]] - F(1, 2)}
        pinned.update({ix[k.replace("_", "[", 1) + "]"]: v for k, v in fixed.items()})
        return F(space.poly.maximize({ix[var]: 1.0}, pinned).value).limit_denominator(100)

    assert best("sigma[W_out]") == x[ix["sigma[W_out]"]] + F(1, 2)
    assert best("sigma[W_out]", mu_W_in=x[ix["mu[W_in]"]]) == x[ix["sigma[W_out]"]]


@pytest.mark.parametrize("name", CERTIFIED)
def test_every_certified_point_is_the_lexicographic_maximum_over_S(name):
    """One maximality bound per objective, in the engine's order, proves x* is the lexicographic maximum over S (Lean:
    the first conjunct of `Uniqueness.Sound`); the rows' multipliers are the leaves where S is the rows."""
    for a in analyses(name):
        u = a.certificate
        assert [b.form for b in u.lex] == [{t: F(1)} for t in a.lp.order]
        assert all(b.extra == a.lp.order[:k] for k, b in enumerate(u.lex))
        assert solve_verdict(a).startswith("ok")


# ----- exactness: S relaxes the exact requirements ---------------------------------------------------------------

@cache
def _pure_order_transformer(stream="prenorm"):
    """The deep transformer derived without desiderata (the pure upstream-first order), once per stream."""
    return derive_for(deep_transformer(stream=stream), ADAM, Assumptions(desiderata=()), init_independent_of=("depth",))


@cache
def _pinned_dropout_tradeoffs():
    from tensor_engine.model_zoo.models import dropout_mlp

    d = derive_for(dropout_mlp(p=0.2), ADAM,
                   init={"W_out": Mono.of(width=F(-1, 2)), "W_h1": Mono.of(width=F(-1, 2))})
    return tuple(d.undetermined())


def test_a_new_witness_shortage_is_not_an_exact_alternative():
    g = Graph()
    x = g.linear(g.input("x", g.dim("in")), g.dim("n", width=1), "map")
    t = g.scale(g.act(x, "silu", "smooth"), Mono(), "scaled")
    g.loss(g.linear(g.act(t, "tanh", "read"), g.dim("out"), "out"))
    d = derive_for(g, ADAM, Assumptions(desiderata=("nondegenerate",)))
    call = d.uniqueness().solves[0].call
    sigma = Var("sigma", "map")
    assert call.solution[sigma] == 0 and uq.exact_at(d, call, {})
    # The update upper bound stays unit, but the only witness, the init, no longer reaches tanh.
    assert uq.exact_at(d, call, {sigma: F(-1)}) is False


def test_an_open_score_can_lose_its_witness_while_its_upper_bound_stays_unit(monkeypatch):
    from tensor_engine import core
    from tests.plants.desiderata import open_scores
    g = open_scores()
    d = derive_for(g, ADAM, Assumptions(desiderata=("nondegenerate",)))
    call = d.uniqueness().solves[0].call
    slower = {Var("mu", name): F(-2) for name in ("W_q", "W_k")}
    assert uq.exact_at(d, call, {}) and uq.exact_at(d, call, slower) is False
    monkeypatch.setattr(core, "_LIB", None)
    assert uq.exact_at(d, call, {}) is None and uq.exact_at(d, call, slower) is None


def test_an_override_and_a_declared_zero_init_have_the_same_exactness(monkeypatch):
    from tensor_engine import provenance
    from tensor_engine.assumptions import Decision, non_lazy_tensor
    for declared in (False, True):
        g = Graph()
        width = g.dim("w", width=1)
        h = g.stream(g.linear(g.input("tokens", g.dim("in")), width, "embed"), "stream", depth=Mono())
        g.loss(g.linear(g.residual(h, g.linear(h, width, "W"), "res"), g.dim("out"), "out", zero_init=declared))
        d = derive_for(g, ADAM, init={} if declared else {"out": "zero"})
        call = d.uniqueness().solves[0].call
        slower = {Var("mu", "W"): F(-2)}
        _, _, evaluate = uq._along(d, call)
        moved, _, _ = evaluate({**call.solution, **slower})
        assert "W" in d.exempt and moved.exempt == d.exempt
        fresh = dataclasses.replace(moved, reads=None, exempt=None, attained_compared=None)
        assert fresh.lazy()["W"] == Mono.of(t=-1) and fresh.exempt == d.exempt
        from tensor_engine import linting
        assert fresh.delta["W"] == Mono() and fresh.own["W"] == Mono.of(t=-1)
        own, = [item for item in linting._lazy(fresh.graph, fresh) if item.kind == "lazy" and "W" in item.params]
        assert "own update" in own.reason and own.scaling == "own update t^-1 per step with budget 1"
        solve._decide_desiderata(moved.graph, moved)
        assert any(x.name == non_lazy_tensor("W").name and x.outcome is Decision.FAILED for x in moved.decided)
        evaluate, seen = solve._evaluated, []

        def observe(graph, *args, **kwargs):
            seen.append(provenance.zero_at_init(graph.params["out"]))
            return evaluate(graph, *args, **kwargs)

        with monkeypatch.context() as replay:
            replay.setattr(solve, "_evaluated", observe)
            assert uq.exact_at(d, call, slower) is False
        assert seen and all(seen)


def test_every_witness_is_exact():
    """The pure-order transformers' choices and the pinned SP dropout MLP's choice have exact witnesses."""
    found = []
    for stream, expected in (("prenorm", ("mu[ln_attn]", "alpha[res_attn]")),
                             ("normalized", ("mu[embed]", "sigma[unembed]"))):
        choices = _pure_order_transformer(stream).uniqueness().undetermined()
        assert expected in {(str(t.objective), str(t.partner)) for t in choices}
        found.extend(choices)
    found.extend(_pinned_dropout_tradeoffs())
    assert len(found) >= 8 and all(t.exact for t in found), [str(t) for t in found if not t.exact]


def test_pinned_sp_dropout_mlp_choice_has_an_exact_nongauge_witness():
    """The LP's unbounded choice has an exact one-unit witness which changes dropout noise and a loss read."""
    (tradeoff,) = _pinned_dropout_tradeoffs()

    assert (str(tradeoff.objective), str(tradeoff.partner), tradeoff.gain) == (
        "sigma[W_in]", "mu[W_h1]", None)
    assert tradeoff.exact
    assert tradeoff.competitors == {
        Var("sigma", "W_in"): F(-1), Var("mu", "W_in"): F(-1), Var("mu", "W_out"): F(-1, 2)}
    assert tradeoff.comoving == {Var("mu", "W_h1"): F(1)}
    assert tradeoff.effects["noise[drop0]"] == F(-1)
    assert "delta[h1]" not in tradeoff.effects
    assert "forward[W_out] moves by -1" in tradeoff.symmetry_obstructions


@pytest.mark.parametrize("name", ["MlpAdam", "DeepTransformerAdam"])
def test_S_contains_every_exact_solution_so_its_bounds_hold_on_the_exact_set(name):
    """The bound variables of the LP take the exact scales, so every exactly stable point that meets the desiderata exactly
    extends to a point of S: a bound proved over S holds over the exact set, and the engine's point, which is exact, is the
    exact set's lexicographic maximum too. Random exact points near x* (objectives lowered at random) extend to S."""
    rng = random.Random(5)
    _, d, calls, certs = certificates(name)
    tested = 0
    for call, cert in zip(calls, certs):
        if not isinstance(call.axis, str):
            continue
        index = {v: i for i, v in enumerate(call.variables)}
        for _ in range(30):
            moved = {v: call.solution[v] - F(rng.randint(0, 2), 2) for v in rng.sample(call.order, 3)
                     if v not in call.pinned}
            if not uq.exact_at(d, call, moved):
                continue
            fixed = {i: call.solution[v] for v, i in index.items() if v in call.pinned}
            fixed.update({index[v]: moved.get(v, call.solution[v]) for v in call.order if v not in call.pinned})
            rows = cert.rows[:cert.base_row_count]
            chosen = carriers(rows, len(cert.names), fixed, cert.disjunctions)          # raises if not in S
            complete_point(rows + chosen, len(cert.names), fixed)
            tested += 1
    assert tested >= 3, tested


@pytest.mark.parametrize("name", ["MlpAdam", "DeepTransformerAdam", "NgptAdam", "DeepTiedAdam"])
def test_the_gauge_fixed_corollary_holds_for_the_engines_solver(name):
    """Lean's `Sound`, last clause, run through `solve._solve_axis`: with the pivots fixed at x*, random priority orders
    over the other objectives return x* (over the rows and the desiderata)."""
    rng = random.Random(0)
    checked = 0
    for call, a in zip(certificates(name)[2], analyses(name)):
        plain = [(d.alternatives[0], d.why) for d in call.desiderata if len(d.alternatives) == 1]
        choices = tuple(d for d in call.desiderata if len(d.alternatives) > 1)
        pivots = {call.variables[p]: a.lp.point[p] for p in a.certificate.pivots}
        free = [v for v in call.order if v not in call.pinned and v not in pivots]
        for _ in range(4):
            order = rng.sample(free, len(free))
            got = solve._solve_axis(call.rows + plain, call.variables, order, call.axis, {**call.pinned, **pivots},
                                    choices)
            assert all(got[v] == call.solution[v] for v in order), (name, call.axis, order)
            checked += 1
    assert checked >= 3


def test_an_order_that_maximises_a_gauge_partner_first_is_unbounded():
    """The complement: ungauged, an order that maximises a downstream partner first has no maximum (the gauge is a
    recession direction): a `DerivationError`, never another answer."""
    (a,) = analyses("MlpAdam")
    call = a.call
    partners = [v for v in call.order if v not in a.determined]
    assert partners
    for v in partners:
        with pytest.raises(solve.DerivationError):
            solve._solve_axis(call.rows, call.variables, [v] + [u for u in call.order if u != v], call.axis,
                              call.pinned)


@pytest.mark.parametrize("name", CERTIFIED)
def test_reported_quantities_are_unique_on_the_optimal_face(name):
    for a in analyses(name):
        reported = {v for v in a.call.variables if v.kind in uq.REPORTED}
        assert set(a.face) == reported and a.face_unique
        for v, (low, high) in a.face.items():
            assert low == high == a.lp.point[a.call.variables.index(v)]
        assert len(a.certificate.face) == 2 * len(reported)      # both directions of every quantity are certified


# ----- the reference models --------------------------------------------------------------------------

def test_the_mlps_gauge_is_one_direction_per_hidden_tensor():
    """A relu MLP: each hidden tensor's scale is a gauge. W_in's init and update scale (and its bias) raised while
    the next layer's and the readout's are lowered: two pivots, sigma[W_in] and sigma[W_h1]."""
    (a,) = analyses("MlpAdam")
    assert [str(v) for v in a.pivots] == ["sigma[W_in]", "sigma[W_h1]"] and a.rigid == []
    first, second = a.gauge
    assert {str(v): c for v, c in first.direction.items()} == {
        "sigma[W_in]": -1, "mu[W_in]": -1, "mu[b_in]": -1, "mu[b_h1]": -1, "sigma[W_out]": 1, "mu[W_out]": 1}
    assert {str(v): c for v, c in second.direction.items()} == {
        "sigma[W_h1]": -1, "mu[W_h1]": -1, "mu[b_h1]": -1, "sigma[W_out]": 1, "mu[W_out]": 1}


def test_a_single_layer_is_determined():
    g = Graph()
    g.loss(g.linear(g.input("x", g.dim("hidden", width=1), encoding="dense"), g.dim("out"), "W"))
    for optimizer in (ADAM, SGD):
        report = derive_for(g, optimizer).uniqueness()
        (a,) = report.solves
        assert report.has_no_choices and a.pivots == [] and a.gauge == [] and len(a.determined) == len(a.lp.order)
        assert a.certificate.bounds and all(b.extra == [] for b in a.certificate.bounds)


def test_the_residual_multipliers_are_determined_on_depth():
    """alpha[res_attn] and alpha[res_mlp] are determined at L^-1 on depth, with no pivot: the non-laziness desideratum
    decides what the order used to."""
    d = derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))
    depth = [s for s in d.uniqueness().solves if s.call.axis == "depth"][0]
    assert depth.pivots == [] and {Var("alpha", "res_attn"), Var("alpha", "res_mlp")} <= set(depth.determined)
    assert d.factors["res_attn"] == d.factors["res_mlp"] == Mono.of(depth=-1)
    assert d.undetermined() == [] and d.unmet() == {}


def test_uniqueness_readers_refuse_an_unsettled_evaluation(monkeypatch):
    """The uniqueness readers report a refused stream solve as unavailable."""
    d = derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))
    call = next(c for c in sc.capture(lambda: solve.derive(d.graph, d.assumptions, *d.derived_with))
                if c.axis == "depth")
    assert uq.effects_at(d, call, {}) == {} and uq.exact_at(d, call, {}) is not None

    def reject(*args, **kwargs):
        raise CertificateValidationError("rejected replay")

    with monkeypatch.context() as replay:
        replay.setattr(solve, "_evaluated", reject)
        for reader in (uq.effects_at, uq.exact_at, uq.symmetry_problems):
            with pytest.raises(CertificateValidationError, match="rejected replay"):
                reader(d, call, {})

    def refuse(*args):
        raise solve.Unsolved("test refusal")

    monkeypatch.setattr(solve, "SOLVE_AFTER", 1)
    monkeypatch.setattr(solve, "_least_fixed_point", refuse)
    assert uq.effects_at(d, call, {}) is None and uq.exact_at(d, call, {}) is None
    (problem,) = uq.symmetry_problems(d, call, {})
    assert problem.startswith("does not evaluate: an evaluation did not settle; no reading is taken off it: residual "
                              "stream"), problem


def test_a_rescaling_that_moves_a_norm_input_is_a_choice_not_a_gauge():
    """The tied-embedding rescaling (sigma, mu of the embedding, the residual multipliers down, the unembedding up) moves
    the stream a norm reads at its eps boundary: in both signs `symmetry_problems` rejects it, so no analysed gauge
    contains it and its pivot is a choice."""
    a = [a for a in analyses("DeepTiedAdam") if a.call.axis == "width"][0]
    assert all(str(g.pivot) != "sigma[embed]" for g in a.gauge)
    (choice,) = a.tradeoffs
    assert str(choice.objective) == "sigma[embed]" and str(choice.partner) == "alpha[unembed]"
    direction = {Var("sigma", "embed"): F(-1), Var("mu", "embed"): F(-1), Var("alpha", "res_attn"): F(-1),
                 Var("alpha", "res_mlp"): F(-1), Var("alpha", "unembed"): F(1)}
    d = certificates("DeepTiedAdam")[1]
    for signed in (direction, {variable: -coefficient for variable, coefficient in direction.items()}):
        assert any("forward[stream] moves" in problem for problem in uq.symmetry_problems(d, a.call, signed))
    assert not a.lp.frozen


# ----- small synthetic LPs -----------------------------------------------------------------------------

def _lp(order, rows, desiderata=()):
    """The LexSolve of max-in-order over rows 'sum coef * var <= bound' (over the width axis)."""
    variables = sorted({v for coefs, _ in rows for v in coefs} | set(order), key=lambda v: (v.kind, v.owner))
    built = [(Affine(Mono.of(width=-b), tuple((v, F(c)) for v, c in coefs.items())), f"row {k}")
             for k, (coefs, b) in enumerate(rows)]
    plain = [(d.alternatives[0], d.why) for d in desiderata if len(d.alternatives) == 1]
    choices = tuple(d for d in desiderata if len(d.alternatives) > 1)
    try:
        solution = solve._solve_axis(built + plain, variables, order, "width", {}, choices)
    except solve.Infeasible:                         # forced violation: the engine keeps the order's solution
        solution = solve._solve_axis(built, variables, order, "width", {})
    return sc.LexSolve(built, variables, order, "width", {}, solution, tuple(desiderata))


A, B = Var("mu", "a"), Var("mu", "b")


def _alt(coefs, bound=0):
    return Affine(Mono.of(width=-bound), tuple((v, F(c)) for v, c in coefs.items()))


def test_a_chain_is_a_gauge():
    """a <= 0, a + b <= 0: b is unbounded alone (lower a), but not once the pivot a is fixed; (-1, +1) is the symmetry."""
    a = uq.analyse(_lp([A, B], [({A: 1}, 0), ({A: 1, B: 1}, 0)]))
    assert a.has_no_tradeoffs and [str(v) for v in a.pivots] == ["mu[a]"] and a.determined == [A]
    (g,) = a.gauge
    assert g.pivot == A and g.direction == {A: -1, B: 1}
    assert solve_verdict(a).startswith("ok")


def test_a_bounded_tradeoff_is_a_choice():
    """a + b <= 1, a <= 1, b <= 1: b reaches 1 by lowering a, and nothing is a symmetry (a + b changes): a choice."""
    a = uq.analyse(_lp([A, B], [({A: 1, B: 1}, 1), ({A: 1}, 1), ({B: 1}, 1), ({A: -1}, 1), ({B: -1}, 1)]))
    assert not a.has_no_tradeoffs and a.gauge == []
    (t,) = a.tradeoffs
    assert (t.objective, t.partner, t.engine, t.gain) == (A, B, 1, 1)
    assert t.alternative[B] == 1 and t.alternative[A] < t.engine        # any point of S where b rises costs a something
    assert t.competitors == {A: t.alternative[A] - t.engine} and t.comoving == {B: 1}
    assert solve_verdict(a).startswith("ok") and "choice" in str(t)


@pytest.mark.parametrize("relaxed_cap", [None, 3])
def test_tradeoff_gain_is_the_union_maximum(relaxed_cap):
    cases = _alt({A: -1}, 1), _alt({B: 1}, 2)
    rows = [({A: 1}, 0), ({A: 1, B: 1}, 0)]
    if relaxed_cap is not None:
        rows.append(({B: 1}, relaxed_cap))
    call = _lp([A, B], rows, [witnessed("non_lazy", cases, "split")])
    analysis = uq.analyse(call)
    space = uq.Space(analysis.lp)
    relaxed = space.poly.maximize({call.variables.index(B): 1.0})
    assert relaxed.value == relaxed_cap
    (tradeoff,) = analysis.tradeoffs
    assert (tradeoff.objective, tradeoff.partner, tradeoff.gain) == (A, B, 2)
    assert "up to 2" in str(tradeoff) and "unbounded" not in str(tradeoff)
    assert solve_verdict(analysis).startswith("ok")


def test_a_gain_whose_case_split_runs_out_of_budget_is_reported_as_not_computed(monkeypatch):
    """The partner's maximum over the union of the desiderata's alternatives is a budgeted search (`solve._enforce`):
    out of budget, the choice is reported with the witness's rise as what is known, not raised. A partner unbounded
    on the witness's own piece (a <= 0, a + b <= 0, 2a + b <= 0: no gauge, b <= a) is unbounded without the search."""
    split = witnessed("non_lazy", (_alt({A: -1}, 1), _alt({B: 1}, 2)), "split")
    calls = [_lp([A, B], [({A: 1}, 0), ({A: 1, B: 1}, 0)], [split]),
             _lp([A, B], [({A: 1}, 0), ({A: 1, B: 1}, 0), ({A: 2, B: 1}, 0)])]
    certs = [sc.certify(call, "lp") for call in calls]         # the levels' solves search the union too
    searched = [uq.analyse(call, cert).tradeoffs for call, cert in zip(calls, certs)]
    assert [[(t.objective, t.partner, t.gain, t.gain_unchecked) for t in ts] for ts in searched] == [
        [(A, B, 2, "")], [(A, B, None, "")]]
    why = "the case split over the desiderata's alternatives is too large"

    def out_of_budget(*args):
        raise CaseSplitLimitError(why)

    monkeypatch.setattr(solve, "_enforce", out_of_budget)
    (bounded,), (unbounded,) = [uq.analyse(call, cert).tradeoffs for call, cert in zip(calls, certs)]
    (known,), (free,) = searched
    assert (bounded.alternative, unbounded.alternative) == (known.alternative, free.alternative)
    assert bounded.gain is None and bounded.gain_unchecked == why
    assert f"rises (to {bounded.alternative[B]} at least; maximum not computed: {why})" in str(bounded)
    assert unbounded.gain is None and unbounded.gain_unchecked == "" and "rises (unbounded)" in str(unbounded)


def test_a_pivot_determined_both_ways_is_rigid():
    """a <= 0 and -a <= 0 pin a; a + b <= 0 then determines b: a is rigid wherever it is a pivot (b alone is bounded
    too, so there may be no pivot at all)."""
    a = uq.analyse(_lp([A, B], [({A: 1}, 0), ({A: -1}, 0), ({A: 1, B: 1}, 0)]))
    assert a.has_no_tradeoffs and a.gauge == [] and a.pivots == []
    assert solve_verdict(a).startswith("ok")


def test_a_case_split_bounds_what_the_rows_do_not():
    """a <= 0, a + b <= 0 and (a >= 0 or b <= 0): b <= 0 over each case, so b is determined (no pivot, no gauge) although
    the rows alone leave it unbounded; the proof is a split."""
    cases = _alt({A: -1}), _alt({B: 1})
    a = uq.analyse(_lp([A, B], [({A: 1}, 0), ({A: 1, B: 1}, 0)], [witnessed("non_lazy", cases, "split")]))
    assert a.pivots == [] and a.determined == [A, B]
    (b,) = [b for b in a.certificate.bounds if b.form == {1: F(1)}]
    assert b.proof[0] == "split" and len(b.proof[2]) == 2
    assert solve_verdict(a).startswith("ok")


def test_a_forced_violation_is_held_to_its_level():
    """The desideratum b >= 0 cannot hold (b <= -1): x* is held to the least violation, 1, for that desideratum alone."""
    forced = witnessed("nondegenerate", (_alt({B: -1}),), "b >= 0")
    call = _lp([B], [({B: 1}, -1)], [forced])
    cert = sc.certify(call, "lp")
    assert cert.levels == [-1] and verify(cert) == []
    assert uq.analyse(call, cert).has_no_tradeoffs


def test_a_violation_is_per_desideratum():
    """One forced violation does not excuse the others: each is held to its own level."""
    forced = witnessed("nondegenerate", (_alt({B: -1}),), "b >= 0")
    met = witnessed("nondegenerate", (_alt({A: -1}),), "a >= 0")
    call = _lp([A, B], [({A: 1}, 0), ({B: 1}, -1)], [forced, met])
    assert sc.certify(call, "lp").levels == [-1, 0]


# ----- the derivation's report ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["MlpAdam", "DeepTransformerAdam"])
def test_report_reruns_the_derivations_solves(name):
    """`report(d)` (which re-runs `derive` with `Derivation.derived_with`) analyses the same solves that capturing the
    original call gives."""
    d = certificates(name)[1]
    calls = sc.capture(lambda: solve.derive(d.graph, d.assumptions, *d.derived_with))
    report = uq.report(d)
    assert len(report.solves) == len(calls) and report.has_no_choices
    for call, solved in zip(calls, report.solves):
        got = solved.call
        assert (got.variables, got.order, got.axis, got.pinned, got.solution) == \
            (call.variables, call.order, call.axis, call.pinned, call.solution)
        mine = uq.analyse(call)
        assert (mine.determined, mine.pivots, mine.face) == (solved.determined, solved.pivots, solved.face)


def test_the_derivation_reports_its_uniqueness():
    d = derive_for(mlp(), ADAM)
    assert d.undetermined() == [] and [str(g.pivot) for _, g in d.gauge()] == ["sigma[W_in]", "sigma[W_h1]"]
    assert d.uniqueness() is d.uniqueness()                     # computed once
    assert "2 gauge directions" in d.uniqueness().summary()[0]
    d = _pure_order_transformer()
    assert {(str(t.objective), str(t.partner)) for t in d.undetermined()} >= {("mu[ln_attn]", "alpha[res_attn]")}


def test_the_cached_pure_order_transformer_equals_a_fresh_derivation():
    for stream in ("prenorm", "normalized"):
        cached, fresh = _pure_order_transformer(stream), _pure_order_transformer.__wrapped__(stream)
        assert parameterize(cached, ADAM) == parameterize(fresh, ADAM)      # graphs compare by identity
        assert [str(t) for t in cached.undetermined()] == [str(t) for t in fresh.undetermined()]
        assert ([(str(t), t.exact) for t in cached.uniqueness().undetermined()]
                == [(str(t), t.exact) for t in fresh.uniqueness().undetermined()])
        assert cached.uniqueness().summary() == fresh.uniqueness().summary()


def test_a_gain_is_called_unbounded_only_on_an_exact_ray():
    """`uniqueness._ray`: x <= y with y free has the exact ray (1, 1) along x; x <= y with y held, and x <= 1, have
    none."""
    one, half = Fraction(1), Fraction(1, 2)
    rows = [({0: one, 1: -one}, half)]
    ray = uq._ray(rows, 2, {}, 0)
    assert ray[0] == 1 and all(sum(c * ray[i] for i, c in form.items()) <= 0 for form, _ in rows)
    assert uq._ray(rows, 2, {1: half}, 0) is None
    assert uq._ray([({0: one}, one)], 1, {}, 0) is None



def _rounding_tie(*alternatives):
    """The bounded tradeoff |a| + b <= 1 (a, b in [-1, 1]; x* = (1, 0)) with the desideratum (``alternatives``): b's
    maximiser, the witness's float point, is (0, 1)."""
    rows = [({A: 1, B: 1}, 1), ({A: -1, B: 1}, 1), ({A: 1}, 1), ({B: 1}, 1), ({A: -1}, 1), ({B: -1}, 1)]
    return _lp([A, B], rows, [witnessed("non_lazy", alternatives, "tie")])


TINY = F(1, 10 ** 8)        # below `HELD`: a float point violating a row by it holds the row


@pytest.mark.parametrize("first", [True, False])
def test_a_witness_skips_a_tied_alternative_that_rounding_breaks(first):
    """At (0, 1), a <= -TINY ties with b <= 2: rounded, a is 0 and only b <= 2 holds. The witness lies on it, exactly,
    whichever alternative comes first."""
    assert TINY < uq.HELD
    broken, held = _alt({A: 1}, -TINY), _alt({B: 1}, 2)
    a = uq.analyse(_rounding_tie(*((broken, held) if first else (held, broken))))
    (t,) = a.tradeoffs
    assert (t.objective, t.partner, t.alternative) == (A, B, {A: 0, B: 1})
    assert solve_verdict(a).startswith("ok")


def test_a_bound_neither_alternative_decides_once_rounded_is_refused():
    """At (0, 1), a <= -TINY and b <= 1 - TINY both hold within `HELD` and neither once rounded: no dual bound and no
    exact point decides b's rise, which is refused (not reported from the float point)."""
    with pytest.raises(CertificateValidationError, match="made exact neither by a dual bound nor by a point beating it"):
        uq.analyse(_rounding_tie(_alt({A: 1}, -TINY), _alt({B: 1}, 1 - TINY)))
