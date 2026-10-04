"""Order independence up to gauge of the lexicographic solves (`tensor_engine/uniqueness.py`, claim
`uniqueness_certificate`).

`solve._solve_axis` maximises the objectives (sigma, mu, alpha, ...) one after another over the stability rows and the
desiderata (nondegenerate reads, non-lazy tensors: `Assumptions.desiderata`). Here: for every certified derivation
(tools/solver_certificates.py) every solve is order independent up to a gauge (no choice), its uniqueness data verifies
in exact arithmetic (as Lean's `Solver.uniqueOk`), the negative controls are rejected, the pivots and the symmetry
directions are what the analysis says they are, and the engine's solver agrees with the gauge-fixed corollary on random
priority orders. Then the analysis on small synthetic LPs (a gauge, a choice, a rigid pivot, a case split, a forced
violation), the hook that lets `report` re-run a derivation's solves, and the derivation's own report."""
import dataclasses
import random
import re
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Assumptions, Graph, Mono, derive_for, solve
from tensor_engine import uniqueness as uq
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.exponents import Affine, Var
from tests.models import deep_transformer, mlp
from tools.solver_certificates import CERTIFIED, analyses, certificates, uniqueness

F = Fraction


# ----- every certified derivation --------------------------------------------------------------------

@pytest.mark.parametrize("name", CERTIFIED)
def test_every_certified_solve_is_order_independent_up_to_gauge(name):
    """No choice on any axis of any certified derivation: every pivot is moved by a symmetry or determined both
    ways. (Without the desiderata the order decides alpha = 1 against 1/2, the nGPT readout and the gelu's gauge:
    `test_uniqueness_anomalies.py`.)"""
    for a in analyses(name):
        assert a.order_independent and a.tradeoffs == [], (name, uq.axis_name(a.call.axis), a.tradeoffs)
        assert {str(v) for v in a.pivots} == {str(g.pivot) for g in a.gauge} | {str(v) for v in a.rigid}


@pytest.mark.parametrize("name", CERTIFIED)
def test_uniqueness_certificates_verify(name):
    certs = uniqueness(name)
    assert len(certs) == len(certificates(name)[3])
    for u in certs:
        assert sc.verify_uniqueness(u) == [], u.label


@pytest.mark.parametrize("name", CERTIFIED)
def test_negative_controls_are_rejected(name):
    """Each way of making the data wrong is caught (`_uniqueness_controls` raises if one is not), and some more."""
    certs = list(uniqueness(name))
    sc._uniqueness_controls(certs)
    for u in certs:
        for k, b in enumerate(u.bounds[:3]):
            mangled = dataclasses.replace(b, proof=("leaf", {}))
            assert sc.verify_uniqueness(dataclasses.replace(u, bounds=u.bounds[:k] + [mangled] + u.bounds[k + 1:])) != []
        if u.pivots:
            assert sc.verify_uniqueness(dataclasses.replace(u, pivots=u.pivots[:-1])) != []
        for g in u.gauge[:2]:
            rest = [h for h in u.gauge if h is not g]
            unlowered = list(g.dir)
            unlowered[g.pivot] = F(0)
            assert sc.verify_uniqueness(dataclasses.replace(u, gauge=[sc.Gauge(g.pivot, unlowered)] + rest)) != []
            for i in u.lp.pins[:1]:       # a symmetry that moves a pin
                moved = list(g.dir)
                moved[i] = F(1)
                assert sc.verify_uniqueness(dataclasses.replace(u, gauge=[sc.Gauge(g.pivot, moved)] + rest)) != []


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
            assert any(g.pivot == p for g in u.gauge) or any(b.form == {p: F(-1)} for b in u.bounds)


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
                assert sc._feasible(cert.rows, moved)
                assert all(any(sc._holds(r, moved) for r in alternatives) for alternatives in cert.disjunctions)


def _direction(a, g) -> dict[Var, F]:
    return {v: g.dir[a.call.variables.index(v)] for v in a.call.order if g.dir[a.call.variables.index(v)] != 0}


@pytest.mark.parametrize("name", CERTIFIED)
def test_gauge_directions_are_symmetries_of_the_derivations_tensors(name):
    """Every certified gauge direction of every solve (single axes and rays), on the derivation's tensors
    (`solve.evaluate` at x* + direction, exact scales, not the LP): every tensor a saturating op reads and every tensor the
    loss reads keeps its forward scale, its change and its gradient; at every op whose forward rule has several terms
    (a sum, a max) all terms move together with the output; the direction does move some tensor. Only tensors that power-law
    ops (linear, gain, norm, ...) read alone move."""
    _, d, _, _ = certificates(name)
    checked = 0
    for a in analyses(name):
        for g in a.certificate.gauge:
            assert uq.symmetry_problems(d, a.call, _direction(a, g)) == [], (name, g.pivot)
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


@pytest.mark.parametrize("name", CERTIFIED)
def test_the_gauge_orbit_stays_in_S_with_the_slack_of_every_exact_row(name):
    """x* plus nonnegative multiples of all the gauge directions together (not one at a time) is in S, keeps the pins and the
    loss's tensors, and keeps the slack of every row of two or more variables that is not frozen exactly
    (Lean: the orbit conjunct of `Uniqueness.Sound`)."""
    rng = random.Random(3)
    for a in analyses(name):
        cert, x, gauge = a.lp, a.lp.point, a.certificate.gauge
        for _ in range(3):
            c = [F(rng.randint(0, 4), rng.randint(1, 3)) for _ in gauge]
            z = [x[i] + sum(ck * g.dir[i] for ck, g in zip(c, gauge)) for i in range(len(x))]
            assert sc._in_space(cert, z)
            assert all(z[i] == x[i] for i in cert.pins + cert.loss)
            for r, (form, _) in enumerate(cert.rows):
                if len(form) >= 2 and r not in cert.frozen:
                    assert sum(k * z[i] for i, k in form.items()) == sum(k * x[i] for i, k in form.items())


@pytest.mark.parametrize("name", ["MlpAdam", "DeepTransformerAdam", "NgptAdam", "DeepTiedAdam", "AttentionScaledAdam",
                                  "PrenormTanhHalfSgd"])
def test_maximising_the_pivots_first_returns_the_engine_point(name):
    """Lean's `pivots_first`, run through `solve._solve_axis`: any order that lists the pivots first, in the engine's
    relative order, and then the other objectives in any order, gives x* on every objective (the pivots are maximised,
    not fixed)."""
    rng = random.Random(1)
    checked = 0
    for call, a in zip(certificates(name)[2], analyses(name)):
        plain = [(d.alternatives[0], d.why) for d in call.desiderata if len(d.alternatives) == 1]
        choices = tuple(d for d in call.desiderata if len(d.alternatives) > 1)
        pivots = [call.variables[p] for p in a.certificate.pivots]
        others = [v for v in call.order if v not in pivots and v not in call.pinned]
        for _ in range(4):
            order = pivots + rng.sample(others, len(others))
            got = solve._solve_axis(call.rows + plain, call.variables, order, call.axis, call.pinned, choices)
            assert all(got[v] == call.solution[v] for v in call.order if v not in call.pinned), (name, order[:3])
            checked += 1
    assert checked


@pytest.mark.parametrize("name", ["MlpAdam", "DeepTransformerAdam", "NgptAdam", "AttentionScaledAdam"])
def test_every_order_that_has_an_optimum_lands_on_the_gauge_orbit(name):
    """Not proved (docs/findings.md): over random priority orders (the engine's, with swaps) every lexicographic maximum that
    exists lies on the orbit x* + (nonnegative) span of the gauge directions, on every objective; the others are unbounded
    (the order maximises a gauge partner before its pivot: a `DerivationError`, never another answer)."""
    rng = random.Random(7)
    inside = outside = 0
    for call, a in zip(certificates(name)[2], analyses(name)):
        if not a.certificate.gauge:
            continue
        plain = [(d.alternatives[0], d.why) for d in call.desiderata if len(d.alternatives) == 1]
        choices = tuple(d for d in call.desiderata if len(d.alternatives) > 1)
        gauge = [(call.variables[g.pivot], g.dir) for g in a.certificate.gauge]
        index = {v: i for i, v in enumerate(call.variables)}
        for _ in range(40):
            order = list(call.order)
            for _ in range(rng.randint(1, 12)):
                k = rng.randrange(len(order) - 1)
                order[k], order[k + 1] = order[k + 1], order[k]
            try:
                y = solve._solve_axis(call.rows + plain, call.variables, order, call.axis, call.pinned, choices)
            except solve.DerivationError:
                continue
            c = [(y[p] - call.solution[p]) / d[index[p]] for p, d in gauge]
            on_orbit = c and min(c) >= 0 and all(
                y[v] == call.solution[v] + sum(ck * d[index[v]] for ck, (_, d) in zip(c, gauge)) for v in call.order)
            inside += bool(on_orbit)
            outside += not on_orbit
    assert inside >= 10 and outside == 0, (inside, outside)


def test_the_gauge_orbit_is_one_sided_not_a_product():
    """Why the quotient claim (every point of S reaches the orbit) is not what the certificate says: with a pivot lowered, the
    other objectives are not simultaneously maximal. MlpAdam: lower sigma[W_in] by 1/2 (the other pivot at x*): sigma[W_out]
    can rise by 1/2, but only if mu[W_in] is lowered with it; with mu[W_in] held at x* it stays at x*. The orbit point lowers
    both, a Pareto-optimal compromise among many, so a lexicographic maximum over S need not be the orbit point (the
    obstruction to proving that every order's optimum lies on the orbit)."""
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


# ----- an enforced (branched) solve is certified over the union ----------------------------------------------

def test_an_enforced_solve_is_certified_as_the_lexicographic_maximum_over_the_union():
    """The solver's accepted enforcement is the maximum over the union the desiderata make, which the rows alone do not
    certify (x0 <= 1, x0 + x1 <= 2 and (x0 <= 0 or x1 <= 0): the rows' maximum (1, 1) violates the desideratum, the union's is
    (1, 0)). The certificate keeps the rows' multipliers for x0 and has none for x1; the maximality of x1 is a case split with an empty case
    (Lean's `Controls.branched`)."""
    rows = [({A: 1}, 1), ({A: 1, B: 1}, 2)]
    built = [(Affine(Mono.of(width=-b), tuple((v, F(c)) for v, c in coefs.items())), f"row {k}")
             for k, (coefs, b) in enumerate(rows)]
    either = solve.Desideratum("non_lazy", (_alt({A: 1}), _alt({B: 1})), "x0 <= 0 or x1 <= 0")
    variables = [A, B]
    assert solve._solve_axis(built, variables, [A, B], "width", {}) == {A: 1, B: 1}
    union = solve._solve_axis(built, variables, [A, B], "width", {}, (either,))
    assert union == {A: 1, B: 0}
    call = sc.LexSolve(built, variables, [A, B], "width", {}, union, (either,), enforced=True)
    cert = sc.certify(call, "lp0")
    assert cert.branched and cert.steps[0][1] != {} and cert.steps[1][1] == {} and sc.verify(cert) == []
    a = uq.analyse(call, cert)
    u = a.certificate
    assert sc.verify_uniqueness(u) == []
    assert [b.proof[0] for b in u.lex] == ["leaf", "split"] and {p[0] for p in u.lex[1].proof[2]} == {"empty", "leaf"}
    assert [str(t.objective) for t in a.tradeoffs] == ["mu[a]"]            # lowering x0 lets x1 rise: a choice
    wrong = dataclasses.replace(u, lex=[u.lex[0], dataclasses.replace(u.lex[1], proof=("leaf", {1: F(1)}))])
    assert sc.verify_uniqueness(wrong) != []


def test_the_certified_enforced_solve_is_the_one_derive_returns():
    """`PrenormTanhHalfSgd`: an imposed alpha = 1/2, lazy under the pure order; `derive` enforced non-laziness on depth
    (block init L^-1/2). The captured solve of that axis is the enforced one (`LexSolve.enforced`), and its point is the
    derivation's rule."""
    _, d, calls, certs = certificates("PrenormTanhHalfSgd")
    assert d.enforced == ("depth",) and d.params["W"].sigma.get("depth") == F(-1, 2)
    (call,) = [c for c in calls if c.axis == "depth"]
    assert call.enforced and call.solution[Var("sigma", "W")] == d.params["W"].sigma.get("depth")
    pure = derive_for(d.graph, SGD, Assumptions(desiderata=()))
    assert pure.params["W"].sigma.get("depth") == 0 and set(pure.lazy()) == {"W"}


@pytest.mark.parametrize("name", CERTIFIED)
def test_every_certified_point_is_the_lexicographic_maximum_over_S(name):
    """One maximality bound per objective, in the engine's order, proves x* is the lexicographic maximum over S (Lean:
    the first conjunct of `Uniqueness.Sound`); the rows' multipliers are the leaves where S is the rows."""
    for a in analyses(name):
        u = a.certificate
        assert [b.form for b in u.lex] == [{t: F(1)} for t in a.lp.order]
        assert all(b.extra == a.lp.order[:k] for k, b in enumerate(u.lex))
        assert (not a.lp.branched or a.call.enforced) and sc.verify_uniqueness(u) == []


# ----- exactness: S relaxes the exact requirements ---------------------------------------------------------------

def test_every_witness_is_exact():
    """A choice's witness is a point of S; it is also an exact solution (`solve.evaluate`: stable, and no desideratum
    violated that the engine's point meets): on the pure order's choices of the models the anomalies study, and on the choice
    that remains with the desiderata (a dropout MLP with a pinned SP init: mu[W_h1] against sigma[W_in])."""
    from tests.models import dropout_mlp
    off = Assumptions(desiderata=())
    reports = [derive_for(deep_transformer(), ADAM, off, init_independent_of=("depth",)),
               derive_for(deep_transformer(stream="normalized"), ADAM, off, init_independent_of=("depth",)),
               derive_for(dropout_mlp(p=0.2), ADAM,
                          init={"W_out": Mono.of(width=F(-1, 2)), "W_h1": Mono.of(width=F(-1, 2))})]
    found = [t for d in reports for t in d.uniqueness().undetermined()]
    assert len(found) >= 8 and all(t.exact for t in found), [str(t) for t in found if not t.exact]


@pytest.mark.parametrize("name", ["MlpAdam", "DeepTransformerAdam", "PrenormTanhHalfSgd"])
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
            rows = cert.rows
            carriers = sc._carriers(rows, len(cert.names), fixed, cert.disjunctions)          # raises if not in S
            sc._complete_point(rows + carriers, len(cert.names), fixed)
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
        assert report.determined and a.pivots == [] and a.gauge == [] and len(a.determined) == len(a.lp.order)
        assert a.certificate.bounds and all(b.extra == [] for b in a.certificate.bounds)


def test_the_residual_multipliers_are_determined_on_depth():
    """alpha[res_attn] and alpha[res_mlp] are determined at L^-1 on depth, with no pivot: the non-laziness desideratum
    decides what the order used to (`test_uniqueness_anomalies.py` has the same model without it)."""
    d = derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))
    depth = [s for s in d.uniqueness().solves if s.call.axis == "depth"][0]
    assert depth.pivots == [] and {Var("alpha", "res_attn"), Var("alpha", "res_mlp")} <= set(depth.determined)
    assert d.factors["res_attn"] == d.factors["res_mlp"] == Mono.of(depth=-1)
    assert d.undetermined() == [] and d.unmet() == {}


def test_the_tied_embeddings_gauge_runs_through_the_frozen_norm_inputs():
    """Tied embedding and head: the embedding's scale against the residual multipliers and the head's multiplier is a
    symmetry of the derivation, but the norms after the stream hold its scale at x*'s (rows built from the previous
    solve, `Frozen`): exact on every other row."""
    a = [a for a in analyses("DeepTiedAdam") if a.call.axis == "width"][0]
    (g,) = [g for g in a.gauge if str(g.pivot) == "sigma[embed]"]
    assert {str(v): c for v, c in g.direction.items()} == {
        "sigma[embed]": -1, "mu[embed]": -1, "alpha[res_attn]": -1, "alpha[res_mlp]": -1, "alpha[unembed]": 1}
    norms = {"q_norm", "k_norm", "ln_attn", "ln_mlp", "ln_f"}
    owners = {re.search(r"\[(\w+)\]$", why).group(1) if why.startswith("term of D") else why.split()[0]
              for why in (a.lp.whys[r] for r in a.lp.frozen)}
    assert a.lp.frozen and owners == norms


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
    assert a.order_independent and [str(v) for v in a.pivots] == ["mu[a]"] and a.determined == [A]
    (g,) = a.gauge
    assert g.pivot == A and g.direction == {A: -1, B: 1}
    assert sc.verify_uniqueness(a.certificate) == []


def test_a_bounded_tradeoff_is_a_choice():
    """a + b <= 1, a <= 1, b <= 1: b reaches 1 by lowering a, and nothing is a symmetry (a + b changes): a choice."""
    a = uq.analyse(_lp([A, B], [({A: 1, B: 1}, 1), ({A: 1}, 1), ({B: 1}, 1), ({A: -1}, 1), ({B: -1}, 1)]))
    assert not a.order_independent and a.gauge == []
    (t,) = a.tradeoffs
    assert (t.objective, t.partner, t.engine, t.gain) == (A, B, 1, 1)
    assert t.alternative[B] == 1 and t.alternative[A] < t.engine        # any point of S where b rises costs a something
    assert t.competitors == {A: t.alternative[A] - t.engine} and t.comoving == {B: 1}
    assert sc.verify_uniqueness(a.certificate) == [] and "choice" in str(t)


def test_a_pivot_determined_both_ways_is_rigid():
    """a <= 0 and -a <= 0 pin a; a + b <= 0 then determines b: a is rigid wherever it is a pivot (b alone is bounded
    too, so there may be no pivot at all)."""
    a = uq.analyse(_lp([A, B], [({A: 1}, 0), ({A: -1}, 0), ({A: 1, B: 1}, 0)]))
    assert a.order_independent and a.gauge == [] and a.pivots == []
    assert sc.verify_uniqueness(a.certificate) == []


def test_a_case_split_bounds_what_the_rows_do_not():
    """a <= 0, a + b <= 0 and (a >= 0 or b <= 0): b <= 0 over each case, so b is determined (no pivot, no gauge) although
    the rows alone leave it unbounded; the proof is a split."""
    cases = _alt({A: -1}), _alt({B: 1})
    a = uq.analyse(_lp([A, B], [({A: 1}, 0), ({A: 1, B: 1}, 0)], [solve.Desideratum("non_lazy", cases, "split")]))
    assert a.pivots == [] and a.determined == [A, B]
    (b,) = [b for b in a.certificate.bounds if b.form == {1: F(1)}]
    assert b.proof[0] == "split" and len(b.proof[2]) == 2
    assert sc.verify_uniqueness(a.certificate) == []


def test_a_forced_violation_is_held_to_its_level():
    """The desideratum b >= 0 cannot hold (b <= -1): x* is held to the least violation, 1, for that desideratum alone."""
    forced = solve.Desideratum("nondegenerate", (_alt({B: -1}),), "b >= 0")
    call = _lp([B], [({B: 1}, -1)], [forced])
    cert = sc.certify(call, "lp")
    assert cert.levels == [-1] and sc.verify(cert) == []
    assert uq.analyse(call, cert).order_independent


def test_a_violation_is_per_desideratum():
    """One forced violation does not excuse the others: each is held to its own level."""
    forced = solve.Desideratum("nondegenerate", (_alt({B: -1}),), "b >= 0")
    met = solve.Desideratum("nondegenerate", (_alt({A: -1}),), "a >= 0")
    call = _lp([A, B], [({A: 1}, 0), ({B: 1}, -1)], [forced, met])
    assert sc.certify(call, "lp").levels == [-1, 0]


def test_the_checkers_reject_a_wrong_proof():
    u = uq.analyse(_lp([A, B], [({A: 1}, 0), ({A: 1, B: 1}, 0)])).certificate
    assert sc.verify_uniqueness(u) == []
    unfixed = dataclasses.replace(u, bounds=[b if b.form != {1: F(1)} else dataclasses.replace(b, extra=[])
                                             for b in u.bounds])
    assert any("free coefficients" in p for p in sc.verify_uniqueness(unfixed))
    assert sc.verify_uniqueness(dataclasses.replace(u, gauge=[])) != []


# ----- the derivation's report ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["MlpAdam", "DeepTransformerAdam"])
def test_report_reruns_the_derivations_solves(name):
    """`report(d)` (which re-runs `derive` with `Derivation.derived_with`) analyses the same solves that capturing the
    original call gives."""
    d = certificates(name)[1]
    calls = sc.capture(lambda: solve.derive(d.graph, d.assumptions, *d.derived_with))
    report = uq.report(d)
    assert len(report.solves) == len(calls) and report.determined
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
    d = derive_for(deep_transformer(), ADAM, Assumptions(desiderata=()), init_independent_of=("depth",))
    assert {(str(t.objective), str(t.partner)) for t in d.undetermined()} >= {("mu[ln_attn]", "alpha[res_attn]")}
