"""Order independence and face uniqueness of the lexicographic solves (`tensor_engine/uniqueness.py`, claim
`uniqueness_certificate`).

`solve._solve_axis` maximises the objectives (sigma, mu, alpha, ...) one after another. Here: for every certified
derivation (tools/solver_certificates.py) every solve's uniqueness data verifies in exact arithmetic (as Lean's
`Solver.uniqueOk`), the negative controls are rejected, every objective is classified (determined, or decided by the
order), a witness beats x* exactly and the alternative it comes from is the verified lexicographic optimum of its order,
rays are exact recession directions, and every reported quantity is unique on the optimal face. Specific findings on the
reference models (the MLP's rescaling gauge, CompleteP against Depth-muP's alpha), the analysis on small synthetic LPs
(a trade-off, an unbounded objective, a quantity that is not unique on the face), a fully determined graph, and the
hook that lets `report` re-run a derivation's solves."""
import dataclasses
import itertools
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, solve
from tensor_engine import uniqueness as uq
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.exponents import Affine, Var
from tests.models import deep_transformer, mlp
from tools.solver_certificates import CERTIFIED, analyses, certificates, uniqueness

F = Fraction


def _tradeoff(analysis, text: str) -> uq.Tradeoff:
    (found,) = [t for t in analysis.tradeoffs if str(t.objective) == text]
    return found


def _solve_for(name: str, axis: str) -> uq.SolveUniqueness:
    (found,) = [a for a in analyses(name) if a.call.axis == axis]
    return found


# ----- every certified derivation --------------------------------------------------------------------

@pytest.mark.parametrize("name", CERTIFIED)
def test_uniqueness_certificates_verify(name):
    certs = uniqueness(name)
    assert len(certs) == len(certificates(name)[3])
    for u in certs:
        assert sc.verify_uniqueness(u) == [], u.label


@pytest.mark.parametrize("name", CERTIFIED)
def test_negative_controls_are_rejected(name):
    """Each way of making the data wrong is caught (the two controls rendered into the Lean files, and more)."""
    certs = uniqueness(name)
    text = sc._uniqueness_controls(list(certs))     # raises if one of its controls is not rejected
    assert "rejects_self_witness" in text
    assert ("rejects_lex_dual" in text) == any(u.witnesses for u in certs)
    for u in certs:
        x = u.lp.point
        for t in u.lp.order[:1]:                    # x* is no witness for any target
            assert sc.verify_uniqueness(_with(u, witnesses=[(t, list(x))])) != []
        if u.witnesses:
            assert sc.verify_uniqueness(_with(u, witnesses=u.witnesses[1:])) != []        # unclassified
            t, point = u.witnesses[0]
            lowered = list(point)
            lowered[t] = x[t]
            assert sc.verify_uniqueness(_with(u, witnesses=[(t, lowered)] + u.witnesses[1:])) != []
        if u.independent:
            assert sc.verify_uniqueness(_with(u, independent=u.independent[1:])) != []    # unclassified
            t, dual = u.independent[0]
            assert sc.verify_uniqueness(_with(u, independent=[(t, {})] + u.independent[1:])) != []   # no bound
        if u.rays:
            t, d = u.rays[0]
            flat = list(d)
            flat[t] = F(0)
            assert sc.verify_uniqueness(_with(u, rays=[(t, flat)] + u.rays[1:])) != []


def _with(u: sc.UniquenessCertificate, **changes) -> sc.UniquenessCertificate:
    return dataclasses.replace(u, **changes)


@pytest.mark.parametrize("name", CERTIFIED)
def test_every_objective_is_classified(name):
    for a in analyses(name):
        objectives = [a.call.variables[t] for t in a.lp.order]
        decided = [t.objective for t in a.tradeoffs]
        assert sorted(map(str, a.determined + decided)) == sorted(map(str, objectives))
        assert not set(a.determined) & set(decided)
        assert {t for t, _ in a.independent} == {a.call.variables.index(v) for v in a.determined}
        assert [t for t, _ in a.witnesses] == [a.call.variables.index(v) for v in decided]
        assert {t for t, _ in a.rays} <= {t for t, _ in a.witnesses}
        assert {a.call.variables.index(t.objective) for t in a.unbounded} == {t for t, _ in a.rays}


@pytest.mark.parametrize("name", CERTIFIED)
def test_witnesses_beat_x_star_and_alternatives_are_lexicographic_optima(name):
    for a in analyses(name):
        x, pins = a.lp.point, a.lp.pins
        for t, (index, point) in zip(a.tradeoffs, a.witnesses):
            assert a.call.variables[index] == t.objective
            assert point[index] > x[index] == t.engine and all(point[i] == x[i] for i in pins)
            assert sc._feasible(a.lp.rows, point)
            assert t.lexicographic
            alt = uq._alternative(a.call, t.objective, None if t.maximum is not None else t.engine + 1)
            assert alt is not None and alt.point == point and sc.verify(alt) == []
            if t.maximum is not None:
                assert alt.order[0] == index and alt.point[index] == t.maximum > t.engine     # first, at its maximum
            else:
                assert index in alt.pins and alt.point[index] == t.engine + 1
            assert t.alternative[t.objective] == point[index]
            assert all(c < 0 for c in t.competitors.values()) and all(c > 0 for c in t.comoving.values())
            assert t.competitors or t.comoving      # something moves with every trade-off


@pytest.mark.parametrize("name", CERTIFIED)
def test_rays_are_exact_recession_directions(name):
    for a in analyses(name):
        for t, d in a.rays:
            assert d[t] == 1 and all(d[i] == 0 for i in a.lp.pins)
            assert all(sum(c * d[i] for i, c in form.items()) <= 0 for form, _ in a.lp.rows)
            far = [xi + 10**6 * di for xi, di in zip(a.lp.point, d)]       # x* + M d stays feasible
            assert sc._feasible(a.lp.rows, far) and far[t] > a.lp.point[t]
        assert {a.call.variables[t] for t, _ in a.rays} == {t.objective for t in a.unbounded}


@pytest.mark.parametrize("name", CERTIFIED)
def test_reported_quantities_are_unique_on_the_optimal_face(name):
    for a in analyses(name):
        reported = {v for v in a.call.variables if v.kind in uq.REPORTED}
        assert set(a.face) == reported
        assert a.face_unique
        for v, (low, high) in a.face.items():
            i = a.call.variables.index(v)
            assert low == high == a.lp.point[i]
        assert len(a.face_bounds) == 2 * len(reported)       # both directions of every quantity are certified


@pytest.mark.parametrize("name", CERTIFIED)
def test_ranges_contain_x_star_and_the_alternatives(name):
    for a in analyses(name):
        for v, (low, high) in a.ranges.items():
            x = a.lp.point[a.call.variables.index(v)]
            assert low <= x and (high is None or x <= high)
            assert all(t.alternative[v] >= low for t in a.tradeoffs)
        for t in a.tradeoffs:
            assert a.ranges[t.objective][1] == t.maximum


def test_without_tradeoffs_every_priority_order_gives_the_engine_answer():
    """The order-free corollary (Lean: `Uniqueness.Sound`, last clause), checked by running the engine's solver."""
    checked = 0
    for name in CERTIFIED:
        for a in analyses(name):
            if a.witnesses or not 2 <= len(a.lp.order) <= 5:
                continue
            objectives = [a.call.variables[t] for t in a.lp.order]
            for order in itertools.permutations(objectives):
                got = solve._solve_axis(a.call.rows, a.call.variables, list(order), a.call.axis, a.call.pinned)
                assert all(got[v] == a.call.solution[v] for v in objectives), (name, a.call.axis, order)
            checked += 1
    assert checked >= 3


# ----- the reference models -----------------------------------------------------------------------------

def test_the_mlps_rescaling_gauge_is_decided_by_the_order():
    """W_in's init and update could be raised by 1 if W_h1's are lowered (an inter-layer rescaling gauge), and the
    other way round: sigma[W_h1] is unbounded alone, and maximising it first lowers the upstream objectives."""
    d = derive_for(mlp(), ADAM)
    report = uq.report(d)
    (solve_,) = report.solves
    assert {"sigma[W_in]", "mu[W_in]", "mu[b_in]"} <= {str(v) for v in solve_.determined}
    t = _tradeoff(solve_, "sigma[W_h1]")
    assert t.maximum is None and t.ray is not None and t.engine == F(-1, 2)
    assert t.competitors == {Var("sigma", "W_in"): F(-1), Var("mu", "W_in"): F(-1), Var("mu", "b_in"): F(-1)}
    assert t.comoving == {Var("mu", "W_h1"): F(1)}
    assert t.ray[Var("sigma", "W_h1")] == 1
    # the alternative changes the upstream tensors and the gradients, not the forward scale of what W_h1 produces
    # or anything after it (nor the loss input), nor the update scale of those
    out = d.graph.loss_inputs[0].name
    assert t.effects["forward[h0]"] == -1 and t.effects["delta[h0]"] == -1
    assert t.effects["grad[W_h1]"] == -1 and t.effects["grad[W_in]"] == 1
    for key in (f"forward[{out}]", f"delta[{out}]", "forward[W_h1]", "forward[h1]", "delta[h1]"):
        assert key not in t.effects, key
    assert not [k for k in t.effects if k.startswith(("forward[", "delta[")) and k.split("[")[1][:-1] in
                {"W_h1", "b_h1", "h1", "W_out", "b_out"}]
    assert report.summary()[0] == ("width: sigma[W_h1] undetermined (unbounded alone): competes with sigma[W_in] -1, "
                                   "mu[W_in] -1, mu[b_in] -1; moves with mu[W_h1] +1")
    assert not report.determined and len(report.undetermined()) == 4


def test_residual_branch_multiplier_is_an_order_choice():
    """CompleteP's alpha = 1 against Depth-muP's alpha = 1/2: alpha[res_attn] is -1 in the engine's order, -1/2 at its
    maximum alone, reached by lowering every update scale of the attention block by 1/2. Same for the MLP block. The
    choice moves gradient scales only: every forward and delta exponent is unchanged (it is a gauge)."""
    d = derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))
    report = uq.report(d)
    depth = [s for s in report.solves if s.call.axis == "depth"][0]
    blocks = {"alpha[res_attn]": ["ln_attn", "W_q", "W_k", "W_v", "q_norm", "k_norm", "W_o"],
              "alpha[res_mlp]": ["ln_mlp", "W_up", "W_down"]}
    assert {str(t.objective) for t in depth.tradeoffs} == set(blocks)
    for objective, owners in blocks.items():
        t = _tradeoff(depth, objective)
        assert (t.engine, t.maximum) == (-1, F(-1, 2))
        assert t.competitors == {Var("mu", o): F(-1, 2) for o in owners}
        assert t.comoving == {} and t.ray is None
        assert t.effects == {f"grad[{o}]": F(1, 2) for o in owners}
    assert d.factors["res_attn"].get("depth") == -1 and d.params["W_o"].mu.get("depth") == 0
    both = [s for s in report.solves if isinstance(s.call.axis, dict)][0]
    assert {str(t.objective) for t in both.tradeoffs} == set(blocks)


def test_grouped_query_attention():
    """K / V projected to a fixed number of heads and repeated to the query heads: no issues, the default model is
    unchanged, the engine treats the projections like readouts (init and update 1/n, tests/references.py
    KNOWN_DISAGREEMENTS GQA_MUP), and the solves are analysed like any other."""
    base = derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))
    gqa = derive_for(deep_transformer(kv_groups=True), ADAM, init_independent_of=("depth",))
    assert base.issues == [] and gqa.issues == []
    assert not {"k_rep", "v_rep"} & {op.output.name for op in deep_transformer().ops}
    assert {"k_rep", "v_rep"} <= {op.output.name for op in deep_transformer(kv_groups=True).ops}
    assert base.params.keys() == gqa.params.keys()
    assert (base.params["W_k"].sigma, base.params["W_v"].mu) == (Mono.of(width="-1/2"), Mono.of(width=-1))
    for name in ("W_k", "W_v"):
        assert gqa.params[name].sigma == gqa.params[name].mu == Mono.of(width=-1)
    assert all(base.params[n].sigma == gqa.params[n].sigma and base.params[n].mu == gqa.params[n].mu
               for n in base.params if n not in ("W_k", "W_v"))
    report = uq.report(gqa)
    assert len(report.solves) == 3 and report.undetermined()


# ----- small synthetic LPs ----------------------------------------------------------------------------------

def _lp(order, rows):
    """The LexSolve of max-in-order over rows 'sum coef * var <= bound' (over the width axis)."""
    variables = sorted({v for coefs, _ in rows for v in coefs} | set(order), key=lambda v: (v.kind, v.owner))
    built = [(Affine(Mono.of(width=-b), tuple((v, F(c)) for v, c in coefs.items())), f"row {k}")
             for k, (coefs, b) in enumerate(rows)]
    solution = solve._solve_axis(built, variables, order, "width", {})
    return sc.LexSolve(built, variables, order, "width", {}, solution)


A, B = Var("mu", "a"), Var("mu", "b")
FREE = Var("sigma", "free")


def test_a_bounded_tradeoff():
    """a + b <= 1, a <= 1, b <= 1, a, b >= -1: the order (a, b) gives (1, 0); b alone reaches 1 by lowering a to 0."""
    rows = [({A: 1, B: 1}, 1), ({A: 1}, 1), ({B: 1}, 1), ({A: -1}, 1), ({B: -1}, 1)]
    call = _lp([A, B], rows)
    assert (call.solution[A], call.solution[B]) == (1, 0)
    a = uq.analyse(call)
    assert a.determined == [A] and not a.order_independent
    (t,) = a.tradeoffs
    assert (t.objective, t.engine, t.maximum) == (B, 0, 1)
    assert t.alternative == {A: 0, B: 1} and t.competitors == {A: -1} and t.comoving == {}
    assert a.ranges == {A: (0, 1), B: (0, 1)}
    cert = sc.certify_uniqueness(call, a.lp, "u0", a)
    assert sc.verify_uniqueness(cert) == [] and cert.rays == []


def test_without_a_verified_alternative_a_feasible_witness_still_certifies(monkeypatch):
    """If the engine's solver fails on the reordered problem, the witness is any feasible point beating x* (flagged
    as not the optimum of an order); the certificate is as valid."""
    call = _lp([A, B], [({A: 1, B: 1}, 1), ({A: 1}, 1), ({B: 1}, 1), ({A: -1}, 1), ({B: -1}, 1)])

    def failing(*args):
        raise solve.DerivationError("test")

    monkeypatch.setattr(solve, "_solve_axis", failing)
    a = uq.analyse(call)
    (t,) = a.tradeoffs
    assert not t.lexicographic and t.maximum == 1 and a.witnesses[0][1][a.call.variables.index(B)] == 1
    assert sc.verify_uniqueness(sc.certify_uniqueness(call, a.lp, "u0", a)) == []


def test_an_unbounded_objective_and_its_ray():
    """a + b <= 1, a <= 1: b is unbounded alone (lower a); the engine's a = 1 forces b = 0."""
    call = _lp([A, B], [({A: 1, B: 1}, 1), ({A: 1}, 1)])
    a = uq.analyse(call)
    (t,) = a.tradeoffs
    assert (t.objective, t.maximum) == (B, None)
    assert t.alternative == {A: 0, B: 1} and t.competitors == {A: -1}      # b pinned at engine + 1
    assert t.ray == {A: -1, B: 1} and a.ranges[B] == (0, None)
    ((index, d),) = a.rays
    assert call.variables[index] == B and d == [F(-1), F(1)]
    assert "unbounded alone" in str(t) and sc.verify_uniqueness(sc.certify_uniqueness(call, a.lp, "u0", a)) == []


def test_a_quantity_that_is_not_unique_on_the_face():
    """sigma[free] is no objective: -2 <= free <= 1 over the face. The report says so (min != max); x* (a vertex of the
    auxiliary completion) is at its lowest value, so only that bound holds at x* and is certified, with real
    multipliers."""
    rows = [({A: 1}, 0), ({FREE: 1}, 1), ({FREE: -1}, 2)]
    call = _lp([A], rows)
    a = uq.analyse(call)
    assert a.order_independent and a.determined == [A]
    assert a.face[FREE] == (-2, 1) and a.face[A] == (0, 0) and not a.face_unique
    free = a.call.variables.index(FREE)
    assert a.lp.point[free] == -2
    cert = sc.certify_uniqueness(call, a.lp, "u0", a)
    assert sc.verify_uniqueness(cert) == []
    certified = [(form, dual) for form, dual in cert.face if free in form]
    assert certified == [({free: F(-1)}, {2: F(1)})]          # -free <= 2: the second row, multiplier 1
    wrong = [(form, dual) for form, dual in cert.face if free not in form] + [({free: F(1)}, {})]
    assert sc.verify_uniqueness(_with(cert, face=wrong)) != []


def test_a_wrong_certificate_is_rejected_by_the_lean_checks():
    """The data of a witness / independent step with a wrong value, mirrored from the checker's clauses."""
    rows = [({A: 1, B: 1}, 1), ({A: 1}, 1), ({B: 1}, 1), ({A: -1}, 1), ({B: -1}, 1)]
    call = _lp([A, B], rows)
    cert = sc.certify_uniqueness(call, sc.certify(call, "lp0"), "u0")
    b = call.variables.index(B)
    assert sc.verify_uniqueness(cert) == []
    # claim b independent (the lexicographic dual relies on a being fixed)
    dual = dict(cert.lp.steps)[b]
    assert sc.verify_uniqueness(_with(cert, independent=cert.independent + [(b, dual)])) != []
    # a witness that violates a row, or moves a pin, or does not beat x*
    point = list(cert.witnesses[0][1])
    point[b] += 5
    assert sc.verify_uniqueness(_with(cert, witnesses=[(b, point)])) != []


# ----- a fully determined graph, and the report's hook ---------------------------------------------------------

def _one_layer() -> Graph:
    g = Graph()
    g.loss(g.linear(g.input("x", g.dim("hidden", width=1), encoding="dense"), g.dim("out"), "W"))
    return g


@pytest.mark.parametrize("optimizer", [ADAM, SGD])
def test_a_single_layer_is_order_independent(optimizer):
    d = derive_for(_one_layer(), optimizer)
    report = uq.report(d)
    assert report.determined and report.undetermined() == []
    assert report.summary() == ["width: all 2 objectives determined"]
    (a,) = report.solves
    assert a.witnesses == [] and a.rays == [] and a.face_unique
    cert = sc.certify_uniqueness(a.call, a.lp, "u0", a)
    assert cert.witnesses == [] and len(cert.independent) == 2 and sc.verify_uniqueness(cert) == []
    assert "rejects_lex_dual" not in sc._uniqueness_controls([cert])        # nothing decided by the order
    for order in itertools.permutations([a.call.variables[t] for t in a.lp.order]):
        got = solve._solve_axis(a.call.rows, a.call.variables, list(order), "width", a.call.pinned)
        assert all(got[v] == a.call.solution[v] for v in order)


@pytest.mark.parametrize("name, run", [
    ("MlpAdam", lambda: derive_for(mlp(), ADAM)),
    ("DeepTransformerAdam", lambda: derive_for(deep_transformer(), ADAM, init_independent_of=("depth",)))])
def test_report_reruns_the_derivations_solves(name, run):
    """`report(d)` (which re-runs `derive` with `Derivation.derived_with`) analyses the same solves that capturing the
    original call gives."""
    result = {}
    calls = sc.capture(lambda: result.setdefault("d", run()))
    report = uq.report(result["d"])
    assert len(report.solves) == len(calls)
    for call, solved in zip(calls, report.solves):
        got = solved.call
        assert (got.variables, got.order, got.axis, got.pinned, got.solution) == \
            (call.variables, call.order, call.axis, call.pinned, call.solution)
        assert [(r.coeffs, r.const) for r, _ in got.rows] == [(r.coeffs, r.const) for r, _ in call.rows]
        mine = uq.analyse(call)
        assert (mine.determined, [str(t) for t in mine.tradeoffs], mine.face) == \
            (solved.determined, [str(t) for t in solved.tradeoffs], solved.face)
    assert result["d"].derived_with == (("depth",) if name == "DeepTransformerAdam" else (), {})
