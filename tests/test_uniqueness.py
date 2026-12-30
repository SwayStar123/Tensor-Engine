"""Uniqueness analysis of the lexicographic solves (`tensor_engine/uniqueness.py`, claim
`uniqueness_certificate`). What the core's `Solver.uniqueOk` checks (rows, gauges, bounds, lexicographic maximality;
Lean-proved, with the fixed-pivot corollaries) is run on every certified derivation by
`test_claims_solver.test_core_accepts_the_certified_derivations`, not again here.

Here: for every certified derivation (tests/solver_corpus.py) the choices left to the priority order, the pivots and
the gauge directions on the derivation's tensors (not in Lean); the analysis on small synthetic LPs (a gauge, a choice,
a rigid pivot, a case split, a forced violation); and the derivation's own report."""
import contextlib
import dataclasses
import random
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Assumptions, Graph, Mono, derive_for, solve
from tensor_engine import primitives, provenance, rule_memo, rules
from tensor_engine.primitives.base import RegimeRead
from tensor_engine import uniqueness as uq
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.errors import CaseSplitLimitError, CertificateValidationError
from tensor_engine.exponents import Affine, Var
from tensor_engine.lp import carriers, complete_point, verify
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tests.cached import cache
from tests.witnessed_rows import witnessed
from tests.solver_corpus import CERTIFIED, analyses, certificates, solve_verdict

F = Fraction


@contextlib.contextmanager
def _as_report_evaluates(d):
    """The caches `uq.report` opens around its evaluations (they change no result: tests/test_rule_memo.py)."""
    with rule_memo.scope(), provenance.scoped(provenance.zero_set(d)):
        yield


# ----- every certified derivation --------------------------------------------------------------------

# Expected lexicographic choices after regime-read scales are pinned.
CHOICES = {"DeepTiedAdam": {"width": ["sigma[embed]"]}, "PrenormTanhHalfSgd": {"width": ["sigma[U]"]},
           "AttentionScaledAdam": {axis: ["sigma[ln]", "sigma[W_v]"] for axis in ("seq", "width")}}


@pytest.mark.parametrize("name", CERTIFIED)
def test_every_certified_solve_classifies_each_pivot(name):
    for a in analyses(name):
        axis = uq.axis_name(a.call.axis)
        assert [str(t.objective) for t in a.tradeoffs] == CHOICES.get(name, {}).get(axis, []), (name, axis)
        assert {str(v) for v in a.pivots} == ({str(g.pivot) for g in a.gauge} | {str(v) for v in a.rigid}
                                              | {str(t.objective) for t in a.tradeoffs})
    for a in analyses(name):
        assert solve_verdict(a).startswith("ok")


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
def test_the_pivots_are_minimal(name):
    """Dropping any of the last pivots leaves an objective that is not determined by the rest (no pivot is arbitrary)."""
    for a in analyses(name):
        u, space = a.certificate, uq.Space(a.lp)
        determined = {a.call.variables.index(v) for v in a.determined}
        for p in u.pivots[-3:]:
            rest = tuple(q for q in u.pivots if q != p)
            unresolved = any(t not in determined and t not in rest and not space.provable({t: F(1)}, rest)
                             for t in a.lp.order)
            assert unresolved or any(not space.provable({q: F(1)}, rest[:i]) for i, q in enumerate(rest)), \
                (name, a.call.variables[p])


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
    with _as_report_evaluates(d):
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


def test_imposed_scale_remains_in_the_certified_solve_feasible_set():
    calls = certificates("PrenormTanhHalfSgd")[2]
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


@pytest.mark.parametrize("name, draws", [("MlpAdam", 10), ("DeepTransformerAdam", 30)],
                         ids=["MlpAdam", "DeepTransformerAdam"])
def test_S_contains_every_exact_solution_so_its_bounds_hold_on_the_exact_set(name, draws):
    """The bound variables of the LP take the exact scales, so every exactly stable point that meets the desiderata exactly
    extends to a point of S: a bound proved over S holds over the exact set, and the engine's point, which is exact, is the
    exact set's lexicographic maximum too. Random exact points near x* (objectives lowered at random) extend to S."""
    rng = random.Random(5)
    _, d, calls, certs = certificates(name)
    moving = {}                                 # per axis, the exact points that move some objective off x*
    with _as_report_evaluates(d):
        for call, cert in zip(calls, certs):
            if not isinstance(call.axis, str):
                continue
            index = {v: i for i, v in enumerate(call.variables)}
            moving[call.axis] = 0
            for _ in range(draws):      # draws that move nothing or are not exact do not count (the transformer's
                # axes need master's 30 to reach 3 moving exact points each)
                moved = {v: call.solution[v] - F(rng.randint(0, 2), 2) for v in rng.sample(call.order, 3)
                         if v not in call.pinned}
                if not uq.exact_at(d, call, moved):
                    continue
                fixed = {i: call.solution[v] for v, i in index.items() if v in call.pinned}
                fixed.update({index[v]: moved.get(v, call.solution[v]) for v in call.order if v not in call.pinned})
                rows = cert.rows[:cert.base_row_count]
                chosen = carriers(rows, len(cert.names), fixed, cert.disjunctions)          # raises if not in S
                complete_point(rows + chosen, len(cert.names), fixed)
                moving[call.axis] += any(value != call.solution[v] for v, value in moved.items())
    assert moving and min(moving.values()) >= 3, moving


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
    d = certificates("DeepTransformerAdam")[1]
    depth = [s for s in analyses("DeepTransformerAdam") if s.call.axis == "depth"][0]
    assert depth.pivots == [] and {Var("alpha", "res_attn"), Var("alpha", "res_mlp")} <= set(depth.determined)
    assert d.factors["res_attn"] == d.factors["res_mlp"] == Mono.of(depth=-1)
    assert d.unmet() == {}


def test_uniqueness_readers_refuse_an_unsettled_evaluation(monkeypatch):
    """The uniqueness readers report a refused stream solve as unavailable."""
    d = certificates("DeepTransformerAdam")[1]
    call = next(c for c in certificates("DeepTransformerAdam")[2] if c.axis == "depth")
    with _as_report_evaluates(d):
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
    with _as_report_evaluates(d):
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

def test_report_reruns_the_derivations_solves():
    """`report(d)` (which re-runs `derive` with `Derivation.derived_with`) analyses the same solves that capturing the
    original call gives."""
    _, d, calls, _ = certificates("DeepTransformerAdam")      # (its `derived_with` is not all defaults)
    report = uq.report(d)
    assert len(report.solves) == len(calls) and report.has_no_choices
    for call, mine, solved in zip(calls, analyses("DeepTransformerAdam"), report.solves):
        got = solved.call
        assert (got.variables, got.order, got.axis, got.pinned, got.solution) == \
            (call.variables, call.order, call.axis, call.pinned, call.solution)
        assert (mine.determined, mine.pivots, mine.face) == (solved.determined, solved.pivots, solved.face)


def test_the_derivation_reports_its_uniqueness():
    d = derive_for(mlp(), ADAM)
    assert d.undetermined() == [] and [str(g.pivot) for _, g in d.gauge()] == ["sigma[W_in]", "sigma[W_h1]"]
    assert d.uniqueness() is d.uniqueness()                     # computed once
    assert "2 gauge directions" in d.uniqueness().summary()[0]
    d = _pure_order_transformer()
    assert {(str(t.objective), str(t.partner)) for t in d.undetermined()} >= {("mu[ln_attn]", "alpha[res_attn]")}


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
