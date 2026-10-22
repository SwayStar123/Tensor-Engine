"""Tests for piecewise-monomial exponent algebra and its solver integration."""
from __future__ import annotations

import itertools
import random
from fractions import Fraction
from types import SimpleNamespace

import pytest
from scipy.optimize import linprog

from tensor_engine import ADAM, MUON, Graph, Mono, derive_for, solve
from tensor_engine.exponents import (ONE, Affine, Envelope, Var, _groups, _positive_ray, _violation, mono_max,
                                        mono_min, witness)
from tensor_engine.errors import DerivationError, ScaleTooComplex
from tensor_engine.graph import along_scale
from tensor_engine.lp import SearchCertificate, verify as verify_certificate
from tensor_engine.model_zoo.models import slow_stream
from tensor_engine.primitives.route import moe_block
from tensor_engine.rules import ParamScales
from tensor_engine.solve import _LPContext, evaluate
from tensor_engine.assumptions import Assumptions, Propagation

N, L = Mono.of(width=1), Mono.of(depth=1)
AXES = ("width", "depth", "batch", "tokens")


def _gelu_on_an_interior_scale() -> Graph:
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.linear(g.input("x", fixed), width, "W_in")
    small = g.add(g.scale(x, -N, "w"), g.scale(x, -L, "l"), "small")
    g.loss(g.linear(g.act(small, "gelu", "act"), fixed, "W_out"))
    return g


# ----- the algebra ---------------------------------------------------------------------------------------------------

def _tree(rng, depth):
    """A random expression over monomials: (symbolic scale, its exponent as a function of the ray)."""
    if depth == 0 or rng.random() < 0.25:
        m = Mono.from_dict({a: Fraction(rng.randint(-3, 3), rng.choice((1, 2))) for a in rng.sample(AXES, 2)})
        return m, m.at
    op = rng.choice(("add", "sub", "max", "min", "scale"))
    a, fa = _tree(rng, depth - 1)
    if op == "scale":
        k = Fraction(rng.choice((-2, -1, 1, 3)), rng.choice((1, 2)))
        return a * k, lambda w: k * fa(w)
    b, fb = _tree(rng, depth - 1)
    if op == "add":
        return a + b, lambda w: fa(w) + fb(w)
    if op == "sub":
        return a - b, lambda w: fa(w) - fb(w)
    if op == "max":
        return a.max(b), lambda w: max(fa(w), fb(w))
    return a.min(b), lambda w: min(fa(w), fb(w))


def _rays(rng, count=40):
    rays = [{a: Fraction(int(a == b)) for a in AXES} for b in AXES]
    rays += [{a: Fraction(rng.randint(0, 6)) for a in AXES} for _ in range(count)]
    return [w for w in rays if any(w.values())]


def _at_width(expr: Affine, values: dict[Var, Fraction]) -> Fraction:
    return expr.const.at({"width": Fraction(1)}) + sum(values[var] * coefficient for var, coefficient in expr.coeffs)


def _maximum_splits(ctx: _LPContext) -> dict[str, tuple[Affine, ...]]:
    ctx.finalize_attained_maxima()
    return {desideratum.why: desideratum.alternatives for desideratum in ctx.disjunctions
            if desideratum.why.startswith("exact maximum")}


def test_a_negative_chained_forward_read_attains_the_expanded_maximum():
    ctx = _LPContext(Assumptions(), {})
    sigma = Var("sigma", "p")
    inner_var, outer_var = Var("F", "inner"), Var("F", "outer")
    inner = solve._bound_var(ctx, [Affine.var(sigma), -N], inner_var, "inner bound")
    outer = solve._bound_var(ctx, [inner], outer_var, "outer bound")
    ctx.sound(-outer)

    splits = _maximum_splits(ctx)
    assert set(splits) == {"exact maximum F[inner]", "exact maximum F[outer]"}
    loose = {sigma: Fraction(-1), inner_var: Fraction(0), outer_var: Fraction(0)}
    assert min(_at_width(alternative, loose) for alternative in splits["exact maximum F[outer]"]) <= 0
    assert all(_at_width(alternative, loose) > 0 for alternative in splits["exact maximum F[inner]"])
    exact = {sigma: Fraction(-1), inner_var: Fraction(-1), outer_var: Fraction(-1)}
    assert all(min(_at_width(alternative, exact) for alternative in alternatives) <= 0
               for alternatives in splits.values())


def test_a_primitive_trained_scale_divisor_attains_the_expanded_graph_maximum():
    graph = Graph()
    fixed, copies = graph.dim("fixed"), graph.dim("copies", width=1)
    stream = graph.stream(graph.scale(graph.input("x", fixed), -N * 3, "small"), "stream", depth=L)
    branch = graph.bias(graph.scale(stream, -N * 2, "branchsmall"), "w", zero_init=False)
    residual = graph.residual(stream, branch, "res", scale=-L)
    copied = graph.expand(residual, (copies, fixed), "copied")
    biased = graph.bias(copied, "b", zero_init=False)
    graph.loss(graph.norm(biased, "norm", gain=False))

    rows, stability, *_ = solve._build(graph, Assumptions(), {}, set(), {})
    variables = sorted({variable for expression, _ in rows for variable, _ in expression.coeffs}
                       | {variable for split in stability for alternative in split.alternatives
                          for variable, _ in alternative.coeffs}, key=lambda variable: (variable.kind, variable.owner))
    objective = solve._objective_order(graph, set(), {"stream"})
    objective += [variable for variable in variables if variable not in objective]
    pinned = {Var("sigma", "b"): Fraction(-1), Var("mu", "b"): Fraction(-2),
              Var("sigma", "w"): Fraction(-3), Var("mu", "w"): Fraction(-3)}
    result = solve._solve_axis(rows, variables, objective, "width", pinned, stability)
    expected = {Var("F", "b"): Fraction(-1), Var("Dshared", "b"): Fraction(-2),
                Var("Dprop", "b"): Fraction(-3), Var("Dprop", "copied"): Fraction(-3),
                Var("S", "stream"): Fraction(-3), Var("Dshared", "w"): Fraction(-3),
                Var("T", "b"): Fraction(-1), Var("V", "norm@copies"): Fraction(0)}
    assert {variable: result[variable] for variable in expected} == expected


def test_a_stream_bound_is_registered_only_when_it_has_a_term():
    ctx = _LPContext(Assumptions(), {})
    stream = Var("S", "stream")
    assert solve._stream_bound(ctx, [], stream, "stream term", "stream bound") is None
    assert stream not in ctx.maxima

    ctx.frozen = True
    value = solve._stream_bound(ctx, [-N], stream, "stream term", "stream bound")
    assert value == Affine.var(stream)
    assert any(why == "stream bound" for _, why in ctx.rows)
    ctx.frozen = False
    trained = solve._bound_var(ctx, [value], Var("T", "out"), "trained bound")
    ctx.sound(-trained)
    splits = _maximum_splits(ctx)
    assert splits["exact maximum S[stream]"] == (value + N,)


def test_a_permanently_termless_stream_cannot_be_required_as_an_exact_maximum():
    ctx = _LPContext(Assumptions(), {})
    stream = Var("S", "empty")
    trained = Var("T", "out")
    value = Affine.var(stream)
    assert solve._stream_bound(ctx, [], stream, "stream term", "stream bound") is None
    bound = solve._bound_var(ctx, [value], trained, "trained bound")
    ctx.sound(-bound)

    with pytest.raises(DerivationError, match=r"exact maximum T\[out\] depends on unregistered bound S\[empty\]"):
        ctx.finalize_attained_maxima()
    assert all(desideratum.alternatives for desideratum in ctx.disjunctions)


def test_a_rejected_attained_change_minimum_does_not_leak_into_the_main_lp(monkeypatch):
    g = Graph()
    n = g.dim("n", width=1)
    x = g.input("x", n)
    out = g.norm(x, "norm", gain=False)
    op = out.producer
    ctx = _LPContext(Assumptions(), {})
    scratch_only = Var("F", "scratch")

    def delta_terms(op, xs, change, live, frozen, scratch):
        bound = solve._bound_var(scratch, [-N], scratch_only, "scratch bound")
        scratch.sound(-bound)
        scratch.minimum(op, ONE, -N)
        return {channel: [] for channel in solve.CHANNELS}

    monkeypatch.setattr(solve, "_delta_terms", delta_terms)
    result = solve._attained_change(op, [ONE], {x: solve.NO_CHANGE}, {}, {}, set(), True, True,
                                    Assumptions(), {}, ctx, None)
    assert result == []
    assert ctx.rows == []
    assert ctx.disjunctions == []
    assert ctx.minimums == {}
    assert scratch_only not in ctx.maxima
    assert scratch_only not in ctx.attained_maxima


@pytest.mark.parametrize("seed", range(30))
def test_piecewise_operations_match_sampled_rays(seed):
    rng = random.Random(seed)
    (x, fx), (y, fy) = _tree(rng, 4), _tree(rng, 4)
    rays = _rays(rng)
    assert all(x.at(w) == fx(w) and y.at(w) == fy(w) for w in rays)
    ray = witness(x, y)
    if ray is None:
        assert x.le(y) and all(fx(w) <= fy(w) for w in rays)
    else:
        assert not x.le(y) and fx(ray) > fy(ray)


def test_a_scale_that_is_one_power_law_on_every_ray_is_a_mono():
    assert mono_max([N, N * 2]) == N * 2 and isinstance(mono_max([N, N * 2]), Mono)
    scores = mono_max([-N, -L])
    assert isinstance(scores, Envelope) and scores - scores == ONE
    assert mono_min([mono_max([N, L]), N + L]) == mono_max([N, L])      # max(n, L) <= n L on every ray
    assert mono_max([mono_min([N, L]), L]) == L


def test_piecewise_operations_match_kink_boundaries_and_adjacent_interiors():
    """Exact comparison witnesses include the boundary and both interiors of a rational cone split."""
    rays = ({"width": Fraction(1), "depth": Fraction(1)},
            {"width": Fraction(2), "depth": Fraction(1)},
            {"width": Fraction(1), "depth": Fraction(2)})
    operations = (N + L, N - L, N * Fraction(2), N.max(L), N.min(L))
    expected = ((Fraction(2), Fraction(3), Fraction(3)), (Fraction(0), Fraction(1), Fraction(-1)),
                (Fraction(2), Fraction(4), Fraction(2)), (Fraction(1), Fraction(2), Fraction(2)),
                (Fraction(1), Fraction(1), Fraction(1)))
    assert tuple(tuple(expr.at(ray) for ray in rays) for expr in operations) == expected
    equivalent = (N + L, N + -L, N * 2, mono_max([N, L]), mono_min([N, L]))
    assert all(witness(left, right) is None and witness(right, left) is None
               for left, right in zip(operations, equivalent))


@pytest.mark.parametrize("seed", range(30))
def test_equal_scales_hash_alike_and_the_form_does_not_depend_on_order(seed):
    rng = random.Random(seed)
    (x, _), (y, _) = _tree(rng, 3), _tree(rng, 3)
    assert str(x.max(y)) == str(y.max(x)) and str(x.min(y)) == str(y.min(x)) and str(x + y) == str(y + x)
    z = (x + y) - y
    assert z == x and hash(z) == hash(x)


def test_monomials_that_are_never_the_scale_are_dropped():
    """max(min(n, n^2 / L), min(n, L), min(B, D)) is max(n, min(B, D)): it does not depend on depth."""
    B, D = Mono.of(batch=1), Mono.of(tokens=1)
    x = mono_max([mono_min([N, N * 2 - L]), mono_min([N, L]), mono_min([B, D])])
    assert x.groups == mono_max([N, mono_min([B, D])]).groups and "depth" not in x.axes


def test_a_componentwise_max_is_exact_only_on_the_axes():
    """width^-1 + depth^-1 is Theta(1) on each axis alone but vanishes where both grow; the componentwise max of the
    monomial engine read it as Theta(1) everywhere."""
    scores = mono_max([-N, -L])
    assert scores.get("width") == scores.get("depth") == 0
    assert scores.at({"width": Fraction(1), "depth": Fraction(1)}) == -1
    assert not ONE.le(scores) and witness(ONE, scores) == {"depth": Fraction(1, 2), "width": Fraction(1, 2)}


# ----- the counterexamples -------------------------------------------------------------------------------------------

def _routing() -> Graph:
    g = Graph()
    experts, d = g.dim("experts"), g.dim("fixed")
    x = g.input("x", experts)
    scores = g.add(g.scale(x, -N, "small_width"), g.scale(x, -L, "small_depth"), "scores")
    g.loss(g.route(g.bias(scores, "b"), g.input("values", (experts, d)), experts, ONE, "routed"))
    return g


def test_normalised_routing_changes_by_the_smaller_ratio():
    """weights s_e / sum s: their change is the bias step over the scores, width^-1 depth^-1 / (width^-1 + depth^-1)
    = min(width^-1, depth^-1)."""
    d = evaluate(_routing(), {"b": ParamScales(None, -N - L)})
    assert d.forward["b"] == mono_max([-N, -L])
    assert d.delta["routed"] == mono_min([-N, -L])
    assert d.issues == []


def _norm(gain: bool) -> Graph:
    g = Graph()
    x = g.input("x", g.dim("fixed"))
    g.loss(g.norm(g.bias(g.scale(x, -N, "small"), "b", zero_init=False), "norm", gain=gain))
    return g


def test_a_norm_passes_on_the_relative_change_on_every_ray():
    """Input width^-1 (a bias of init width^-1 added), the bias moving by depth^-1: the relative change depth^-1 /
    width^-1, saturated at a full rotation: min(1, width / depth), which vanishes where depth outgrows width."""
    d = evaluate(_norm(gain=False), {"b": ParamScales(-N, -L)})
    change = d.delta["norm"]
    assert change == mono_min([ONE, N - L])
    assert witness(ONE, change) == {"depth": Fraction(1)}


def test_a_trained_gain_keeps_the_norm_change_theta_1():
    """The known term (the gain's own Theta(1) update) is kept beside the ray-dependent relative change."""
    d = evaluate(_norm(gain=True), {"b": ParamScales(-N, -L), "norm": ParamScales(ONE, ONE)})
    assert d.delta["norm"] == ONE


# ----- the LP's negative dependencies ----------------------------------------------------------------------------------

def test_a_forward_scale_read_negatively_takes_the_previous_solve():
    ctx = _LPContext(Assumptions(), {"scores": -N})
    score, change = Affine.var(Var("F", "scores")), Affine.var(Var("Dshared", "scores"))
    assert ctx.sound(change - score) == change + N
    assert ctx.used_known
    assert ctx.sound(change + score) == change + score       # read positively: the upper bound is sound
    with pytest.raises(DerivationError, match="negatively"):
        ctx.sound(score - change)


def test_a_saturation_in_the_lp_is_x_where_provable_else_the_exact_minimum():
    """min(x, cap) in the LP: x where every feasible point has x <= cap; else an auxiliary M below both with the case
    split that M attains one (the stability disjunction), exact on every solved ray, Envelope constants included."""
    op = SimpleNamespace(output=SimpleNamespace(name="y"))
    gain, change = Affine.var(Var("sigma", "g")), Affine.var(Var("Dshared", "x"))
    x = Affine.var(Var("F", "x"))
    at_unit = _LPContext(Assumptions(), {"x": ONE})
    assert at_unit.saturate(op, gain + change - x, gain) == gain + change and not at_unit.disjunctions
    vanishing = _LPContext(Assumptions(), {"x": mono_max([-N, -L])})       # x read at the previous solve's scale
    m = vanishing.saturate(op, gain + change - x, gain)
    assert m == Affine.var(Var("M", "y:shared")) and vanishing.used_known
    (split,) = vanishing.disjunctions
    relative = gain + change + mono_min([N, L])
    assert set(split.alternatives) == {relative - m, gain - m}
    assert {expr for expr, _ in vanishing.rows} == {m - relative, m - gain}
    assert all(isinstance(why, solve.Frozen) for _, why in vanishing.rows)
    assert (relative - m).const.at({"width": Fraction(1), "depth": Fraction(2)}) == 1


def test_a_divisor_with_an_exact_scale_is_read_exactly():
    """A forward scale read negatively takes its exact affine form where every rule on its path is single-term."""
    ctx = _LPContext(Assumptions(), {"x": -N})
    ctx.divisors["x"] = Affine.var(Var("sigma", "W")) + N * Fraction(1, 2)
    change, x = Affine.var(Var("Dshared", "x")), Affine.var(Var("F", "x"))
    assert ctx.sound(change - x) == change - ctx.divisors["x"] and not ctx.used_known
    op, gain = SimpleNamespace(output=SimpleNamespace(name="y")), Affine.var(Var("sigma", "g"))
    m = ctx.saturate(op, gain + change - x, gain)             # x <= cap is not provable: the exact minimum
    relative = gain + change - ctx.divisors["x"]
    assert {expr for expr, _ in ctx.rows} == {m - relative, m - gain} and not ctx.used_known
    assert not any(isinstance(why, solve.Frozen) for _, why in ctx.rows)


def test_a_composite_scale_read_negatively_is_an_exact_maximum():
    """A negative composite read adds an exact-max attainment split."""
    ctx = _LPContext(Assumptions(), {"x": -N})
    parameter = Affine.var(Var("sigma", "W"))
    bound = solve._bound_var(ctx, [parameter, Affine(-N)], Var("F", "x"), "x is O(1)")
    change = Affine.var(Var("Dshared", "x"))
    assert ctx.sound(change - bound) == change - bound
    assert not ctx.used_known
    ctx.finalize_attained_maxima()
    (attainment,) = ctx.disjunctions
    assert set(attainment.alternatives) == {bound - parameter, bound + N}
    assert all(not isinstance(why, solve.Frozen) for _, why in ctx.rows)


def test_a_composite_forward_fixed_point_is_the_certified_maximum_from_every_start():
    """The graph-level F(p) = max(p, -1) counterexample selects p = 0 from either former frozen-row start."""
    g = Graph()
    n = g.dim("n", width=1)
    x = g.input("x", n)
    h = g.bias(g.scale(x, -N, "small"), "b", zero_init=False)
    g.loss(g.norm(h, "norm", gain=False))

    derived = derive_for(g, ADAM)
    assert derived.params["b"].sigma == ONE
    public = [certificate for certificate in derived.certificates
              if isinstance(certificate, SearchCertificate)
              and "exact maximum F[b]" in certificate.disjunction_whys]
    assert len(public) == 1
    assert verify_certificate(public[0]) == []

    assumptions = solve.resolve_assumptions(g, solve._for(g, ADAM, Assumptions()))
    for start in (ONE, -N):
        certificates, requests = [], []
        certificate_token = solve._solve_certificates.set(certificates)
        request_token = solve._branch_requests.set(requests)
        try:
            result = solve._solve(g, assumptions, (), {"b": start}, set(), {}, {}, frozenset())
            searches = [solve._certify_branches(*request) for request in requests]
        finally:
            solve._branch_requests.reset(request_token)
            solve._solve_certificates.reset(certificate_token)
        assert result.params["b"].sigma == ONE
        assert result.forward["b"] == ONE
        exact = [certificate for certificate in searches
                 if "exact maximum F[b]" in certificate.disjunction_whys]
        assert len(exact) == 1
        assert verify_certificate(exact[0]) == []


def _routed_block(score_scale: Mono) -> Graph:
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, topk = g.dim("experts"), g.dim("topk")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(h, "ln")
    s = g.scale(g.act(g.linear(x, experts, "W_router"), "sigmoid", "gate"), score_scale, "scores")
    y = g.grouped(g.act(g.grouped(x, experts, ff, "W_up"), "relu", "hid"), experts, d, "W_down")
    h = g.add(h, g.route(s, y, experts, topk, "routed"), "res")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


def test_a_routed_block_with_small_scores_reads_them_at_their_scale():
    """The normaliser divides by the scores (width^-1 here): the LP reads their exact scale and the derivation settles.
    Its attained Theta(1) change makes the read nondegenerate although its init scale vanishes."""
    d = derive_for(_routed_block(-N), ADAM)
    assert (d.params["W_router"].sigma, d.params["W_router"].mu) == (-N, -N)
    assert d.delta["routed"] == ONE
    assert d.forward["W_router"] == N * Fraction(-1, 2) and d.trained("W_router") == ONE
    read = next(read for read in d.reads if read.op == "gate")
    assert d.regimes()[read] is None and d.unmet() == {}


# ----- sampled projections agree with one-axis evaluations ----------------------------------------------------------

def _mlp_with_positions() -> Graph:
    graph = Graph(positions=Mono.of(positions=1))
    d_in, hidden, d_out = graph.dim("in"), graph.dim("hidden", width=1), graph.dim("out")
    value = graph.act(graph.linear(graph.input("x", d_in), hidden, "W_in"), "relu")
    value = graph.act(graph.linear(value, hidden, "W_h"), "relu")
    graph.loss(graph.linear(value, d_out, "W_out"))
    return graph


def _along(d, rates):
    """``d``'s evaluation redone on the graph in which the axes grow together at ``rates`` as one axis."""
    g = d.graph.along(rates)
    scales = {name: ParamScales(*(None if m is None else along_scale(m, rates) for m in (s.sigma, s.mu, s.grown)))
              for name, s in d.scales.items()}
    factors = {name: along_scale(m, rates) for name, m in d.evaluated_factors.items()}
    return solve._evaluated(g, scales, solve._along_assumptions(d.assumptions, rates, d.graph, g), factors)


def _projected(d) -> dict:
    out = {f"{kind}[{t}]": v for kind in ("forward", "delta", "grad") for t, v in getattr(d, kind).items()}
    out.update({f"grad[{name}]": r.grad for name, r in d.params.items()})
    return out


def _derived(make, optimizer):
    return lambda: derive_for(make(), optimizer)


@pytest.mark.parametrize("make", [
    _derived(_mlp_with_positions, ADAM),        # a coupled learning rate min(n^-1/2, positions^1/2 n^-1)
    lambda: evaluate(_routing(), {"b": ParamScales(None, -N - L)}),
    lambda: evaluate(_norm(gain=False), {"b": ParamScales(-N, -L)}),
    lambda: evaluate(_gelu_on_an_interior_scale(), {"W_in": ParamScales(ONE, ONE),
                                                    "W_out": ParamScales(-N, -N)}),
    pytest.param(_derived(lambda: moe_block("sqrt_softplus"), MUON), marks=pytest.mark.slow),   # the router's lr
], ids=["positions", "routing", "norm", "gelu", "moe_muon"])
def test_an_evaluation_projects_to_the_evaluation_on_sampled_rays(make):
    """Regression coverage on rates 0, 1, and 2; this is not a certificate for the whole nonnegative cone."""
    d = make()
    scales = _projected(d)
    axes = sorted({a for v in scales.values() if v is not None for a in v.axes})
    assert any(isinstance(v, Envelope) for v in scales.values())
    rays = [dict(zip(axes, map(Fraction, w))) for w in itertools.product((0, 1, 2), repeat=len(axes)) if any(w)]
    for rates in rays:
        along = _projected(_along(d, rates))
        assert along.keys() == scales.keys()
        wrong = {k: (v.at(rates), along[k]) for k, v in scales.items()
                 if (v is None) != (along[k] is None) or v is not None and along[k] != Mono.of(t=v.at(rates))}
        assert not wrong, (rates, wrong)


def test_derive_recovers_the_joint_rule_when_coupled_axes_are_solved():
    d = derive_for(_mlp_with_positions(), ADAM)
    assert d.params["W_h"].mu == mono_min([Mono.of(width="-1/2"), Mono.of(positions="1/2", width=-1)])


def test_a_stream_fixed_point_that_jumps_across_the_cone_is_reported_not_iterated():
    """An interior jump remains unsettled and suppresses propagation shares."""
    g, scales = slow_stream(-5)
    d = evaluate(g, scales)
    assert not d.settled
    assert any(i.startswith(f"residual stream changes still move inside the cone {solve.INTERIOR_SWEEPS} sweeps after "
                            "every axis settled") for i in d.issues)
    assert any("are not derived: the residual streams did not settle" in i for i in d.issues)
    assert d.assumptions.propagation == Propagation()


def test_a_scale_beyond_the_size_bound_is_reported_not_normalised():
    """The median of k axes as a max of pairwise mins grows with k; past `MAX_MONOMIALS` it is refused."""
    axes = [Mono.of(**{f"a{i}": 1}) for i in range(7)]
    with pytest.raises(ScaleTooComplex, match="42 monomials"):
        mono_max([mono_min([a, b]) for i, a in enumerate(axes) for b in axes[i + 1:]])


def _has_positive_ray(rows) -> bool:
    """An independent oracle (HiGHS, floating point): max s over s <= r . w, w >= 0, sum w = 1 is positive."""
    if any(not r.powers for r in rows):
        return False
    axes = sorted({a for r in rows for a in r.axes})
    result = linprog([0.0] * len(axes) + [-1.0], A_ub=[[-float(r.get(a)) for a in axes] + [1.0] for r in rows],
                     b_ub=[0.0] * len(rows), A_eq=[[1.0] * len(axes) + [0.0]], b_eq=[1.0],
                     bounds=[(0, None)] * len(axes) + [(None, 1)])
    return -result.fun > 1e-9


def _random_groups(rng, count, size, axes):
    return tuple(tuple(Mono.from_dict({a: Fraction(rng.randint(-3, 3), rng.choice((1, 2))) for a in axes})
                       for _ in range(rng.randint(1, size))) for _ in range(count))


@pytest.mark.parametrize("seed", range(20))
def test_the_ray_search_is_exact_against_an_independent_lp(seed):
    rng = random.Random(seed)
    for _ in range(25):
        axes = rng.sample(AXES, rng.randint(1, 4))
        rows = [r for (r,) in _random_groups(rng, rng.randint(1, 12), 1, axes) if r.powers] or [Mono.of(width=-1)]
        ray = _positive_ray(rows)
        assert (ray is not None) == _has_positive_ray(rows)
        assert ray is None or all(r.at(ray) > 0 for r in rows)


@pytest.mark.parametrize("seed", range(20))
def test_the_strict_minimiser_search_decides_le_as_the_exhaustive_choice_search(seed):
    """`_violation` branches on each group's strict minimiser; the definition branches on any member below min F."""
    rng = random.Random(seed)
    for _ in range(10):
        axes = rng.sample(AXES, rng.randint(2, 4))
        f, g = _random_groups(rng, 2, 3, axes), _random_groups(rng, 4, 3, axes)
        exhaustive = any(_has_positive_ray([m - h for h in choice for m in group])
                         for group in f for choice in itertools.product(*g))
        assert (_violation(f, g) is not None) == exhaustive


@pytest.mark.parametrize("seed", range(20))
def test_the_normal_form_keeps_the_value_on_every_ray(seed):
    """Groups dropped by insertion and monomials dropped afterwards never change the max: checked both ways by the
    exhaustive search and on sampled rays."""
    rng = random.Random(seed)
    axes = rng.sample(AXES, 3)
    groups = _random_groups(rng, 6, 3, axes)
    reduced = mono_max([mono_min(g) for g in groups])
    for left, right in ((groups, _groups(reduced)), (_groups(reduced), groups)):
        assert not any(_has_positive_ray([m - h for h in choice for m in group])
                       for group in left for choice in itertools.product(*right))
    assert all(reduced.at(w) == max(min(m.at(w) for m in g) for g in groups) for w in _rays(rng))


@pytest.mark.parametrize("seed", range(20))
def test_a_sum_drops_only_pairs_that_never_attain_it(seed):
    """`Envelope.__add__` keeps the pairs of groups that attain the sum on an open set (`_summands`): equal, as a
    function, to the max over all pairs; with groups that tie on an open set (min(a, b) and min(a, c) where a binds)."""
    rng = random.Random(seed)
    axes = rng.sample(AXES, 3)
    a, b, c = (Mono.of(**{axis: 1}) for axis in axes)
    x = mono_max([mono_min([a, b]), mono_min([a, c]), mono_min(_random_groups(rng, 1, 3, axes)[0])])
    y = mono_max([mono_min(g) for g in _random_groups(rng, 4, 3, axes)])
    every_pair = Envelope(tuple(tuple(m + h for m in g for h in k) for g in _groups(x) for k in _groups(y)))
    assert x + y == every_pair
    assert all((x + y).at(w) == x.at(w) + y.at(w) for w in _rays(rng))


def test_redundant_expansion_is_reduced_before_the_size_bound():
    dominant = Mono.of(width=-1)
    expanded = mono_min([dominant, *(Mono.of(width=i) for i in range(40))])
    assert expanded == dominant
    assert mono_max([Mono.of(width=i) for i in range(40)]) == Mono.of(width=39)


def test_globally_redundant_expansion_is_reduced_before_the_size_bound():
    x, y = Mono.of(x=1), Mono.of(y=1)
    interpolations = [x * Fraction(k, 34) + y * Fraction(34 - k, 34) for k in range(35)]
    assert mono_max(interpolations) == mono_max([x, y])


def test_dividing_by_an_unattained_forward_scale_is_stated(monkeypatch):
    """The norm divides by its input's scale; when a claim on that input's path is only an upper bound (made unattained
    here), the derivation states that it reads the divisor as attained."""
    from dataclasses import replace
    from tensor_engine import claims
    from tests.patching import patch_everywhere
    graph = _norm(gain=True)
    assert not any(s.name == "attained divisors" for s in derive_for(graph, ADAM).stated)
    patch_everywhere(monkeypatch, "GAIN_FORWARD", claims.GAIN_FORWARD,
                     replace(claims.GAIN_FORWARD, unattained="an upper bound, for the test"))
    (stated,) = [s for s in derive_for(_norm(gain=True), ADAM).stated if s.name == "attained divisors"]
    assert "the forward scales of b," in stated.statement


def test_dividing_by_an_exact_unattained_scale_is_stated(monkeypatch):
    """A divisor read at its exact affine form (one forward term) is stated as attained just like one read at the
    previous solve's value: the gain's output divides the second norm."""
    from dataclasses import replace
    from tensor_engine import claims
    from tests.patching import patch_everywhere

    def graph():
        g = Graph()
        x = g.input("x", g.dim("fixed"))
        g.loss(g.norm(g.norm(g.scale(x, -N, "small"), "n1", gain=True), "n2"))
        return g
    assert not any(s.name == "attained divisors" for s in derive_for(graph(), ADAM).stated)
    patch_everywhere(monkeypatch, "GAIN_FORWARD", claims.GAIN_FORWARD,
                     replace(claims.GAIN_FORWARD, unattained="an upper bound, for the test"))
    real, exact_reads = _LPContext._known_reads, []

    def spy(self, expr):
        exact_reads.extend(v.owner in self.divisors for v, c in expr.coeffs if c < 0 and v == Var("F", "n1"))
        return real(self, expr)
    monkeypatch.setattr(_LPContext, "_known_reads", spy)
    divided = solve._build(graph(), Assumptions(), {}, set(), {})[5]
    assert exact_reads and all(exact_reads) and "n1" in divided
    (stated,) = [s for s in derive_for(graph(), ADAM).stated if s.name == "attained divisors"]
    assert "n1" in stated.statement


def test_identical_envelopes_compare_without_semantic_reduction(monkeypatch):
    """Canonical envelopes recur in propagation dictionaries; equality recognizes their exact immutable form directly."""
    x, y = Mono.of(width=1), Mono.of(depth=1)
    left = Envelope(((x, y),))
    right = Envelope(((x, y),))

    def unexpected(*args):
        raise AssertionError("structurally identical envelopes must not run the semantic comparison")

    monkeypatch.setattr("tensor_engine.exponents._violation", unexpected)
    assert left == right
    assert hash(left) == hash(right)
