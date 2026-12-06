"""Tests for piecewise-monomial exponent algebra and its solver integration."""
from __future__ import annotations

import itertools
import random
import re
import threading
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import pytest
from scipy.optimize import linprog

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, derive_for, exponents, solve, validate
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.exponents import (ONE, Affine, Envelope, Var, _groups, _positive_ray, _violation, free, mono_max,
                                        mono_min, witness)
from tensor_engine.bound_types import lower
from tensor_engine.bounds import LOWER, UPPER, bounds
from tensor_engine.errors import DerivationError, ScaleTooComplex
from tensor_engine.graph import along_scale
from tensor_engine.model_zoo.models import (dropout_stack, hourglass, mlp_with_positions, readout_into_stack,
                                           slow_stream, transformer, two_stage_stack)
from tensor_engine.primitives.route import moe_block
from tensor_engine.rules import ParamScales
from tensor_engine.solve import _LPContext, evaluate
from tensor_engine.assumptions import Assumptions, NotMaximal, Propagation
from tests.cached import cache
from tests.known_misses import listed
from tests.test_held_rules import crossed_fans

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
    experts, d = g.dim("experts", base_size=3), g.dim("fixed")
    x = g.input("x", experts)
    scores = g.add(g.scale(x, -N, "small_width"), g.scale(x, -L, "small_depth"), "scores")
    g.loss(g.route(g.bias(scores, "b"), g.input("values", (experts, d)), experts, ONE, "routed",
                   top_base_size=2))    # k >= 2: a renormalised k = 1 weight is constant
    return g


def test_normalised_routing_changes_by_the_smaller_ratio():
    """weights s_e / sum s: their change is the bias step over the scores, width^-1 depth^-1 / (width^-1 + depth^-1)
    = min(width^-1, depth^-1); the re-selections that ratio of step to margin causes add its root (claims.ROUTE_FLIP),
    which is larger: min(width^-1/2, depth^-1/2). An upper reading: the flip term's lower side needs the Gram
    hypothesis, which the engine does not check (route_flip is unattained)."""
    d = evaluate(_routing(), {"b": ParamScales(None, -N - L)})
    assert d.forward["b"] == mono_max([-N, -L])
    assert d.delta["routed"] == mono_min([-N / 2, -L / 2])
    assert d.unresolved == []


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

def test_a_forward_scale_read_negatively_is_held_and_a_trained_one_takes_the_previous_solve():
    """A forward scale without an exact affine form read negatively stays its variable, held at one of its terms
    (`_LPContext.held`); a trained scale read negatively takes the previous solve's."""
    ctx = _LPContext(Assumptions(), {"scores": -N})
    score, change = Affine.var(Var("F", "scores")), Affine.var(Var("Dshared", "scores"))
    assert ctx.sound(change - score) == change - score
    assert list(ctx.held) == [Var("F", "scores")] and not ctx.used_known
    trained = Affine.var(Var("T", "scores"))
    assert ctx.sound(change - trained) == change + N
    assert ctx.used_known
    assert ctx.sound(change + score) == change + score       # read positively: the upper bound is sound
    with pytest.raises(DerivationError, match="negatively"):
        ctx.sound(score - change)


def test_a_saturation_in_the_lp_is_x_where_provable_else_the_exact_minimum():
    """min(x, cap) in the LP: x where every feasible point has x <= cap; else an auxiliary M below both with the case
    split that M attains one (the stability disjunction), exact on every solved ray, Envelope constants included. A
    divisor without an exact affine form is read at the previous solve's scale (not held: `_LPContext.saturate`)."""
    op = SimpleNamespace(output=SimpleNamespace(name="y"))
    gain, change = Affine.var(Var("sigma", "g")), Affine.var(Var("Dshared", "x"))
    x = Affine.var(Var("F", "x"))
    at_unit = _LPContext(Assumptions(), {"x": ONE})
    assert at_unit.saturate(op, gain + change - x, gain) == gain + change and not at_unit.disjunctions
    vanishing = _LPContext(Assumptions(), {"x": mono_max([-N, -L])})       # x read at the previous solve's scale
    m = vanishing.saturate(op, gain + change - x, gain)
    assert m == Affine.var(Var("M", "y:shared")) and vanishing.used_known and not vanishing.held
    (split,) = vanishing.disjunctions
    relative = gain + change + mono_min([N, L])
    assert set(split.alternatives) == {relative - m, gain - m}
    assert {expr for expr, _ in vanishing.rows} == {m - relative, m - gain}
    assert all(isinstance(why, solve.Frozen) for _, why in vanishing.rows)
    assert (relative - m).const.at({"width": Fraction(1), "depth": Fraction(2)}) == 1


def test_a_divisor_with_an_exact_scale_is_read_exactly():
    """A forward scale read negatively takes its exact affine form where every rule on its path is single-term."""
    ctx = _LPContext(Assumptions(), {"x": -N})
    exact = Affine.var(Var("sigma", "W")) + N * Fraction(1, 2)
    ctx.divisors["x"] = lower([exact], "divisor x")
    change, x = Affine.var(Var("Dshared", "x")), Affine.var(Var("F", "x"))
    assert ctx.sound(change - x) == change - exact and not ctx.used_known
    op, gain = SimpleNamespace(output=SimpleNamespace(name="y")), Affine.var(Var("sigma", "g"))
    m = ctx.saturate(op, gain + change - x, gain)             # x <= cap is not provable: the exact minimum
    relative = gain + change - exact
    assert {expr for expr, _ in ctx.rows} == {m - relative, m - gain} and not ctx.used_known
    assert not any(isinstance(why, solve.Frozen) for _, why in ctx.rows)


def _routed_block(score_scale: Mono) -> Graph:
    g = Graph()
    vocab, d, ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("ff", width=1)
    experts, topk = g.dim("experts", base_size=4), g.dim("topk", base_size=2)     # k >= 2: see `_routing`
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
    _derived(mlp_with_positions, ADAM),        # a coupled learning rate min(n^-1/2, positions^1/2 n^-1)
    lambda: evaluate(_routing(), {"b": ParamScales(None, -N - L)}),
    lambda: evaluate(_norm(gain=False), {"b": ParamScales(-N, -L)}),
    lambda: evaluate(_gelu_on_an_interior_scale(), {"W_in": ParamScales(ONE, ONE),
                                                    "W_out": ParamScales(-N, -N)}),
    pytest.param(_derived(lambda: moe_block("sqrt_softplus"), MUON), marks=pytest.mark.slow),   # the router's lr
    _derived(hourglass, ADAM),                  # coupled inits min(fan_in^-1/2, fan_out^1/2 / fan_in)
], ids=["positions", "routing", "norm", "gelu", "moe_muon", "hourglass"])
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
    d = derive_for(mlp_with_positions(), ADAM)
    assert d.params["W_h"].mu == mono_min([Mono.of(width="-1/2"), Mono.of(positions="1/2", width=-1)])


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_an_init_whose_fans_grow_on_different_axes_is_the_joint_rule(optimizer):
    """merge's fan-in grows with ``outer``, its fan-out with ``inner``: the largest stable init is
    min(fan_in^-1/2, fan_out^1/2 / fan_in), CLT at init against W0 acting coherently on an input change built through
    W0^T. Per axis that is a readout's 1/outer and an input layer's 1; their product, 1/outer, is too small wherever
    inner grows too (1/n instead of n^-1/2 on the diagonal). The rule restricted to each ray is the derivation along
    it."""
    g = hourglass()
    d = derive_for(g, optimizer)
    assert d.unresolved == []
    assert d.params["merge"].sigma == mono_min([Mono.of(outer="-1/2"), Mono.of(inner="1/2", outer=-1)])
    assert d.params["split"].sigma == mono_min([Mono.of(inner="-1/2"), Mono.of(outer="1/2", inner=-1)])
    for ray in ((1, 0), (0, 1), (1, 1), (2, 1), (1, 2), (3, 1)):
        rates = {"outer": Fraction(ray[0]), "inner": Fraction(ray[1])}
        along = derive_for(g.along(rates), optimizer)
        for name, r in d.params.items():
            for kind in ("sigma", "mu"):
                assert getattr(r, kind).at(rates) == getattr(along.params[name], kind).get("t"), (ray, name, kind)


@cache
def _readout_stack_derivation(optimizer, final_norm):
    return derive_for(readout_into_stack(final_norm), optimizer)


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
@pytest.mark.parametrize("final_norm", [False, True], ids=["readout", "final_norm"])
def test_zero_writes_into_a_grown_stream_are_bounded_at_its_trained_scale(optimizer, final_norm):
    """The stream starts at merge's output, outer^-1/2 at init (a readout's) and Theta(1) after merge's first update.
    Its zero-init writer, read at the size it grows to, is bounded over depth against that trained size, so its step
    has no outer factor (against the init scale: L^1/2 outer^-1/2 times the inner rule); the stream's init scale, and
    so every gradient through it, stay at init."""
    d = _readout_stack_derivation(optimizer, final_norm)
    inexact = [s for s in d.stated if s.name == "previous-solve fixed point" and "not exact for" in s.statement]
    assert bool(inexact) == final_norm and not d.issues     # (tests/test_frozen_reads.py)
    assert d.unresolved == [] and d.assumptions.grown_starts == ("mid",)
    assert d.forward["mid"] == d.forward["merge"] and d.forward["merge"].get("outer") == Fraction(-1, 2)
    assert d.params["mid.down"].mu.get("outer") == 0
    assert d.params["mid.down"].mu.get("inner") == (-1 if optimizer is ADAM else Fraction(-1, 2))
    assert any(s.name == "streams read at their start's change" for s in d.stated)


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
def test_a_step_growing_with_the_gradient_keeps_the_init_reading(gradient_scale):
    """SGD's first step is sized by the gradient at init, which the norms reading the stream's vanishing init amplify:
    no stream is read at its start's change, at either gradient scale, the writer keeps the cap, and the derivation
    says which stream it does not read so."""
    d = derive_for(readout_into_stack(final_norm=True), SGD, Assumptions(gradient_scale=gradient_scale))
    assert d.unresolved == [] and d.assumptions.grown_starts == ()
    assert d.params["mid.down"].mu.get("outer") == Fraction(-1, 2)
    names = {s.name: s.statement for s in d.stated}
    assert "streams read at their start's change" not in names
    assert names["streams not read at their start's change"].startswith("stream mid:")


@pytest.mark.slow
def test_a_diagonal_that_floated_a_held_init_does_not_certify_the_held_rules():
    """merge's init floats on the (inner, outer) diagonal but is held in the component that joins depth
    (init_independent_of): that diagonal's searches are dropped, so the rules derive without the held-init retry."""
    d = derive_for(readout_into_stack(final_norm=True), SGD, init_independent_of=("depth",))
    assert d.unresolved == [] and "mu[mid.down]" in d.coupled and d.params["merge"].sigma == Mono.of(outer=-1)
    assert not [note for note in d.joint_optimality_unchecked if "does not reproduce its certificates" in note.reason]


# Finite-size allowances (`validate.off`): base widths 32-64 up to x8 through norms and residual streams, where
# subleading terms bend a per-step change's slope (measured up to 0.29 off, hourglass), and the same under SGD.
STACK_SIZES, SGD_STACK_SIZES = 0.35, 0.4
# seeds giving each run's checks k se within its allowance (`validate.off`'s power rule)
STACK_SEEDS, SGD_SEEDS = 8, 6


def _shifted(name, quantity, axis, shift):
    """An `edit_rules` raising parameter ``name``'s ``quantity`` exponent by ``shift`` along ``axis``."""
    def edit(rules):
        rules[name] = replace(rules[name], **{quantity: getattr(rules[name], quantity) + Mono.of(**{axis: shift})})
        return rules
    return edit


@pytest.mark.slow
def test_sgd_on_a_stack_after_a_readout_conforms():
    """SGD along ``outer`` on the stack read through a final norm: the changes of merge, the writer and the stream
    measured on the executed model follow the derived exponents (the reviewer's counterexample to reading the stream
    at its trained scale under SGD)."""
    checks = {(c.quantity, c.name): c for c in validate.conformance(
        readout_into_stack(final_norm=True), SGD, "outer", base={"a": 32, "b": 32, "f": 64, "in": 8, "out": 8},
        base_depth={"mid": 2}, seeds=SGD_SEEDS)}
    changes = [checks[("delta", name)] for name in ("merge", "mid.down", "mid.res")]
    assert validate.off(changes, SGD_STACK_SIZES) == []


@pytest.mark.slow
def test_the_sgd_stack_gate_fires_on_a_mutated_lr():
    """The writer's lr raised by n^1 along ``outer`` moves its per-step change far above the engine's."""
    checks = validate.conformance(
        readout_into_stack(final_norm=True), SGD, "outer", base={"a": 32, "b": 32, "f": 64, "in": 8, "out": 8},
        base_depth={"mid": 2}, seeds=SGD_SEEDS, edit_rules=_shifted("mid.down", "lr", "outer", Fraction(1)))
    assert any(f.startswith("delta   mid.down ") for f in validate.fired(checks, SGD_STACK_SIZES))


@pytest.mark.parametrize("optimizer", [ADAM, SGD, MUON], ids=["adam", "sgd", "muon"])
def test_random_writes_stay_within_the_streams_init_scale(optimizer):
    """Control: a writer with a random init is summed over depth at init, against the stream's init scale: its init
    keeps the outer^-1/2 that holds it under merge's vanishing output."""
    d = derive_for(readout_into_stack(final_norm=True, zero_writes=False), optimizer)
    assert d.unresolved == [] and d.params["mid.down"].sigma.get("outer") == Fraction(-1, 2)


def test_a_stream_whose_start_does_not_change_is_read_at_its_init_scale():
    """Control: the start frozen at a given vanishing init (nothing upstream trains) has no first-step change, so the
    stream is read at its init scale and the blocks' writer keeps the cap, its norm's read vanishing (scale-free above
    its floor: no issue)."""
    d = derive_for(readout_into_stack(frozen=True), ADAM, init={"merge": Mono.of(outer=-1)})
    assert d.assumptions.grown_starts == () and d.delta["merge"] is None
    assert d.params["mid.down"].mu == Mono.of(inner=-1, outer="-1/2")
    assert any(r.op == "mid.norm" and r.scale_free and isinstance(ray, dict) for r, ray in d.regimes().items())
    assert not any(issue.startswith("degenerate: norm") for issue in d.issues)


def test_evaluate_derives_the_grown_starts_of_a_parameterization():
    """`evaluate` derives `Assumptions.grown_starts` when not given, as derive does: it accepts derive's own output."""
    d = derive_for(readout_into_stack(), ADAM)
    e = evaluate(d.graph, d.scales, replace(d.assumptions, grown_starts=None, propagation=None), d.evaluated_factors)
    assert e.unresolved == [] and e.assumptions.grown_starts == ("mid",)


def test_a_crossed_fan_held_by_an_init_independent_axis_is_reported():
    """merge's init may not depend on ``depth``; on rays along it the crossed fan is held and the derivation says so."""
    d = derive_for(readout_into_stack(), ADAM, Assumptions(grown_starts=()), init_independent_of=("depth",))
    assert d.params["merge"].sigma == Mono.of(outer=-1)
    assert any(note.reason.startswith("sigma[merge]: a crossed fan's init, held on the rays along depth")
               for note in d.joint_optimality_unchecked)


def test_an_init_coupling_without_a_certified_atlas_is_held_and_reported(monkeypatch):
    """Sampled pieces are not trusted for an init: where the component's atlas is not certified (here its budget is
    exhausted), the crossed fans' inits keep their per-axis product and the derivation says so."""
    monkeypatch.setattr(solve, "PARAMETRIC_REGION_BUDGET", 1)
    graph = hourglass()
    d = derive_for(graph, ADAM)
    assert d.unresolved == []
    assert (d.params["merge"].sigma, d.params["split"].sigma) == (Mono.of(outer=-1), Mono.of(inner=-1))
    assert {i.params for i in d.issues if isinstance(i, NotMaximal) and "crossed_fans" in i} == {("merge",), ("split",)}
    held = [note for note in d.joint_optimality_unchecked
            if note.reason.startswith("every sigma over (inner, outer): held")]
    assert held and all(set(note.owners) == crossed_fans(graph, ("inner", "outer")) for note in held)


def test_noise_rows_built_from_the_previous_solve_are_frozen():
    """A norm's noise term divides by its input's scale, read from the previous solve: its rows are `Frozen`."""
    g = dropout_stack(1)
    d = derive_for(g, ADAM)
    known_reads = []
    real = solve._noise_terms

    def spy(op, xs, dxs, frozen, ctx, channel):
        ctx.used_known = False
        out = real(op, xs, dxs, frozen, ctx, channel)
        if ctx.used_known:
            known_reads.append(f"term of N{channel}[{op.output.name}]")
        return out

    solve._noise_terms = spy
    try:
        rows = solve.build(g, solve.resolve_assumptions(g, d.assumptions), dict(d.forward),
                            {n for n, p in g.params.items() if p.zero_init}, {}).rows
    finally:
        solve._noise_terms = real
    built = [why for _, why in rows if why in known_reads]
    assert known_reads and len(built) >= len(known_reads) and all(isinstance(why, solve.Frozen) for why in built)


def test_a_stream_fixed_point_that_jumps_across_the_cone_is_reported_not_iterated():
    """slow_stream's change climbs by width^1/8 depth^-1/2 per sweep until a norm caps it: above width = 4 depth it
    reaches the cap, below it never moves. That fixed point is not continuous on the cone (no piecewise power law): the
    evaluation derives the jump, says so, and does not derive propagation shares from it."""
    g, scales = slow_stream(-5)
    d = evaluate(g, scales, unsettled=True)
    assert not d.settled
    assert any(i.startswith("residual stream changes jump (derived): ") for i in d.issues)
    assert any("are not derived: the residual streams did not settle" in i for i in d.issues)
    assert d.assumptions.propagation == Propagation()


def test_a_scale_beyond_the_size_bound_is_reported_not_normalised():
    """The median of k axes as a max of pairwise mins grows with k; past `MAX_MONOMIALS` it is refused."""
    axes = [Mono.of(**{f"a{i}": 1}) for i in range(7)]
    with pytest.raises(ScaleTooComplex, match="42 monomials"):
        mono_max([mono_min([a, b]) for i, a in enumerate(axes) for b in axes[i + 1:]])


def test_a_free_block_holds_more_than_the_size_bound_and_its_forms_stay_bounded_outside():
    """Inside `free` the median of 7 axes (42 monomials) is formed; the same form outside is refused: the bound is read
    at each call, not cached with the form."""
    axes = [Mono.of(**{f"a{i}": 1}) for i in range(7)]

    def median():
        return mono_max([mono_min([a, b]) for i, a in enumerate(axes) for b in axes[i + 1:]])
    with free(["s"]):
        assert sum(map(len, _groups(median()))) == 42
    with pytest.raises(ScaleTooComplex, match=re.escape("42 monomials (more than 32)")):
        median()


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


def test_a_certificate_found_before_a_clear_is_not_published_under_reused_row_ids(monkeypatch):
    """A search looks up its rows' ids, then another thread clears the empty-cone memo and its new rows take the same
    ids before the search publishes its certificate of no ray: the stale certificate is dropped, so the new rows, which
    have a ray, still find it."""
    empty, other = (Mono.of(width=1), Mono.of(width=-1)), (Mono.of(depth=1), Mono.of(seq=1))
    real, interleaved = exponents._positive_on, []

    def clear_meanwhile(rows, ray):
        if not interleaved:     # the other thread: past the cap, so it clears, and its rows take ids 0 and 1
            interleaved.append(True)
            monkeypatch.setattr(exponents, "_EMPTY_CONES_HELD", exponents._EMPTY_CONES_CAP + 1)
            other_thread = threading.Thread(target=lambda: interleaved.append(_positive_ray.__wrapped__(other)))
            other_thread.start()
            other_thread.join()
        return real(rows, ray)
    monkeypatch.setattr(exponents, "_EMPTY_CONES", {})
    monkeypatch.setattr(exponents, "_ROW_IDS", {})
    monkeypatch.setattr(exponents, "_positive_on", clear_meanwhile)
    assert _positive_ray.__wrapped__(empty) is None
    assert interleaved[1] is not None and exponents._ROW_IDS == {(("depth", 1, 1),): 0, (("seq", 1, 1),): 1}
    assert _positive_ray.__wrapped__(other) is not None


@pytest.mark.parametrize("seed", range(20))
def test_the_ray_search_is_exact_against_an_independent_lp(seed):
    rng = random.Random(seed)
    for _ in range(25):
        axes = rng.sample(AXES, rng.randint(1, 4))
        rows = [r for (r,) in _random_groups(rng, rng.randint(1, 12), 1, axes) if r.powers] or [Mono.of(width=-1)]
        ray = _positive_ray.__wrapped__(tuple(rows))
        assert (ray is not None) == _has_positive_ray(rows)
        assert ray is None or all(r.at(ray) > 0 for r in rows)


def test_the_ray_cache_returns_the_fresh_ray_and_misses_on_any_changed_row():
    rows = (Mono.of(width=-1, depth=1), Mono.of(width=1, depth=-Fraction(1, 2)))
    _positive_ray.cache_clear()
    fresh = _positive_ray.__wrapped__(rows)
    assert _positive_ray(rows) == fresh
    assert _positive_ray(rows) is _positive_ray(rows)
    for changed in (rows[::-1], rows[:1], (*rows, Mono.of(depth=1)), (rows[0], Mono.of(width=2, depth=-1))):
        before = _positive_ray.cache_info().misses
        assert _positive_ray(changed) == _positive_ray.__wrapped__(changed)
        assert _positive_ray.cache_info().misses == before + 1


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
    graph = Graph()
    x = graph.input("x", graph.dim("fixed"))
    graph.loss(graph.norm(graph.norm(x, "n1", gain=True), "n2"))
    assert not any(s.name == "attained divisors" for s in derive_for(graph, ADAM).stated)
    patch_everywhere(monkeypatch, "RMS_NORM_OUTPUT", claims.RMS_NORM_OUTPUT,
                     replace(claims.RMS_NORM_OUTPUT, unattained="an upper bound, for the test"))
    (stated,) = [s for s in derive_for(graph, ADAM).stated if s.name == "attained divisors"]
    assert "the forward scales of n1," in stated.statement


def test_dividing_by_an_exact_unattained_scale_is_stated(monkeypatch):
    """An exact affine form (one forward term) resting on an upper-only reading is no divisor (`bound_types.Divisors`
    holds witnessed ones only): the read falls back as one with no exact form does, and is stated attained."""
    from dataclasses import replace
    from tensor_engine import claims
    from tests.patching import patch_everywhere

    def graph():
        g = Graph()
        x = g.input("x", g.dim("fixed"))
        g.loss(g.norm(g.norm(g.scale(x, -N, "small"), "n1", gain=True), "n2"))
        return g
    assert not any(s.name == "attained divisors" for s in derive_for(graph(), ADAM).stated)
    patch_everywhere(monkeypatch, "RMS_NORM_OUTPUT", claims.RMS_NORM_OUTPUT,
                     replace(claims.RMS_NORM_OUTPUT, unattained="an upper bound, for the test"))
    real, exact_reads = _LPContext._known_reads, []

    def spy(self, expr, hold=True):
        exact_reads.extend(v.owner in self.divisors for v, c in expr.coeffs if c < 0 and v == Var("F", "n1"))
        return real(self, expr, hold)
    monkeypatch.setattr(_LPContext, "_known_reads", spy)
    divided = solve.build(graph(), solve.resolve_assumptions(graph(), Assumptions()), {}, set(), {}).divided
    assert exact_reads and not any(exact_reads) and "n1" in divided
    (stated,) = [s for s in derive_for(graph(), ADAM).stated if s.name == "attained divisors"]
    assert "n1" in stated.statement


def test_dividing_by_an_upper_only_forward_term_is_stated(monkeypatch):
    """Positivity classifications, not only ``Claim.unattained``, guard reciprocal scale reads."""
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    h = g.stream(g.linear(g.input("x", fixed), width, "W_in"), "stream", depth=L)
    h = g.residual(h, g.linear(h, width, "W_branch"), "res", normalized="step")
    g.loss(g.norm(h, "read_divisor", gain=False), CROSS_ENTROPY)

    (stated,) = [s for s in derive_for(g, ADAM).stated if s.name == "attained divisors"]
    assert "res" in stated.statement

    from tensor_engine.claims import positivity
    monkeypatch.setitem(positivity.ATTAINS,
                        ("residual", "forward", "normalized_residual_forward", 0, "1"), "exact")
    assert all(s.name != "attained divisors" for s in derive_for(g, ADAM).stated)


def test_dividing_by_a_normalized_residual_without_its_side_conditions_is_stated():
    """Renormalised inputs and a relu branch (not odd in W_branch): stream / branch orthogonality is not derived."""
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    h = g.stream(g.norm(g.linear(g.input("x", fixed), width, "W_in"), "n0", gain=False), "stream", depth=L)
    branch = g.norm(g.act(g.linear(h, width, "W_branch"), "relu", name="branch"), "bn", gain=False)
    h = g.residual(h, branch, "res", normalized="step")
    g.loss(g.norm(h, "read_divisor", gain=False), CROSS_ENTROPY)
    (stated,) = [s for s in derive_for(g, ADAM).stated if s.name == "attained divisors"]
    assert "res" in stated.statement


@pytest.mark.parametrize(("transform", "roles"), [
    (("pad", (-1, 0), 0), ("x0",)),
    (("pad", (1, 0), 2), ("x0", "1")),
], ids=("symbolic", "symbolic_and_constant"))
def test_dividing_by_an_upper_only_passthrough_term_is_stated(monkeypatch, transform, roles):
    """Unclaimed passthrough terms resolve both symbolic-input and constant alternatives through the table."""
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.linear(g.input("x", fixed), width, "W")
    transformed = g.spatial_transform(x, "z", transform)
    g.loss(g.norm(transformed, "read_divisor", gain=False), CROSS_ENTROPY)

    (stated,) = [s for s in derive_for(g, ADAM).stated if s.name == "attained divisors"]
    assert "z" in stated.statement

    from tensor_engine.claims import positivity
    for role in roles:
        monkeypatch.setitem(positivity.ATTAINS,
                            ("spatial_transform", "forward", "passthrough", 0, role), "exact")
    assert all(s.name != "attained divisors" for s in derive_for(g, ADAM).stated)


def test_a_constant_classification_does_not_attain_a_folded_symbolic_alternative(monkeypatch):
    """A constant term's exact entry attains the constant term only, not the input's term it shares a rule with."""
    g = Graph()
    x = g.input("x", g.dim("fixed"))
    z = g.spatial_transform(x, "z", ("pad", (1, 0), 2))
    op = z.producer

    from tensor_engine.claims.attainment import InitStructure, Symbolic, attains_table, forward_attained
    from tensor_engine.onset import zero_at_init
    from tensor_engine.claims import positivity
    monkeypatch.setitem(positivity.ATTAINS,
                        ("spatial_transform", "forward", "passthrough", 0, "1"), "exact")
    symbolic = Affine.var(Var("F", "x"))
    init = InitStructure(g, *zero_at_init(g))
    found = Symbolic().run(op, "forward", None, Assumptions(), None, (True,))
    assert forward_attained(op, Affine(ONE), {"x0": symbolic}, found, attains_table(), init)
    assert not forward_attained(op, symbolic, {"x0": symbolic}, found, attains_table(), init)


def test_passthrough_terms_of_different_roles_share_no_instance():
    """A padded transform returns its input and the pad constant in one slot, both passthrough: each is its own
    reading, so one's classification never covers the other's (`attainment.attained`)."""
    from tensor_engine.claims.attainment import PASSTHROUGH, Symbolic
    g = Graph()
    x = g.input("x", g.dim("fixed"))
    z = g.spatial_transform(x, "z", ("pad", (1, 0), 2))
    found = Symbolic().run(z.producer, "forward", None, Assumptions(), None, (True,))
    passthrough = {f.role: f.instances for f in found if f.factors == (PASSTHROUGH,)}
    assert set(passthrough) == {"x0", "1"}
    assert not passthrough["x0"] & passthrough["1"]


def test_missing_forward_positivity_classification_is_an_error(monkeypatch):
    g = Graph()
    x = g.input("x", g.dim("fixed"))
    transformed = g.spatial_transform(x, "z", ("pad", (1, 0), 2))
    g.loss(g.norm(transformed, "read_divisor", gain=False))

    from tensor_engine.claims import positivity
    for role in ("x0", "1"):
        monkeypatch.delitem(positivity.ATTAINS,
                            ("spatial_transform", "forward", "passthrough", 0, role))
    with pytest.raises(DerivationError, match=r"z: spatial_transform forward term F\[x\] has no positivity classification .*role='x0'"):
        derive_for(g, ADAM)


def test_an_extra_forward_role_entry_neither_attains_nor_hides_a_term(monkeypatch):
    """Roles come from the symbolic re-run, not from matching table entries: an entry for a role the rule never returns
    does not change the term's classification (and the staleness test rejects it)."""
    g = Graph()
    x = g.input("x", g.dim("fixed"))
    z = g.spatial_transform(x, "z", ("pad", (-1, 0), 0))

    from tensor_engine.claims import positivity
    from tensor_engine.claims.attainment import InitStructure, Symbolic, attains_table, forward_attained
    from tensor_engine.onset import zero_at_init
    monkeypatch.setitem(positivity.ATTAINS,
                        ("spatial_transform", "forward", "passthrough", 0, "factor+x0"), "exact")
    symbolic = Affine.var(Var("F", "x"))
    found = Symbolic().run(z.producer, "forward", None, Assumptions(), None, (True,))
    assert [f.role for f in found] == ["x0"]
    init = InitStructure(g, *zero_at_init(g))
    assert not forward_attained(z.producer, symbolic, {"x0": symbolic}, found, attains_table(), init)
    monkeypatch.setitem(positivity.ATTAINS, ("spatial_transform", "forward", "passthrough", 0, "x0"), "exact")
    assert forward_attained(z.producer, symbolic, {"x0": symbolic}, found, attains_table(), init)


def test_no_forward_role_is_listed_both_as_passthrough_and_under_a_claim():
    from tensor_engine.claims.attainment import attains_table
    roles: dict[tuple[str, str], set[str]] = {}
    for key in attains_table():
        if key[1] == "forward":
            roles.setdefault((key[0], key[4]), set()).add("passthrough" if key[2] == "passthrough" else "claim")
    mixed = sorted(role for role, sources in roles.items() if len(sources) > 1)
    assert not mixed, f"forward roles classified both as passthrough and by a claim: {mixed}"


def test_the_passthrough_check_fires_on_a_mixed_role(monkeypatch):
    from tensor_engine.claims import positivity
    monkeypatch.setitem(positivity.ATTAINS, ("relu_probe", "forward", "passthrough", 0, "x0"), "exact")
    monkeypatch.setitem(positivity.ATTAINS, ("relu_probe", "forward", "some_claim", 0, "x0"), "exact")
    with pytest.raises(AssertionError, match="relu_probe"):
        test_no_forward_role_is_listed_both_as_passthrough_and_under_a_claim()


def test_dividing_only_by_attained_forward_terms_is_not_stated(monkeypatch):
    g = Graph()
    x = g.input("x", g.dim("fixed"))
    g.loss(g.norm(g.norm(x, "n1", gain=True), "read_divisor"))
    derivation = derive_for(g, ADAM)
    assert all(s.name != "attained divisors" for s in derivation.stated)

    from tensor_engine.claims import positivity
    monkeypatch.setitem(positivity.ATTAINS,
                        ("norm", "forward", "rms_norm_output", 0, "sigma"), "upper_only: mutation")
    (stated,) = [s for s in derive_for(g, ADAM).stated if s.name == "attained divisors"]
    assert "n1" in stated.statement


@pytest.mark.parametrize("weight_scale", [-N, ONE], ids=["strictly_subleading", "tied"])
def test_lerp_upper_only_alternative_does_not_poison_an_attained_envelope(weight_scale):
    """A dormant or tied upper-only alternative does not make the selected lerp scale unattained."""
    g = Graph()
    x = g.input("x", g.dim("fixed"))
    small = g.scale(x, -N, "small")
    mixed = g.lerp(x, small, "mixed", "weight", dims=())
    g.loss(g.norm(mixed, "read_divisor", gain=False))

    derivation = derive_for(g, ADAM, init={"weight": weight_scale})
    assert derivation.forward["mixed"] == ONE
    assert all(s.name != "attained divisors" for s in derivation.stated)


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


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
@pytest.mark.parametrize("final_norm", [False, True], ids=["readout", "final_norm"])
def test_a_stack_after_a_readout_is_the_derivation_along_each_ray(optimizer, final_norm):
    """The two-width (and depth) rules restricted to each ray are the derivation along it: inits and steps on the width
    rays, and on depth rays the writer's step times its derived multiplier (the gauge between them is free)."""
    g = readout_into_stack(final_norm)
    d = _readout_stack_derivation(optimizer, final_norm)
    for ray in ({"outer": 1, "inner": 1}, {"outer": 2, "inner": 1}, {"outer": 1, "inner": 2}):
        rates = {axis: Fraction(rate) for axis, rate in ray.items()}
        along = derive_for(g.along(rates), optimizer)
        for name, r in d.params.items():
            for kind in ("sigma", "mu"):
                rule, projected = getattr(r, kind), getattr(along.params[name], kind)
                expected = None if projected is None else projected.get("t")
                assert (None if rule is None else rule.at(rates)) == expected, \
                    (ray, name, kind)
    for ray in ({"outer": 1, "depth": 1}, {"inner": 1, "depth": 1}, {"outer": 1, "inner": 1, "depth": 1}):
        rates = {axis: Fraction(rate) for axis, rate in ray.items()}
        along = derive_for(g.along(rates), optimizer)
        for name, r in d.params.items():         # each step times the multiplier it writes through, if any
            factor = d.factors["mid.res"].at(rates) if name == "mid.down" else 0
            along_factor = along.factors["mid.res"].get("t") if name == "mid.down" else 0
            assert r.mu.at(rates) + factor == along.params[name].mu.get("t") + along_factor, (ray, name)


@pytest.mark.parametrize("optimizer, step", [(ADAM, Fraction(-1)), (MUON, Fraction(-1, 2))], ids=["adam", "muon"])
def test_a_stack_without_a_norm_after_a_readout_derives(optimizer, step):
    """Grown starts add their trained-read variables mid-derivation: certificates of the earlier solves, with fewer
    variables, are not sampled against the later ones. The writer keeps its hidden-layer step (Adam 1/fan_in, Muon
    fan_in^-1/2) under the 1/L residual factor, zero init."""
    d = derive_for(readout_into_stack(norm=False), optimizer)
    assert d.unresolved == [] and d.assumptions.grown_starts == ("mid",)
    writer = d.params["mid.down"]
    assert writer.sigma is None and writer.mu == Mono.of(inner=step) and d.factors["mid.res"] == Mono.of(depth=-1)


def _stack_gate(graph, optimizer, base, base_depth=None):
    """Check each axis's forward and change at STACK_SIZES using one derivation at the measurement counts; the only
    rows without an exponent are the changes its first step's eps damping crosses (`validate.first_step_eps_crossed`)."""
    base_depth = base_depth or {}
    counted = validate.at_measurement(graph, base, base_depth, batch=validate.BATCH, seq=validate.SEQ)
    d = derive_for(counted, optimizer, init_independent_of=("depth",))
    ratios = (1, 2, 4, 8)

    def gate(axis, deviations=()):
        checks = validate.conformance(graph, optimizer, axis, ratios=ratios, base=base, base_depth=base_depth,
                                      seeds=STACK_SEEDS, derivation=d)
        checks = validate.expect([c for c in checks if c.quantity in ("delta", "forward")], deviations, axis)
        changes = {(c.quantity, c.name) for c in checks if c.quantity == "delta"}
        assert {(c.quantity, c.name) for c in checks if c.undetermined is not None} == \
            validate.first_step_eps_crossed(d, optimizer, axis, ratios).keys() & changes
        assert validate.off([c for c in checks if c.undetermined is None], STACK_SIZES) == []
        return checks

    gate.derivation = d
    return gate


# how far the stacks' open crossovers may move the changes they move (names -> cap): master's bands, measured, not
# derived (tests/known_misses.py)
CROSSOVER_CAPS = listed("piecewise crossover caps")


def _rise(names, why):
    """The per-step changes of ``names`` rise above the engine's, by at most their cap (a lower-side deviation)."""
    return tuple(validate.Deviation("delta", name, LOWER, why, cap=CROSSOVER_CAPS[names]) for name in names)


TRANSFORMER = {"vocab": 16, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 32}


@pytest.mark.slow
def test_a_transformer_whose_ffn_grows_on_its_own_axis_solves_its_mlp_inits_jointly():
    """d_ff on its own axis ``ffn``: W_up and W_down are crossed fans, their inits the joint min(fan_in^-1/2,
    fan_out^1/2 / fan_in). Executed (Adam): along ``ffn`` every forward and change conforms; along width the crossed
    projections' forwards conform but their changes fall (slopes -0.4 to -0.55 at widths 32-256), as HDiT's merge
    does (its open crossover, docs/todo.md); the derivation marks some of those changes upper bounds itself (they rest on
    upper_only terms), and only the others are declared."""
    d = derive_for(transformer(n_layers=1, ff_axis=True), ADAM)
    assert d.params["W_up0"].sigma == Mono.min(Mono.of(width=-1, ffn="1/2"), Mono.of(width="-1/2"))
    assert d.params["W_down0"].sigma == Mono.min(Mono.of(width="1/2", ffn=-1), Mono.of(ffn="-1/2"))
    assert {"sigma[W_up0]", "sigma[W_down0]"} <= set(d.coupled) and d.unresolved == []
    gate = _stack_gate(transformer(n_layers=1, ff_axis=True), ADAM, TRANSFORMER)
    names = ("W_up0", "act0", "W_down0")
    marked = {name for (quantity, name), bound in bounds(gate.derivation, gate.derivation, "width", None).items()
              if quantity == "delta" and bound.side == UPPER}
    crossed = tuple(validate.Deviation("delta", name, UPPER, "the crossed projections' changes fall below the "
                                       "engine's (an open crossover, docs/todo.md)", cap=CROSSOVER_CAPS[names])
                    for name in names if name not in marked)
    assert crossed
    gate("ffn")
    assert validate.stale([gate("width", deviations=crossed)], crossed, STACK_SIZES) == []


TWO_STAGE = {"a": 32, "b": 32, "fa": 64, "fb": 64, "in": 8, "out": 8}


@pytest.mark.slow
def test_a_two_stage_stack_reads_its_second_stream_at_its_starts_change():
    """Stage b's stream starts at the merge projection, whose init vanishes along ``outer``: its zero-init writer is
    bounded at the start's change, so its lr carries no outer factor. Executed (Adam): the merge, the writer and the
    stream conform along both widths; along ``outer`` the readers of stage b through its norm rise (slopes ~ +0.4,
    below Theta(1) while the start's init still weighs at these widths)."""
    d = derive_for(two_stage_stack(), ADAM)
    assert d.assumptions.grown_starts == ("b",) and d.unresolved == []
    assert d.params["b.down"].mu == Mono.of(inner=-1) and d.factors["b.res"] == Mono.of(depth_b=-1)
    gate = _stack_gate(two_stage_stack(), ADAM, TWO_STAGE, {"a": 2, "b": 2})
    gate("inner")
    rise = _rise(("b.norm", "b.up", "gelu(b.up)", "b.final", "head"), "the start's init still weighs at these widths")
    outer = gate("outer", deviations=rise)
    assert validate.stale([outer], rise, STACK_SIZES) == []


READOUT_STACK = {"a": 32, "b": 32, "f": 64, "in": 8, "out": 8}
READOUT_RISE = _rise(("mid.norm", "mid.up", "gelu(mid.up)", "final", "W_out"),
                    "the start's init still weighs at these widths")


@pytest.mark.slow
def test_the_trained_stream_reading_conforms():
    """readout_into_stack with a final norm, Adam and Muon: merge, the zero-init writer and the stream conform along
    both widths; the readers of the stream through a norm rise along ``outer`` under each (as in the two-stage
    stack)."""
    graph = readout_into_stack(final_norm=True)
    for optimizer in (ADAM, MUON):
        gate = _stack_gate(graph, optimizer, READOUT_STACK, {"mid": 2})
        gate("inner")
        outer = gate("outer", deviations=READOUT_RISE)
        assert validate.stale([outer], READOUT_RISE, STACK_SIZES) == [], optimizer.name


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=["adam", "muon"])
def test_the_crossed_init_conforms(optimizer):
    """hourglass's merge and split inits, solved jointly: every forward and change conforms along both widths."""
    gate = _stack_gate(hourglass(), optimizer, {"a": 32, "b": 32, "in": 8, "out": 8})
    for axis in ("outer", "inner"):
        gate(axis)


def _crossing_pair(x: str, y: str, z: str):
    """Two envelopes over the axes ``x``, ``y``, ``z`` whose sum takes a normal-form search."""
    def m(**powers):
        return Mono.from_dict({{"x": x, "y": y, "z": z}[a]: p for a, p in powers.items()})
    return (mono_max([mono_min([m(x=1), m(y=2)]), mono_min([m(z=1), m(x=-1, y=3)])]),
            mono_max([mono_min([m(y=1), m(z=2)]), mono_min([m(x=2), m(z=-1, y=1)])]))


def test_a_search_budget_charges_a_cached_search_as_its_computation():
    """`exponents.search_budget` counts a normal-form search's steps whether it is computed or read from a cache: a sum
    is refused under a budget one step short of its computation's both fresh (on axes no other test uses) and cached,
    and passes at it."""
    from tensor_engine import exponents
    from tensor_engine.errors import SearchExhausted
    a, b = _crossing_pair("bx", "by", "bz")
    start = exponents._steps()
    expected = a + b
    steps = exponents._steps() - start
    assert steps > 0
    fresh = _crossing_pair("cx", "cy", "cz")
    for pair in (fresh, (a, b)):
        with pytest.raises(SearchExhausted), exponents.search_budget(steps - 1):
            pair[0] + pair[1]
    with exponents.search_budget(steps):
        assert a + b == expected
