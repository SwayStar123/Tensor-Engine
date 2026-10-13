"""Piecewise-monomial scales (`exponents.Envelope`): sums, ratios and saturations whose dominant term depends on the
scaling ray, the LP's reading of negative dependencies (`solve._LPContext.sound`) and the degenerate-read report.

* the algebra: every operation is exact on every ray (checked against a direct evaluation of the expression tree on
  random rays), comparisons are exact (a `witness` ray where they fail), and a scale that is one monomial on every ray
  is that `Mono`;
* the two counterexamples of the monomial engine: normalised routing over scores width^-1 + depth^-1 under a bias
  update width^-1 depth^-1 changes by min(width^-1, depth^-1), and a norm over an input of scale width^-1 whose bias
  (init width^-1) moves by depth^-1 changes by min(1, width / depth); a trained norm gain keeps a Theta(1) change;
* the LP: a forward scale read negatively takes the previous solve's exact scale (never the free upper bound), and a
  change read negatively is an error;
* degenerate reads: an op with a Theta(1) input scale of its own (`rules._bounded`) reading a tensor whose trained
  scale vanishes on some ray is reported in `Derivation.issues`, also when it vanishes only inside the cone; Theta(1)
  inputs, inputs that grow to Theta(1) in training and scale-free ops are not.
"""
from __future__ import annotations

import random
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for
from tensor_engine.exponents import ONE, Affine, Envelope, Var, mono_max, mono_min, witness
from tensor_engine.errors import DerivationError
from tensor_engine.rules import ParamScales
from tensor_engine.solve import _LPContext, evaluate
from tensor_engine.assumptions import Assumptions

N, L = Mono.of(width=1), Mono.of(depth=1)
AXES = ("width", "depth", "batch")


# ----- the algebra ---------------------------------------------------------------------------------------------------

def _tree(rng, depth):
    """A random expression over monomials: (symbolic scale, its exponent as a function of the ray)."""
    if depth == 0 or rng.random() < 0.25:
        m = Mono.from_dict({a: Fraction(rng.randint(-3, 3), rng.choice((1, 2))) for a in AXES})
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
def test_every_operation_is_exact_on_every_ray(seed):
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
    assert mono_max([mono_min([N, L]), L - N + N]) == L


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


def test_a_saturation_in_the_lp_takes_x_only_where_it_is_the_min():
    gain, change = Affine.var(Var("sigma", "g")), Affine.var(Var("Dshared", "x"))
    x = Affine.var(Var("F", "x"))
    at_unit = _LPContext(Assumptions(), {"x": ONE})
    assert at_unit.saturate(gain + change - x, gain) == gain + change - x
    vanishing = _LPContext(Assumptions(), {"x": -N})
    assert vanishing.saturate(gain + change - x, gain) == gain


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
    The router's input is small at init but moves by Theta(1) per step: not linearised in training."""
    d = derive_for(_routed_block(-N), ADAM)
    assert (d.params["W_router"].sigma, d.params["W_router"].mu) == (-N, -N)
    assert d.delta["routed"] == ONE
    assert d.forward["W_router"] == N * Fraction(-1, 2) and d.trained("W_router") == ONE and d.degenerate() == {}
    assert d.issues == []


# ----- degenerate reads ----------------------------------------------------------------------------------------------

def _act_on(fn: str, scale: Mono | None, interior: bool = False) -> Graph:
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.linear(g.input("x", fixed), width, "W_in")
    small = g.add(g.scale(x, -N, "w"), g.scale(x, -L, "l"), "small") if interior else g.scale(x, scale, "small")
    g.loss(g.linear(g.act(small, fn, "act"), fixed, "W_out"))
    return g


def _degenerate(d) -> list[str]:
    return [issue for issue in d.issues if issue.startswith("degenerate:")]


def test_a_linearised_gelu_is_reported():
    """A fixed width^-1 scale before a GELU (unfused, so no weight can absorb it): the GELU is read in its linear
    regime on every width ray."""
    d = derive_for(_act_on("gelu", -N), ADAM)
    assert _degenerate(d) == ["degenerate: small vanishes in training along width (init scale or change n^-1), but the "
                              "op reading it has a Theta(1) input scale of its own: it stays in its linear regime"]


def test_a_gelu_input_vanishing_only_inside_the_cone_is_reported():
    """width^-1 + depth^-1 is Theta(1) on each axis alone: the per-axis check passed it."""
    g = _act_on("gelu", None, interior=True)
    scales = {"W_in": ParamScales(ONE, ONE), "W_out": ParamScales(-N, -N)}
    assert _degenerate(evaluate(g, scales)) == [
        "degenerate: small vanishes in training on the ray depth=1, width=1 (init scale or change max(n^-1, L^-1)), "
        "but the op reading it has a Theta(1) input scale of its own: it stays in its linear regime"]


@pytest.mark.parametrize("fn, scale", [("gelu", None), ("gelu", ONE), ("relu", -N)])
def test_theta_1_inputs_and_scale_free_ops_are_not_reported(fn, scale):
    """A derived (free) multiplier or a fixed Theta(1) scale keeps the GELU's input Theta(1); a ReLU has no input scale
    of its own (relu(c x) = c relu(x)), so a vanishing input does not linearise it."""
    d = derive_for(_act_on(fn, scale), ADAM)
    assert _degenerate(d) == [] and d.degenerate() == {}
