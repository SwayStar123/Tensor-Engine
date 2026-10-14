"""Degenerate reads (`Derivation.regimes`): an op reading an input against an O(1) scale of its own (`rules._regime`: a
bounded activation's knee, a softmax's temperature, a norm's eps) is linear in training where that input's trained scale
(init scale or change per step) vanishes. Each such read is reported with a ray where it vanishes, as an issue naming
the op; inputs Theta(1) in training (also ones that vanish only at init) and scale-free ops (relu) are not reported.
"""
from __future__ import annotations

from fractions import Fraction

import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for
from tensor_engine.exponents import ONE
from tensor_engine.rules import ParamScales
from tensor_engine.solve import evaluate

N, L = Mono.of(width=1), Mono.of(depth=1)


def _act_on(fn: str, scale: Mono | None, interior: bool = False) -> Graph:
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.linear(g.input("x", fixed), width, "W_in")
    small = g.add(g.scale(x, -N, "w"), g.scale(x, -L, "l"), "small") if interior else g.scale(x, scale, "small")
    g.loss(g.linear(g.act(small, fn, "act"), fixed, "W_out"))
    return g


def _norm_on(scale: Mono | None) -> Graph:
    """A norm over a width-sized input, behind a fixed (unfused) ``scale`` if given."""
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.linear(g.input("x", fixed), width, "W_in")
    g.loss(g.linear(g.norm(x if scale is None else g.scale(x, scale, "small"), "ln"), fixed, "W_out"))
    return g


def _degenerate(d) -> list[str]:
    return [issue for issue in d.issues if issue.startswith("degenerate:")]


def _rays(d) -> dict[tuple[str, str], dict | None]:
    return {(r.op, r.tensor): ray for r, ray in d.regimes().items()}


def test_a_linearised_gelu_is_reported():
    """A fixed width^-1 scale before a GELU (unfused, so no weight can absorb it): the GELU is read in its linear
    regime on every width ray."""
    d = derive_for(_act_on("gelu", -N), ADAM)
    assert _rays(d) == {("act", "small"): {"width": 1}}
    assert _degenerate(d) == ["degenerate: act act reads its input small in its linear regime on the ray width=1: its "
                              "trained scale (init scale or change) n^-1 vanishes there, below the op's own O(1) scale"]
    assert d.unmet()["nondegenerate"] == {"small": -N}


def test_a_gelu_input_vanishing_only_inside_the_cone_is_reported():
    """width^-1 + depth^-1 is Theta(1) on each axis alone: the per-axis check passed it."""
    g = _act_on("gelu", None, interior=True)
    d = evaluate(g, {"W_in": ParamScales(ONE, ONE), "W_out": ParamScales(-N, -N)})
    assert _rays(d) == {("act", "small"): {"depth": Fraction(1, 2), "width": Fraction(1, 2)}}
    assert _degenerate(d) == [
        "degenerate: act act reads its input small in its linear regime on the ray depth=1, width=1: its trained scale "
        "(init scale or change) max(L^-1, n^-1) vanishes there, below the op's own O(1) scale"]


@pytest.mark.parametrize("fn, scale", [("gelu", None), ("gelu", ONE), ("relu", -N)])
def test_theta_1_inputs_and_scale_free_ops_are_not_reported(fn, scale):
    """A derived (free) multiplier or a fixed Theta(1) scale keeps the GELU's input Theta(1); a ReLU has no input scale
    of its own (relu(c x) = c relu(x)), so a vanishing input does not linearise it and it is not a read."""
    d = derive_for(_act_on(fn, scale), ADAM)
    assert _rays(d) == ({} if fn == "relu" else {("act", "small"): None})
    assert _degenerate(d) == [] and d.degenerate() == {}


def test_a_norm_over_a_vanishing_input_is_reported():
    """x / sqrt(ms(x) + eps) with ms(x) ~ width^-2: eps dominates, the norm is the linear map x / sqrt(eps). It is
    scale-free above its eps (no upper bound), so only this side is a requirement."""
    d = derive_for(_norm_on(-N), ADAM)
    (read,) = d.reads
    assert (read.kind, read.op, read.tensor, read.what, read.saturates) == ("norm", "ln", "small", "input", False)
    assert _rays(d) == {("ln", "small"): {"width": 1}}
    assert _degenerate(d) == ["degenerate: norm ln reads its input small in its linear regime on the ray width=1: its "
                              "trained scale (init scale or change) n^-1 vanishes there, below the op's own O(1) scale"]
    assert d.unmet()["nondegenerate"] == {"small": -N}


def test_a_norm_input_theta_1_in_training_is_not_reported():
    """Derived, the norm's input is Theta(1); evaluated with an input that vanishes at init but moves by Theta(1) per
    step, it is Theta(1) in training (as attention's merged values at init along seq, `attention_block("norm")`)."""
    assert _rays(derive_for(_norm_on(None), ADAM)) == {("ln", "W_in"): None}
    late = evaluate(_norm_on(None), {"W_in": ParamScales(-N, ONE), "ln": ParamScales(ONE, ONE),
                                     "W_out": ParamScales(-N, -N)})
    assert late.forward["W_in"] == -N and late.trained("W_in") == ONE
    assert _rays(late) == {("ln", "W_in"): None} and _degenerate(late) == []


def test_only_saturating_reads_are_enforced():
    """The LP enforces the lower bound for a saturating read (a GELU's input) and only reports a scale-free one (a
    norm's: enforcing it turns a certified gauge into a trade-off, todo P0.10.1 nondegeneracy (d))."""
    def whys(g):
        return [x.why for x in derive_for(g, ADAM).desiderata if x.family == "nondegenerate"]
    assert whys(_act_on("gelu", None)) == ["small is Theta(1) in training (read by act)"]
    assert whys(_norm_on(None)) == []
