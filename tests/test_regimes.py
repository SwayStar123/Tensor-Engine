"""Degenerate reads (`Derivation.regimes`): an op reading an input against an O(1) scale of its own (`rules._regime`: a
bounded activation's knee, a softmax's temperature, a norm's eps) is linear in training where the read (the input's
trained scale, init or change per step, times the op's gain) vanishes. Each such read is reported with a ray where it
vanishes, as an issue naming the op; reads Theta(1) in training (also ones vanishing only at init) and scale-free ops
(relu) are not reported. Only saturating reads through attained claims are enforced (`Read.enforced`).
"""
from __future__ import annotations

from fractions import Fraction

import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for
from tensor_engine.exponents import ONE
from tensor_engine.primitives import PRIMITIVES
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


def _norm_on(scale: Mono | None, kind: str = "rms") -> Graph:
    """A norm over a width-sized input, behind a fixed (unfused) ``scale`` if given."""
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.linear(g.input("x", fixed), width, "W_in")
    g.loss(g.linear(g.norm(x if scale is None else g.scale(x, scale, "small"), "ln", kind=kind), fixed, "W_out"))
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
    assert _degenerate(d) == ["degenerate: act act reads its input small below its own O(1) scale on the ray width=1: "
                              "the read (trained: init scale or change) n^-1 vanishes there"]
    assert d.unmet()["nondegenerate"] == {"small": -N}


def test_a_gelu_input_vanishing_only_inside_the_cone_is_reported():
    """width^-1 + depth^-1 is Theta(1) on each axis alone: the per-axis check passed it."""
    g = _act_on("gelu", None, interior=True)
    d = evaluate(g, {"W_in": ParamScales(ONE, ONE), "W_out": ParamScales(-N, -N)})
    assert _rays(d) == {("act", "small"): {"depth": Fraction(1, 2), "width": Fraction(1, 2)}}
    assert _degenerate(d) == [
        "degenerate: act act reads its input small below its own O(1) scale on the ray depth=1, width=1: the read "
        "(trained: init scale or change) max(L^-1, n^-1) vanishes there"]


@pytest.mark.parametrize("fn, scale", [("gelu", None), ("gelu", ONE), ("relu", -N)])
def test_theta_1_inputs_and_scale_free_ops_are_not_reported(fn, scale):
    """A derived (free) multiplier or a fixed Theta(1) scale keeps the GELU's input Theta(1); a ReLU has no input scale
    of its own (relu(c x) = c relu(x)), so a vanishing input does not linearise it and it is not a read."""
    d = derive_for(_act_on(fn, scale), ADAM)
    assert _rays(d) == ({} if fn == "relu" else {("act", "small"): None})
    assert _degenerate(d) == [] and d.degenerate() == {}


def test_a_saturating_read_keeps_its_upper_bound():
    d = evaluate(_act_on("gelu", ONE), {"W_in": ParamScales(N, N), "W_out": ParamScales(-N, -N)})
    assert "violated: input of act act must be O(1) (scale n)" in d.issues


def test_a_norm_over_a_vanishing_input_is_reported_not_enforced():
    """x / sqrt(ms(x) + eps) with ms(x) ~ width^-2: eps dominates, the norm is the linear map x / sqrt(eps). It is
    scale-free above its eps (no upper bound). Reported, not a desideratum (todo P0.10.1 nondegeneracy (b))."""
    d = derive_for(_norm_on(-N), ADAM)
    (read,) = d.reads
    assert (read.kind, read.op, read.tensor, read.what, read.saturates, read.enforced) == (
        "norm", "ln", "small", "input", False, False)
    assert _rays(d) == {("ln", "small"): {"width": 1}}
    assert _degenerate(d) == ["degenerate: norm ln reads its input small below its own O(1) scale on the ray width=1: "
                              "the read (trained: init scale or change) n^-1 vanishes there"]
    assert "nondegenerate" not in d.unmet()


@pytest.mark.parametrize("scale, ray", [(-N / 2, None), (-N, {"width": 1})])
def test_an_l2_norm_reads_the_length(scale, ray):
    """x / sqrt(n ms(x) + eps): unit-length vectors (entries width^-1/2) are not eps-dominated; entries width^-1 are."""
    assert _rays(derive_for(_norm_on(scale, kind="l2"), ADAM)) == {("ln", "small"): ray}


def test_a_norm_input_theta_1_in_training_is_not_reported():
    """Derived, the norm's input is Theta(1); evaluated with an input that vanishes at init but moves by Theta(1) per
    step, it is Theta(1) in training (as attention's merged values at init along seq, `attention_block("norm")`)."""
    assert _rays(derive_for(_norm_on(None), ADAM)) == {("ln", "W_in"): None}
    late = evaluate(_norm_on(None), {"W_in": ParamScales(-N, ONE), "ln": ParamScales(ONE, ONE),
                                     "W_out": ParamScales(-N, -N)})
    assert late.forward["W_in"] == -N and late.trained("W_in") == ONE
    assert _rays(late) == {("ln", "W_in"): None} and _degenerate(late) == []


def test_only_enforced_reads_are_desiderata():
    """The LP enforces the lower bound of a saturating read (a GELU's input) and only reports a scale-free one."""
    def whys(g):
        return [x.why for x in derive_for(g, ADAM).desiderata if x.family == "nondegenerate"]
    assert whys(_act_on("gelu", None)) == ["small is Theta(1) in training (read by act)"]
    assert whys(_norm_on(None)) == []


@pytest.mark.parametrize("kind, what, attained", [
    ("pool", "logits", True), ("sink_softmax", "input", True), ("delta_rule", "decay", True),
    ("sinkhorn", "input", False)])
def test_every_saturating_primitive_declares_its_read(kind, what, attained):
    """On each primitive's own conformance graph. Sinkhorn's backward claim is not attained for copied streams: its
    read is reported, not enforced."""
    d = derive_for(PRIMITIVES[kind].conformance_case().graph(), ADAM)
    assert {(r.what, r.saturates, r.attained, r.enforced) for r in d.reads if r.kind == kind} == {
        (what, True, attained, attained)}


def test_a_read_of_anything_but_an_input_scale_is_an_error(monkeypatch):
    """A rule declaring a read of a derived expression would lose it silently (no report, no desideratum)."""
    from tensor_engine import rules
    from tensor_engine.errors import DerivationError
    from tensor_engine.primitives.act import Act
    forward = Act.forward

    def shifted(self, op, xs, p, ctx):
        rules._regime(ctx, op, xs[0] + ONE, "input")
        return forward(self, op, xs, p, ctx)
    monkeypatch.setattr(Act, "forward", shifted)
    with pytest.raises(DerivationError, match="not an input's scale"):
        derive_for(_act_on("gelu", ONE), ADAM)
