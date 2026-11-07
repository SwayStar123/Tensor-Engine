"""Gaussian second moments of the activations whose lower moments the AbsInt init witnesses prove (gelu_tanh,
hardswish, relu6, sin; `formal/TensorEngine/AbsInt/Kinds/ActMore.lean`), as claims ATTAINS cites: one Lean source per
activation fact. Each is two-sided for z ~ N(0, v) and about the executed op.

Lean: statements generated into `formal/TensorEngine/Generated/ActMoments.lean`; proofs in
`formal/TensorEngine/Proofs/ActMoments.lean` (from ActMore's `gauss_pair_sq`, `gauss_relu6_quad`, `gauss_sin_sq`)."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ActMoments"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real", "TensorEngine.Ops.ElementwiseVjp",
                                 "TensorEngine.OpsReal.Elementwise")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_PAIR = ("for z ~ N(0, v): phi(z) = z s(z) with s(z) + s(-z) = 1 and s in [0, 1], so z^2 / 2 <= phi(z)^2 + phi(-z)^2 "
         "<= z^2 and, z being symmetric, v / 4 <= E[phi(z)^2] <= v / 2 at every v. The forward rule's [x] is attained "
         "(constant 1/4) on a Gaussian input.")

ACT_GELU_TANH_LOWER = Claim(
    name="act_gelu_tanh_lower",
    used_by="ATTAINS (act forward, gelu_tanh: the passed-through [x] is attained)",
    statement="The tanh GELU as executed (`Ops.geluTanh`, s = (1 + tanh(beta (z + kappa z^3))) / 2) " + _PAIR,
    terms=(),
    lean_identity="""
∀ v : NNReal, (v : ℝ) / 4 ≤ ∫ z, Ops.geluTanh z ^ 2 ∂(gaussianReal 0 v) ∧
  ∫ z, Ops.geluTanh z ^ 2 ∂(gaussianReal 0 v) ≤ (v : ℝ) / 2
""",
)

ACT_HARDSWISH_LOWER = Claim(
    name="act_hardswish_lower",
    used_by="ATTAINS (act forward, hardswish: act_bounded_forward's [x] is attained)",
    statement="Hardswish as executed (`Ops.hardSwish` = z hardsigmoid(z), s = `Ops.hardSigmoid`) " + _PAIR,
    terms=(),
    lean_identity="""
∀ v : NNReal, (v : ℝ) / 4 ≤ ∫ z, Ops.hardSwish z ^ 2 ∂(gaussianReal 0 v) ∧
  ∫ z, Ops.hardSwish z ^ 2 ∂(gaussianReal 0 v) ≤ (v : ℝ) / 2
""",
)

ACT_RELU6_LOWER = Claim(
    name="act_relu6_lower",
    used_by="ATTAINS (act forward, relu6: act_bounded_forward's [x] is attained)",
    statement=("ReLU6 as executed (`Ops.relu6` = min(max(z, 0), 6)) for z ~ N(0, v): l v / 2 <= E[relu6(z)^2] + l^2 "
               "v^2 / 48 for l in [0, 1] (relu6 >= relu minus a quartic correction; E relu^2 = v / 2, E z^4 = 3 v^2), so "
               "min(v / 4, 3) <= E[relu6(z)^2] <= v / 2 (l = 1 for v <= 12, l = 12 / v above). The forward rule's [x] "
               "is attained for an O(1) input (v <= 12: constant 1/4); a large input saturates at 6."),
    terms=(),
    lean_identity="""
∀ v : NNReal, min ((v : ℝ) / 4) 3 ≤ ∫ z, Ops.relu6 z ^ 2 ∂(gaussianReal 0 v) ∧
  ∫ z, Ops.relu6 z ^ 2 ∂(gaussianReal 0 v) ≤ (v : ℝ) / 2
""",
)

ACT_SIN_MOMENT = Claim(
    name="act_sin_moment",
    used_by="ATTAINS (act forward, sin: the passed-through [x] is attained)",
    statement=("sin as executed (`Ops.Scalar.sin`) for z ~ N(0, v): E[sin(z)^2] = (1 - e^(-2v)) / 2 exactly (E cos 2z "
               "= e^(-2v), the Gaussian characteristic function), so v / (1 + 2v) <= E[sin(z)^2] <= v at every v "
               "(e^(2v) >= 1 + 2v and e^(-2v) >= 1 - 2v). The forward rule's [x] is attained at an O(1) or shrinking "
               "input (v <= 1: constant 1/3); a large input saturates at 1/2."),
    terms=(),
    lean_identity="""
∀ v : NNReal, ∫ z, Ops.Scalar.sin z ^ 2 ∂(gaussianReal 0 v) = (1 - Real.exp (-2 * (v : ℝ))) / 2 ∧
  (v : ℝ) / (1 + 2 * v) ≤ ∫ z, Ops.Scalar.sin z ^ 2 ∂(gaussianReal 0 v) ∧
  ∫ z, Ops.Scalar.sin z ^ 2 ∂(gaussianReal 0 v) ≤ v
""",
)

CLAIMS: tuple[Claim, ...] = (ACT_GELU_TANH_LOWER, ACT_HARDSWISH_LOWER, ACT_RELU6_LOWER, ACT_SIN_MOMENT)
EXTRA_THEOREMS: tuple[str, ...] = ()

__all__ = claim_exports(globals())
