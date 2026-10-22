"""Taylor hypotheses for shifts through the executed smooth activations."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .coefficients import ACTIVATION_DERIVATIVE_SUPS
from .core import Claim, claim_exports

AREA = "ShiftExp"
LEAN_IMPORTS = ("Mathlib.Probability.Distributions.Gaussian.Real", "Mathlib.Basic.Real.Sign", "TensorEngine.Proofs.Coefficients")


@dataclass(frozen=True)
class BoundExpression:
    """A small expression tree shared by a Lean bound and its certificate."""

    op: str
    args: tuple[BoundExpression | str | Fraction, ...]

    def lean(self, variables: dict[str, str]) -> str:
        if self.op == "var":
            return variables[self.args[0]]
        if self.op == "lit":
            value = self.args[0]
            return str(value.numerator) if value.denominator == 1 else f"({value.numerator} / {value.denominator} : ℝ)"
        symbol = {"sub": "-", "mul": "*", "div": "/"}[self.op]
        return f"({f' {symbol} '.join(arg.lean(variables) for arg in self.args)})"


def _var(name: str) -> BoundExpression:
    return BoundExpression("var", (name,))


def _lit(value) -> BoundExpression:
    return BoundExpression("lit", (Fraction(value),))


def _mul(*args: BoundExpression) -> BoundExpression:
    return BoundExpression("mul", args)


def _sub(left: BoundExpression, right: BoundExpression) -> BoundExpression:
    return BoundExpression("sub", (left, right))


def _div(left: BoundExpression, right: BoundExpression) -> BoundExpression:
    return BoundExpression("div", (left, right))


SGD_CERTIFICATE_BOUND = _sub(_var("one"), _mul(_var("S2"), _var("gaussian_abs"), _var("shift")))
ADAM_FACTOR_BOUND = _sub(
    _div(_var("moment"), _var("B")), _div(_mul(_var("S2"), _var("shift")), _lit(2)))
ADAM_CERTIFICATE_BOUND = _sub(_mul(_var("gradient_abs"), ADAM_FACTOR_BOUND), _var("eps"))


@dataclass(frozen=True)
class CertificateShiftBound:
    """Claim data used to instantiate a shift-expectation bound in a certificate."""

    family: str
    derivative_moment: str
    derivative_sup: Fraction
    derivative_lipschitz: Fraction
    expression: BoundExpression


CERTIFICATE_SHIFT_BOUNDS = {
    fn: CertificateShiftBound(family, f"{fn}_d", ACTIVATION_DERIVATIVE_SUPS.value(f"{fn}_sup1"),
                              ACTIVATION_DERIVATIVE_SUPS.value(f"{fn}_sup2"),
                              SGD_CERTIFICATE_BOUND if family == "smooth_sgd" else ADAM_CERTIFICATE_BOUND)
    for fn, family in (("tanh", "monotone_adam"), ("sigmoid", "monotone_adam"),
                       ("silu", "smooth_sgd"), ("gelu", "smooth_adam"))
}

SHIFT_ACTIVATION_LIPSCHITZ = Claim(
    name="shift_activation_lipschitz",
    used_by="coefficient certificates: the executed activation satisfies the hypotheses of smooth_shift_lower",
    statement="Derivative identities and Lipschitz bounds for the four executed smooth activations.",
    terms=(),
    lean_identity="""
((∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.tanhAct y) (Ops.tanhVjp 1 x) x) ∧
  (∀ x y : ℝ, |Ops.tanhVjp 1 x - Ops.tanhVjp 1 y| ≤ (4 / 5 : ℝ) * |x - y|)) ∧
((∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.sigmoid y) (Ops.sigmoidVjp 1 x) x) ∧
  (∀ x y : ℝ, |Ops.sigmoidVjp 1 x - Ops.sigmoidVjp 1 y| ≤ (1 / 10 : ℝ) * |x - y|)) ∧
((∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.silu y) (Ops.siluVjp 1 x) x) ∧
  (∀ x y : ℝ, |Ops.siluVjp 1 x - Ops.siluVjp 1 y| ≤ (1 / 2 : ℝ) * |x - y|)) ∧
((∀ x : ℝ, HasDerivAt (fun y : ℝ => Ops.gelu y) (Ops.geluVjp 1 x) x) ∧
  (∀ x y : ℝ, |Ops.geluVjp 1 x - Ops.geluVjp 1 y| ≤ (4 / 5 : ℝ) * |x - y|))
""",
)

SHIFT_GAUSSIAN_MOMENTS = Claim(
    name="shift_gaussian_moments",
    used_by="smooth-shift expectation bounds: the quadratic and absolute cubic gradient moments",
    statement="Exact second and absolute-third moments of a nondegenerate centred Gaussian.",
    terms=(),
    lean_identity="""
∀ τ : NNReal, τ ≠ 0 →
  (∫ u, u ^ 2 ∂(ProbabilityTheory.gaussianReal 0 (τ ^ 2))) = (τ : ℝ) ^ 2 ∧
  (∫ u, |u| ^ 3 ∂(ProbabilityTheory.gaussianReal 0 (τ ^ 2))) =
    2 * Real.sqrt (2 / Real.pi) * (τ : ℝ) ^ 3
""",
)

SHIFT_SGD_EXPECTATION = Claim(
    name="shift_sgd_expectation",
    used_by="smooth-shift SGD coefficient certificates",
    statement="Product-Gaussian SGD Taylor lower bound for a bounded Lipschitz derivative.",
    terms=(),
    lean_identity=f"""
∀ (F F' : ℝ → ℝ) (S2 B c : ℝ),
  (∀ x, HasDerivAt F (F' x) x) →
  (∀ x y, |F' x - F' y| ≤ S2 * |x - y|) →
  Measurable F' → (∀ x, |F' x| ≤ B) → 0 ≤ c →
  ∀ (v τ : NNReal), τ ≠ 0 →
    c * (τ : ℝ) ^ 2 * (∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v)) *
        {SGD_CERTIFICATE_BOUND.lean({"one": "1", "S2": "S2", "gaussian_abs": "Real.sqrt (2 / Real.pi)", "shift": "c * τ"})} ≤
      -(∫ z : ℝ × ℝ, z.2 * (F (z.1 - c * F' z.1 * z.2) - F z.1)
        ∂((ProbabilityTheory.gaussianReal 0 v).prod
          (ProbabilityTheory.gaussianReal 0 (τ ^ 2))))
""",
)

SHIFT_ADAM_EXPECTATION = Claim(
    name="shift_adam_expectation",
    used_by="smooth-shift Adam coefficient certificates",
    statement="Product-Gaussian Adam Taylor lower bound for a bounded Lipschitz derivative.",
    terms=(),
    lean_identity=f"""
∀ (F F' : ℝ → ℝ) (S2 B k η ε : ℝ),
  (∀ x, HasDerivAt F (F' x) x) →
  (∀ x y, |F' x - F' y| ≤ S2 * |x - y|) →
  Measurable F' → (∀ x, |F' x| ≤ B) → 0 < B →
  0 ≤ k → 0 ≤ η → 0 ≤ ε →
  ∀ (v τ : NNReal), τ ≠ 0 →
    η * {ADAM_CERTIFICATE_BOUND.lean({"gradient_abs": "k * (Real.sqrt (2 / Real.pi) * τ)", "moment": "(∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v))", "B": "B", "S2": "S2", "shift": "k * η", "eps": "ε"})} ≤
      -(∫ z : ℝ × ℝ, z.2 *
        (F (z.1 - k * η * ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) - F z.1)
        ∂((ProbabilityTheory.gaussianReal 0 v).prod
          (ProbabilityTheory.gaussianReal 0 (τ ^ 2))))
""",
)

SHIFT_MONOTONE_POINTWISE = Claim(
    name="shift_monotone_pointwise",
    used_by="monotone-shift Adam coefficient certificates: pointwise shift bound",
    statement="Pointwise lower bound for a sign-directed shift of a monotone smooth function.",
    terms=(),
    lean_identity="""
∀ (F F' : ℝ → ℝ) (S2 s u m L : ℝ),
  (∀ x, HasDerivAt F (F' x) x) →
  (∀ x y, |F' x - F' y| ≤ S2 * |x - y|) →
  Monotone F → (∀ x, 0 ≤ F' x) → 0 ≤ m → (u = 0 → m = 0) → 0 ≤ L →
  min m L * max (F' s - L * S2 / 2) 0 ≤
    |F (s - Real.sign u * m) - F s|
""",
)

SHIFT_MONOTONE_EXPECTATION = Claim(
    name="shift_monotone_expectation",
    used_by="monotone-shift Adam coefficient certificates: product-Gaussian expectation",
    statement="Product-Gaussian monotone Adam lower bound for a bounded Lipschitz derivative.",
    terms=(),
    lean_identity=f"""
∀ (F F' : ℝ → ℝ) (S2 B k η ε L : ℝ),
  (∀ x, HasDerivAt F (F' x) x) →
  (∀ x y, |F' x - F' y| ≤ S2 * |x - y|) →
  Measurable F' → (∀ x, 0 ≤ F' x) → (∀ x, F' x ≤ B) → 0 < B →
  0 < k → 0 ≤ η → 0 ≤ ε → 0 < L → L ≤ k * η / 2 →
  ∀ (v τ : NNReal), τ ≠ 0 →
    L * {ADAM_CERTIFICATE_BOUND.lean({"gradient_abs": "k * (Real.sqrt (2 / Real.pi) * τ)", "moment": "(∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v))", "B": "B", "S2": "L", "shift": "S2", "eps": "ε"})} / k ≤
      -(∫ z : ℝ × ℝ, z.2 *
        (F (z.1 - k * η * ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) - F z.1)
        ∂((ProbabilityTheory.gaussianReal 0 v).prod
          (ProbabilityTheory.gaussianReal 0 (τ ^ 2))))
""",
)

SHIFT_NONVACUITY = Claim(
    name="shift_expectation_nonvacuity",
    used_by="E2--E4 statement-quality witnesses",
    statement="A positive identity-activation witness for all three expectation bounds.",
    terms=(),
    lean_identity="""
∃ (F F' : ℝ → ℝ) (v τ : NNReal) (S2 B c k η ε L : ℝ),
  (∀ x, HasDerivAt F (F' x) x) ∧
  (∀ x y, |F' x - F' y| ≤ S2 * |x - y|) ∧ Measurable F' ∧
  (∀ x, 0 ≤ F' x) ∧ (∀ x, |F' x| ≤ B) ∧ 0 < B ∧
  τ ≠ 0 ∧ 0 ≤ c ∧ 0 < k ∧ 0 ≤ η ∧ 0 ≤ ε ∧ 0 < L ∧ L ≤ k * η / 2 ∧
  0 < c * (τ : ℝ) ^ 2 * (∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v)) *
    (1 - S2 * Real.sqrt (2 / Real.pi) * c * τ) ∧
  0 < η * (k * (Real.sqrt (2 / Real.pi) * τ) *
    ((∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v)) / B - S2 * k * η / 2) - ε) ∧
  0 < L * (k * (Real.sqrt (2 / Real.pi) * τ) *
    ((∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v)) / B - L * S2 / 2) - ε) / k
""",
)

CLAIMS = (SHIFT_ACTIVATION_LIPSCHITZ, SHIFT_GAUSSIAN_MOMENTS, SHIFT_SGD_EXPECTATION,
          SHIFT_ADAM_EXPECTATION, SHIFT_MONOTONE_POINTWISE, SHIFT_MONOTONE_EXPECTATION, SHIFT_NONVACUITY)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
