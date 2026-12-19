"""Taylor hypotheses for shifts through the executed smooth activations."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .coefficients import ACTIVATION_DERIVATIVE_SUPS
from .coefficient_certificates import BOXES, C, Q, kind_of, q_sub, render_lean, theta, thetas
from .core import Claim, claim_exports

AREA = "ShiftExp"
LEAN_IMPORTS = ("Mathlib.Probability.Distributions.Gaussian.Real", "Mathlib.Basic.Real.Sign",
               "TensorEngine.OpsReal.Elementwise", "TensorEngine.OpsReal.Gelu")


def _difference(a: Q, b: Q, name: str) -> Q:
    if any(kind_of(symbol) not in BOXES for symbol in thetas(("add", a.e, b.e))):
        if a.x != b.x:
            raise ValueError(f"{name}: terms have incompatible scaling exponents {a.x} and {b.x}")
        return Q(("add", a.e, ("neg", b.e)), a.x)
    result = q_sub(a, b)
    if result is None:
        raise ValueError(f"{name}: terms have incompatible scaling exponents {a.x} and {b.x}")
    return result


def _product(*values: Q) -> Q:
    result = values[0]
    for value in values[1:]:
        result = Q(("mul", result.e, value.e), result.x + value.x)
    return result


def sgd_expectation_bound(*, c: Q, tau: Q, moment: Q, derivative_lipschitz: Q,
                          gaussian_abs: Q) -> Q:
    """Complete lower bound on ``-E[u G]`` for the SGD claim."""
    factor = _difference(C(1), _product(derivative_lipschitz, gaussian_abs, c, tau), "SGD expectation bound")
    return _product(c, tau, tau, moment, factor)


def adam_expectation_bound(*, k: Q, eta: Q, eps: Q, tau: Q, moment: Q,
                           derivative_sup: Q, derivative_lipschitz: Q, gaussian_abs: Q) -> Q:
    """Complete lower bound on ``-E[u G]`` for the smooth Adam claim."""
    factor = _difference(_product(moment, derivative_sup.inv()),
                         _product(derivative_lipschitz, k, eta, C(Fraction(1, 2))), "Adam Taylor factor")
    bracket = _difference(_product(k, gaussian_abs, tau, factor), eps, "Adam expectation bound")
    return _product(eta, bracket)


def monotone_expectation_bound(*, k: Q, eps: Q, tau: Q, moment: Q,
                               derivative_sup: Q, derivative_lipschitz: Q, selected_l: Q,
                               gaussian_abs: Q) -> Q:
    """Complete lower bound on ``-E[u G]`` for the selected monotone shift ``L``."""
    factor = _difference(_product(moment, derivative_sup.inv()),
                         _product(selected_l, derivative_lipschitz, C(Fraction(1, 2))), "monotone Taylor factor")
    bracket = _difference(_product(k, gaussian_abs, tau, factor), eps, "monotone expectation bound")
    return _product(selected_l, bracket, k.inv())


@dataclass(frozen=True)
class CertificateShiftBound:
    """Claim data used to instantiate a shift-expectation bound in a certificate."""

    derivative_moment: str
    derivative_sup: Fraction
    derivative_lipschitz: Fraction


CERTIFICATE_SHIFT_BOUNDS = {
    fn: CertificateShiftBound(f"{fn}_d", ACTIVATION_DERIVATIVE_SUPS.value(f"{fn}_sup1"),
                              ACTIVATION_DERIVATIVE_SUPS.value(f"{fn}_sup2"))
    for fn in ("tanh", "sigmoid", "silu", "gelu")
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
  ∀ (hf_shift_readout : ∀ x, HasDerivAt F (F' x) x),
  ∀ (hf_shift_readout : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|),
  ∀ (hr_measurable : Measurable F'), ∀ (hf_shift_readout : (∀ x, |F' x| ≤ B)), 0 ≤ c →
  ∀ (v τ : NNReal), τ ≠ 0 →
    {render_lean(sgd_expectation_bound(c=Q(theta("c")), tau=Q(theta("tau")), moment=Q(theta("moment")), derivative_lipschitz=Q(theta("S2")), gaussian_abs=Q(theta("gaussian_abs"))).e, {"c": "c", "tau": "τ", "moment": "(∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v))", "S2": "S2", "gaussian_abs": "Real.sqrt (2 / Real.pi)"})} ≤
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
  ∀ (hf_shift_readout : ∀ x, HasDerivAt F (F' x) x),
  ∀ (hf_shift_readout : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|),
  ∀ (hr_measurable : Measurable F'), ∀ (hf_shift_readout : (∀ x, |F' x| ≤ B)), ∀ (hf_shift_readout : 0 < B),
  ∀ (hf_shift_multiplier : 0 ≤ k), 0 ≤ η → ∀ (hf_nonnegative_eps : 0 ≤ ε),
  ∀ (v τ : NNReal), τ ≠ 0 →
    {render_lean(adam_expectation_bound(k=Q(theta("k")), eta=Q(theta("eta")), eps=Q(theta("eps")), tau=Q(theta("tau")), moment=Q(theta("moment")), derivative_sup=Q(theta("B")), derivative_lipschitz=Q(theta("S2")), gaussian_abs=Q(theta("gaussian_abs"))).e, {"k": "k", "eta": "η", "eps": "ε", "tau": "τ", "moment": "(∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v))", "B": "B", "S2": "S2", "gaussian_abs": "Real.sqrt (2 / Real.pi)"})} ≤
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
  ∀ (hf_shift_readout : ∀ x, HasDerivAt F (F' x) x),
  ∀ (hf_shift_readout : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|),
  ∀ (hf_shift_readout : Monotone F), ∀ (hf_shift_readout : (∀ x, 0 ≤ F' x)), 0 ≤ m → (u = 0 → m = 0) →
    ∀ (hf_shift_readout : 0 ≤ L),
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
  ∀ (hf_shift_readout : ∀ x, HasDerivAt F (F' x) x),
  ∀ (hf_shift_readout : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|),
  ∀ (hr_measurable : Measurable F'), ∀ (hf_shift_readout : (∀ x, 0 ≤ F' x)), ∀ (hf_shift_readout : (∀ x, F' x ≤ B)),
    ∀ (hf_shift_readout : 0 < B),
  ∀ (hf_shift_multiplier : 0 < k), 0 ≤ η → ∀ (hf_nonnegative_eps : 0 ≤ ε), ∀ (hf_shift_readout : 0 < L),
    ∀ (hf_shift_readout : L ≤ k * η / 2),
  ∀ (v τ : NNReal), τ ≠ 0 →
    {render_lean(monotone_expectation_bound(k=Q(theta("k")), eps=Q(theta("eps")), tau=Q(theta("tau")), moment=Q(theta("moment")), derivative_sup=Q(theta("B")), derivative_lipschitz=Q(theta("S2")), selected_l=Q(theta("L")), gaussian_abs=Q(theta("gaussian_abs"))).e, {"k": "k", "L": "L", "eps": "ε", "tau": "τ", "moment": "(∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v))", "B": "B", "S2": "S2", "gaussian_abs": "Real.sqrt (2 / Real.pi)"})} ≤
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
