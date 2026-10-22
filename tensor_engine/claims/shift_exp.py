"""Taylor hypotheses for shifts through the executed smooth activations."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ShiftExp"
LEAN_IMPORTS = ("Mathlib.Probability.Distributions.Gaussian.Real", "Mathlib.Basic.Real.Sign", "TensorEngine.Proofs.Coefficients")

SHIFT_ACTIVATION_LIPSCHITZ = Claim(
    name="shift_activation_lipschitz",
    used_by="coefficient certificates: the executed activation satisfies the hypotheses of smooth_shift_lower",
    statement=("For tanh, sigmoid, SiLU, and exact GELU as executed by Ops, the VJP at one is the derivative and is "
               "respectively 4/5-, 1/10-, 1/2-, and 4/5-Lipschitz. Thus the pointwise SGD and Adam Taylor shift "
               "lemmas apply to the executed functions. Exact, deterministic, and non-vacuous (all four functions "
               "are defined on every real input)."),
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
    statement=("For tau > 0 and u distributed as N(0, tau^2), E[u^2] = tau^2 and "
               "E[|u|^3] = 2 sqrt(2/pi) tau^3. Exact and non-vacuous for every positive tau."),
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
    statement=("For independent s ~ N(0,v) and u ~ N(0,tau^2), a differentiable F with measurable, bounded, "
               "S2-Lipschitz derivative satisfies c tau^2 E[F'(s)^2](1-S2 sqrt(2/pi)c tau) <= -E[uG], "
               "where G=F(s-cF'(s)u)-F(s), c>=0, and tau>0. Every integrated term is proved integrable."),
    terms=(),
    lean_identity="""
∀ (F F' : ℝ → ℝ) (S2 B c : ℝ),
  (∀ x, HasDerivAt F (F' x) x) →
  (∀ x y, |F' x - F' y| ≤ S2 * |x - y|) →
  Measurable F' → (∀ x, |F' x| ≤ B) → 0 ≤ c →
  ∀ (v τ : NNReal), τ ≠ 0 →
    c * (τ : ℝ) ^ 2 * (∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v)) *
        (1 - S2 * Real.sqrt (2 / Real.pi) * c * τ) ≤
      -(∫ z : ℝ × ℝ, z.2 * (F (z.1 - c * F' z.1 * z.2) - F z.1)
        ∂((ProbabilityTheory.gaussianReal 0 v).prod
          (ProbabilityTheory.gaussianReal 0 (τ ^ 2))))
""",
)

SHIFT_ADAM_EXPECTATION = Claim(
    name="shift_adam_expectation",
    used_by="smooth-shift Adam coefficient certificates",
    statement=("For independent s ~ N(0,v) and u ~ N(0,tau^2), a differentiable F with measurable, bounded, "
               "S2-Lipschitz derivative satisfies the Adam Taylor expectation bound with the exact Gaussian "
               "absolute moment and E|F'| bounded below by E[F'^2]/B. Every integrated term is integrable."),
    terms=(),
    lean_identity="""
∀ (F F' : ℝ → ℝ) (S2 B k η ε : ℝ),
  (∀ x, HasDerivAt F (F' x) x) →
  (∀ x y, |F' x - F' y| ≤ S2 * |x - y|) →
  Measurable F' → (∀ x, |F' x| ≤ B) → 0 < B →
  0 ≤ k → 0 ≤ η → 0 ≤ ε →
  ∀ (v τ : NNReal), τ ≠ 0 →
    η * (k * (Real.sqrt (2 / Real.pi) * τ) *
        ((∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v)) / B - S2 * k * η / 2) - ε) ≤
      -(∫ z : ℝ × ℝ, z.2 *
        (F (z.1 - k * η * ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) - F z.1)
        ∂((ProbabilityTheory.gaussianReal 0 v).prod
          (ProbabilityTheory.gaussianReal 0 (τ ^ 2))))
""",
)

SHIFT_MONOTONE_POINTWISE = Claim(
    name="shift_monotone_pointwise",
    used_by="monotone-shift Adam coefficient certificates: pointwise shift bound",
    statement=("For an increasing differentiable F with nonnegative S2-Lipschitz derivative, a shift of size m "
               "opposite sign(u) changes F by at least min(m,L) times the positive part of F'(s)-L*S2/2, "
               "for m,L nonnegative. This applies to executed tanh and sigmoid by shift_activation_lipschitz."),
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
    statement=("For independent s ~ N(0,v) and u ~ N(0,tau^2), an increasing F with derivative in [0,B] "
               "satisfies the exact monotone Adam bound evaluated by the certificate whenever k>0, eps>=0, "
               "eta>=0, and 0<L<=k*eta/2. Every integrated term is integrable."),
    terms=(),
    lean_identity="""
∀ (F F' : ℝ → ℝ) (S2 B k η ε L : ℝ),
  (∀ x, HasDerivAt F (F' x) x) →
  (∀ x y, |F' x - F' y| ≤ S2 * |x - y|) →
  Measurable F' → (∀ x, 0 ≤ F' x) → (∀ x, F' x ≤ B) → 0 < B →
  0 < k → 0 ≤ η → 0 ≤ ε → 0 < L → L ≤ k * η / 2 →
  ∀ (v τ : NNReal), τ ≠ 0 →
    L * (k * (Real.sqrt (2 / Real.pi) * τ) *
      ((∫ s, F' s ^ 2 ∂(ProbabilityTheory.gaussianReal 0 v)) / B - L * S2 / 2) - ε) / k ≤
      -(∫ z : ℝ × ℝ, z.2 *
        (F (z.1 - k * η * ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) - F z.1)
        ∂((ProbabilityTheory.gaussianReal 0 v).prod
          (ProbabilityTheory.gaussianReal 0 (τ ^ 2))))
""",
)

SHIFT_NONVACUITY = Claim(
    name="shift_expectation_nonvacuity",
    used_by="E2--E4 statement-quality witnesses",
    statement=("The identity activation with v=tau=k=eta=1, c=1/4, eps=S2=0, B=1, and L=1/2 "
               "satisfies the hypotheses of E2--E4, and all three displayed left sides are strictly positive."),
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
