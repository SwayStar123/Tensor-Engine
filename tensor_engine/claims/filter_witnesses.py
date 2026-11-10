"""Witnesses refuting universal readings of the engine's response assumptions (pro answer P47, reconciled in
`pro_answers_compare/P47.md`). Lean: statements in `Generated/FilterWitnesses.lean`, proofs in
`Proofs/FilterWitnesses.lean`."""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "FilterWitnesses"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.SpecialFunctions.Sqrt", "Mathlib.Basic.Real.Sign", "Mathlib.MeasureTheory.Measure.Lebesgue.Basic",
                                 "Mathlib.MeasureTheory.Integral.Bochner.Basic",
                                 "TensorEngine.OpsReal.Updates")
LEAN_OPENS = ("MeasureTheory",)

ADAM_NEGATIVE_SUSCEPTIBILITY = Claim(
    name="adam_negative_susceptibility",
    used_by=("sde.CENTRED_RESPONSE_SUSCEPTIBILITY (the declared Adam response's linear susceptibility is positive for "
             "symmetric innovations, adam_sde_centring; this is the counterexample for centred skewed ones)"),
    statement=("Lean: a centred finite-support law (values 1, 3, -1000 with probabilities 500/1002, 500/1002, 2/1002: "
               "mean 0, positive variance, every moment finite) and the executed Ops.adamUpdate at step t = 2 with "
               "(beta1, beta2, eps) = (1/10, 1/100, 1/1000) on gradients r + xi_1, r + xi_2 (xi iid): the mean "
               "response R(r) = E u(r) is differentiable at 0 with R'(0) < 0 (numerically -0.0225). So a nonzero "
               "positive susceptibility is not a consequence of centring plus a nondegenerate finite-support law; "
               "symmetry (adam_sde_centring) or equal rows is what positivity needs. Covers the finite window t = 2 "
               "of the executed op, not the stationary (infinite-history) state."),
    terms=(),
    lean_identity="""
∃ (xs ps : Fin 3 → ℝ) (b1 b2 e : ℝ),
  (∀ i, 0 < ps i) ∧ ∑ i, ps i = 1 ∧ ∑ i, ps i * xs i = 0 ∧ 0 < ∑ i, ps i * xs i ^ 2 ∧
  0 ≤ b1 ∧ b1 < 1 ∧ 0 ≤ b2 ∧ b2 < 1 ∧ 0 < e ∧
  ∃ J : ℝ, J < 0 ∧ HasDerivAt (fun r : ℝ => ∑ i, ∑ j, ps i * ps j *
    Ops.adamUpdate b1 b2 e (fun k => if k = 1 then r + xs i else r + xs j) 2) J 0
""",
)

SIGN_RESPONSE_CDF = Claim(
    name="sign_response_cdf",
    used_by=("sde.SIGN_SUSCEPTIBILITY (the sign readout's mean response E sign(xi + r) and its slope at 0: the CDF "
             "derivative; claim post_filter_sign_response has the Gaussian case)"),
    statement=("Lean: for any probability law mu on R, E sign(xi + r) = mu(xi > -r) - mu(xi < -r) exactly (an atom "
               "at -r counts 0). Concrete laws: uniform on [-1, 1] has CDF slope F'(0) = 1/2 and R'(0) = 1 = 2 F'(0); "
               "Rademacher (variance 1, fourth moment 1, positive covariance and finite moments) has F'(0) = 0 and "
               "R'(0) = 0: a gap at 0 gives zero susceptibility, so no learning-rate power gives drift and "
               "diffusion together; a law with mass 1/2 at 0 and 1/4 at +-sqrt 2 has R(0) = 0 but R = 1/2 on "
               "(0, sqrt 2), so R is not differentiable at 0. The general R'(0) = 2 F'(0) criterion is not "
               "formalised here (P47 5(b))."),
    terms=(),
    lean_identity="""
(∀ (μ : Measure ℝ) [IsProbabilityMeasure μ] (r : ℝ),
  ∫ x, Real.sign (x + r) ∂μ = μ.real (Set.Ioi (-r)) - μ.real (Set.Iio (-r))) ∧
(let μ : Measure ℝ := ENNReal.ofReal (1 / 2) • volume.restrict (Set.Icc (-1 : ℝ) 1)
 IsProbabilityMeasure μ ∧ HasDerivAt (fun x => μ.real (Set.Iic x)) (1 / 2) 0 ∧
   HasDerivAt (fun r => ∫ x, Real.sign (x + r) ∂μ) 1 0) ∧
(let μ : Measure ℝ := ENNReal.ofReal (1 / 2) • Measure.dirac (1 : ℝ) + ENNReal.ofReal (1 / 2) • Measure.dirac (-1)
 IsProbabilityMeasure μ ∧ ∫ x, x ^ 2 ∂μ = 1 ∧ ∫ x, x ^ 4 ∂μ = 1 ∧
   HasDerivAt (fun x => μ.real (Set.Iic x)) 0 0 ∧ HasDerivAt (fun r => ∫ x, Real.sign (x + r) ∂μ) 0 0) ∧
(let μ : Measure ℝ := ENNReal.ofReal (1 / 2) • Measure.dirac (0 : ℝ) + ENNReal.ofReal (1 / 4) • Measure.dirac (Real.sqrt 2) +
    ENNReal.ofReal (1 / 4) • Measure.dirac (-Real.sqrt 2)
 IsProbabilityMeasure μ ∧ ¬ DifferentiableAt ℝ (fun r => ∫ x, Real.sign (x + r) ∂μ) 0)
""",
)

CLAIMS = (ADAM_NEGATIVE_SUSCEPTIBILITY, SIGN_RESPONSE_CDF)
EXTRA_THEOREMS: tuple[str, ...] = ()
__all__ = claim_exports(globals())
