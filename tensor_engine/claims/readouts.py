"""Readout claims (`Proofs/Readouts/`): the aligned-update exponent at a readout. Supporting lemmas toward an
unproved random-readout composition (freezing a network whose readouts do not concentrate) are checked as
`EXTRA_THEOREMS`; nothing cites them."""
from __future__ import annotations

from .core import Claim, claim_exports
from ..assumptions import UPDATE_INPUT_ALIGNMENT

AREA = "Readouts"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real",
                                 "Mathlib.Probability.ProductMeasure",
                                 "TensorEngine.Proofs.Readouts.AlignedUpdate",
                                 "TensorEngine.Proofs.Readouts.AlignedAsymptotics")
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology")
EXTRA_THEOREMS: tuple[str, ...] = tuple(f"Readouts.{name}" for name in (
    "causalExecution_tendstoInDistribution", "mean_diff_le_of_bl", "approximate_minimizer_transfer",
    "causalRun_sum_dist_le", "causalRun_eq_causalExecution", "uniform_limit_in_probability",
    "charFun_tendsto_of_conditional_gaussian", "integral_sup_le_card_rpow", "geometric_interpolation_chaining_bound"))

ALIGNED_READOUT_EXPONENT = Claim(
    name="aligned_readout_exponent",
    used_by=("assumptions.UPDATE_INPUT_ALIGNMENT, a consequence (`rules.tested_use_stated` states it where "
             "`rules.update_gains` reads an aligned update): under a tight alignment law with a nonzero limit a = 1/2 "
             "is the only order-one reader exponent, the readout case of the gain fan_in"),
    statement=("A reader update d^-a v changes the readout d^-1/2 (w + d^-a v)^T x by exactly d^(1/2-a) Q_d, Q_d = "
               "(1/d) v^T x the empirical alignment. Assuming Q_d tight, the change vanishes in probability for "
               "a > 1/2. Assuming Q_d converges in law to M with P(M != 0) > 0, it is not tight for a < 1/2, and "
               "diverges if |M| >= c > 0 almost surely. So a = 1/2 (effective weight change d^-1) is the only "
               "order-one exponent under tight alignment with a nonzero limit; the alignment law is an assumption. "
               "It is satisfiable: for v = x with i.i.d. standard Gaussian coordinates, Q_d = mean(x_i^2) is "
               "tight and converges in law to M = 1 (strong law)."),
    terms=(),
    lean_identity="""
(∀ {d : ℕ} (hr_at_least_one_term : 1 ≤ d), ∀ (a : ℝ) (v x : Fin d → ℝ),
    (d : ℝ)⁻¹ ^ (1 / 2 : ℝ) * ∑ i, ((d : ℝ) ^ (-a) * v i) * x i =
      (d : ℝ) ^ (1 / 2 - a) * Readouts.Q d v x) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    (Q : ℕ → Ω → ℝ) (hp_update_input_alignment : Readouts.BoundedInProb μ Q), ∀ a : ℝ, 1 / 2 < a →
      TendstoInMeasure μ (fun (d : ℕ) ω => (d : ℝ) ^ (1 / 2 - a) * Q d ω) atTop (fun _ => 0)) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [hd_probability_space : IsProbabilityMeasure μ]
    (Q : ℕ → Ω → ℝ) (hr_measurable : ∀ d, Measurable (Q d)) (M : Ω → ℝ) (hr_measurable : Measurable M)
    (hp_update_input_alignment : Tendsto (fun d =>
      ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) (Q d)) atTop
      (𝓝 (ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) M)))
    (hp_update_input_alignment : 0 < μ {ω | M ω ≠ 0}) (a : ℝ), a < 1 / 2 →
      ¬ Readouts.BoundedInProb μ (fun (d : ℕ) ω => (d : ℝ) ^ (1 / 2 - a) * Q d ω)) ∧
  (∀ {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [hd_probability_space : IsProbabilityMeasure μ]
    (Q : ℕ → Ω → ℝ) (hr_measurable : ∀ d, Measurable (Q d)) (M : Ω → ℝ) (hr_measurable : Measurable M)
    (hp_update_input_alignment : Tendsto (fun d =>
      ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) (Q d)) atTop
      (𝓝 (ProbabilityMeasure.map (⟨μ, inferInstance⟩ : ProbabilityMeasure Ω) M)))
    (c : ℝ) (hc : 0 < c) (hMc : ∀ᵐ ω ∂μ, c ≤ |M ω|) (a : ℝ), a < 1 / 2 → ∀ A : ℝ,
      Tendsto (fun (d : ℕ) => μ {ω | A < |(d : ℝ) ^ (1 / 2 - a) * Q d ω|}) atTop (𝓝 1)) ∧
  ((∀ d, Measurable fun ω : ℕ → ℝ => Readouts.Q d (fun i => ω i) (fun i => ω i)) ∧
    Readouts.BoundedInProb (Measure.infinitePi fun _ : ℕ => ProbabilityTheory.gaussianReal 0 1)
      (fun d ω => Readouts.Q d (fun i => ω i) (fun i => ω i)) ∧
    Tendsto (fun d => ProbabilityMeasure.map
        (⟨Measure.infinitePi fun _ : ℕ => ProbabilityTheory.gaussianReal 0 1, inferInstance⟩ :
          ProbabilityMeasure (ℕ → ℝ)) fun ω => Readouts.Q d (fun i => ω i) (fun i => ω i)) atTop
      (𝓝 (ProbabilityMeasure.map
        (⟨Measure.infinitePi fun _ : ℕ => ProbabilityTheory.gaussianReal 0 1, inferInstance⟩ :
          ProbabilityMeasure (ℕ → ℝ)) fun _ => (1 : ℝ))))
""",
    rests=(UPDATE_INPUT_ALIGNMENT,),
)

CLAIMS = (ALIGNED_READOUT_EXPONENT,)

__all__ = claim_exports(globals())
