/- The law of large numbers with a SHARED random coordinate (conditional LLN): if the rows E_j are iid N(0, I_b) and
   independent of a random element κ (a fixed-dimensional quantity shared by all rows, e.g. the keys and values of a
   multi-query attention layer), then for a bounded measurable F, (1/m) Σ_j F(κ, E_j) − G(κ) → 0 in probability
   with the explicit Chebyshev rate B² / (m ε²), where G(κ) = E F(κ, ξ): the limit is the RANDOM variable G(κ), not
   a constant. -/
import Mathlib.MeasureTheory.Order.Group.Lattice
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.PLRows

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- The conditional expectation over one row: `G κ = E_ξ F(κ, ξ)`. -/
def condMean {X : Type*} {b : ℕ} (F : X → (Fin b → ℝ) → ℝ) (κ : X) : ℝ := ∫ ξ, F κ ξ ∂(stdPi b)

lemma measurable_condMean {X : Type*} [MeasurableSpace X] {b : ℕ} {F : X → (Fin b → ℝ) → ℝ}
    (hF : Measurable (Function.uncurry F)) : Measurable (condMean F) :=
  (hF.stronglyMeasurable.integral_prod_right' (ν := stdPi b)).measurable

/-- **Conditional LLN with Chebyshev's rate.** -/
theorem cond_lln {X : Type*} [MeasurableSpace X] (ν : Measure X) [IsProbabilityMeasure ν] {b : ℕ}
    {F : X → (Fin b → ℝ) → ℝ} (hF : Measurable (Function.uncurry F)) {B : ℝ} (hB : ∀ κ ξ, |F κ ξ| ≤ B)
    {m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) :
    (ν.prod (Limits.weightLaw m b)) {x | ε ≤ |(∑ j, F x.1 (x.2 j)) / m - condMean F x.1|}
      ≤ ENNReal.ofReal (B ^ 2 / (m * ε ^ 2)) := by
  have hmeasS : MeasurableSet {x : X × (Fin m → Fin b → ℝ) | ε ≤ |(∑ j, F x.1 (x.2 j)) / m - condMean F x.1|} := by
    refine measurableSet_le measurable_const (Measurable.abs (Measurable.sub ?_ ?_))
    · refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
      exact hF.comp (measurable_fst.prodMk ((measurable_pi_apply j).comp measurable_snd))
    · exact (measurable_condMean hF).comp measurable_fst
  rw [Measure.prod_apply hmeasS]
  have hper : ∀ κ, (Limits.weightLaw m b) {E | ε ≤ |(∑ j, F κ (E j)) / m - condMean F κ|}
      ≤ ENNReal.ofReal (B ^ 2 / (m * ε ^ 2)) := by
    intro κ
    have hFκ : Measurable (F κ) := hF.comp (measurable_const.prodMk measurable_id)
    have hmem : MemLp (F κ) 2 (stdPi b) := by
      refine MemLp.of_bound hFκ.aestronglyMeasurable B (Eventually.of_forall fun ξ => ?_)
      rw [Real.norm_eq_abs]
      exact hB κ ξ
    have h := Limits.lln_pi (stdPi b) hmem hm hε
    rw [← weightLaw_eq_pi] at h
    refine h.trans (ENNReal.ofReal_le_ofReal ?_)
    have hv : Var[F κ; stdPi b] ≤ B ^ 2 := by
      refine (variance_le_expectation_sq hFκ.aestronglyMeasurable).trans ?_
      have : ∀ ξ, (F κ ξ) ^ 2 ≤ B ^ 2 := fun ξ => by
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) (hB κ ξ) 2
      calc ∫ ξ, (F κ ξ) ^ 2 ∂(stdPi b) ≤ ∫ _ξ, B ^ 2 ∂(stdPi b) :=
            integral_mono_of_nonneg (Eventually.of_forall fun ξ => sq_nonneg _) (integrable_const _)
              (Eventually.of_forall this)
        _ = B ^ 2 := by simp
    exact div_le_div_of_nonneg_right hv (by positivity)
  calc ∫⁻ κ, (Limits.weightLaw m b) (Prod.mk κ ⁻¹' {x | ε ≤ |(∑ j, F x.1 (x.2 j)) / m - condMean F x.1|}) ∂ν
      ≤ ∫⁻ _κ, ENNReal.ofReal (B ^ 2 / (m * ε ^ 2)) ∂ν := lintegral_mono fun κ => hper κ
    _ = ENNReal.ofReal (B ^ 2 / (m * ε ^ 2)) := by simp

end TensorEngine.Blocks
