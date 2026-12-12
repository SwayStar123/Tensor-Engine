import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.Programs.Measurable.Concentration
import TensorEngine.Proofs.VardimRate.BorelTails.Marginal
import TensorEngine.Proofs.VardimRate.BorelTails.TrialMoment

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable

variable {m : ℕ} {μ : Measure (EuclideanSpace ℝ (Fin m))}

lemma marginal_spike (i : Fin m) (hμ : μ.map (fun y => y i) = gaussianReal 0 1)
    (p : ℝ) (hp : 0 ≤ p) (hu : p ≤ 1/4) {M c β : ℝ} (hc : 0 < c) (hβ : 0 < β)
    (hM : 0 < M) (X : ℝ → ℝ) (hm : Measurable X)
    (hi : Integrable (fun x => trialWeight c β (X x)) (gaussianReal 0 1)) :
    μ {y | M < |X (Real.sqrt (1-p)*y i)|} ≤
      ENNReal.ofReal ((2 * ∫ x, trialWeight c β (X x) ∂gaussianReal 0 1) /
        (M^2 * Real.exp (c*M^β))) := by
  let S := {x | M < |X x|}
  have hS : MeasurableSet S := measurableSet_lt measurable_const (continuous_abs.measurable.comp hm)
  let s := Real.sqrt (1-p)
  let F := S.indicator (fun _ => (1:ℝ))
  have hf : Measurable F := measurable_const.indicator hS
  have hn : ∀ x, 0 ≤ F x := fun x => Set.indicator_nonneg (fun _ _ => zero_le_one) x
  obtain ⟨hs,hu',hv,_⟩ := leverage_scale hp hu
  let T := (fun x : ℝ => s*x) ⁻¹' S
  have ht : MeasurableSet T := hS.preimage (measurable_const.mul measurable_id)
  change μ ((fun y => y i) ⁻¹' T) ≤ _
  rw [← Measure.map_apply (measurable_coord i) ht,hμ,← ofReal_measureReal]
  apply ENNReal.ofReal_le_ofReal
  let γ := gaussianReal 0 1
  have h : γ.real T ≤ 2 * γ.real S := by
    rw [← integral_indicator_one ht,← integral_indicator_one hS]
    refine (shrink_integral hs hu' hf hn ((integrable_const _).indicator hS)).trans ?_
    exact mul_le_mul_of_nonneg_right hv (integral_nonneg hn)
  have hd : 0 < M^2 * Real.exp (c*M^β) := by positivity
  rw [mul_div_assoc]
  refine h.trans (mul_le_mul_of_nonneg_left ?_ zero_le_two)
  refine (measureReal_mono (μ := γ) (s₂ := {x | M^2 * Real.exp (c*M^β) ≤ trialWeight c β (X x)}) ?_).trans ?_
  · intro x hx
    change M < |X x| at hx
    change _ ≤ trialWeight c β (X x)
    unfold trialWeight
    rw [← sq_abs (X x)]
    exact mul_le_mul (pow_le_pow_left₀ hM.le hx.le _) (Real.exp_le_exp.2
      (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hM.le hx.le hβ.le) hc.le))
      (Real.exp_pos _).le (sq_nonneg _)
  · rw [le_div_iff₀ hd,mul_comm]
    exact mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall fun _ =>
      trialWeight_nonneg _ _ _) hi _

end TensorEngine.VardimReal.BorelTails
