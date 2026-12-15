import TensorEngine.Proofs.VardimRate.BetaStar.TruncatedMGF
import TensorEngine.Proofs.VardimRate.BorelTails.TrialMoment

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
  {c β M t : ℝ} {m : ℕ}

/-- The off-event floor allows the Gaussian product inequality for strictly positive factors. -/
def trialFactor (M t x : ℝ) : ℝ := if |x| ≤ M then Real.exp (t*x) else 1/2

lemma trialFactor_measurable (M t : ℝ) : Measurable (trialFactor M t) := by
  unfold trialFactor
  exact Measurable.ite (measurableSet_le (continuous_abs.measurable : Measurable (fun x : ℝ => |x|)) measurable_const) (by fun_prop) measurable_const

lemma trialFactor_bounds (ht : 0 ≤ t) (M x : ℝ) :
    min (Real.exp (-(t*M))) (1/2) ≤ trialFactor M t x ∧
      trialFactor M t x ≤ max (Real.exp (t*M)) (1/2) := by
  unfold trialFactor
  split
  next h =>
    obtain ⟨hl,hu⟩ := abs_le.1 h
    exact ⟨(min_le_left _ _).trans (Real.exp_le_exp.2
      (by simpa using mul_le_mul_of_nonneg_left hl ht)),
      (Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left hu ht)).trans (le_max_left _ _)⟩
  exact ⟨min_le_right _ _,le_max_right _ _⟩

lemma trialFactor_nonneg (M t x : ℝ) : 0 ≤ trialFactor M t x := by
  unfold trialFactor
  split <;> positivity

/-- Truncating the tilt rather than the summand avoids a conditional centering correction. -/
lemma trial_tilt (hc : 0 < c) (hβ : 0 < β) (hβ₁ : β ≤ 1) (hM : 0 < M)
    (ht : 0 ≤ t) (ht' : t ≤ c*M^(β-1)) {X : Ω → ℝ} (hm : Measurable X)
    (hi : Integrable X μ) (hz : ∫ x, X x ∂μ = 0)
    (hw : Integrable (fun x => trialWeight c β (X x)) μ) :
    let F := fun x => trialFactor M t (X x)
    Integrable F μ ∧ (∫ x, F x ∂μ) ≤ 1 + t^2 * ∫ x, trialWeight c β (X x) ∂μ := by
  let S := {x | |X x| ≤ M}
  let F := fun x => trialFactor M t (X x)
  let G := fun x => 1 + t*X x + t^2*trialWeight c β (X x)
  have hg : Integrable G μ :=
    ((integrable_const 1).fun_add (hi.const_mul _)).fun_add (hw.const_mul _)
  have hpos (x) : 0 ≤ F x := trialFactor_nonneg _ _ _
  have hle (x) : F x ≤ G x := by
    by_cases hx : x ∈ S
    · have h := BetaStar.truncate_mul_abs_le X hM (show 0 < 2*c by positivity) hβ hβ₁
        (show t ≤ 2*c/2*M^(β-1) by linarith) x
      rw [BetaStar.truncate, Set.indicator_of_mem hx, show 2*c/2 = c by ring] at h
      rw [show F x = Real.exp (t*X x) from ite_eq_left (show |X x| ≤ M from hx)]
      refine (BetaStar.exp_quadratic _).trans ?_
      unfold G trialWeight
      rw [abs_mul, abs_of_nonneg ht]
      linarith [mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 h) (sq_nonneg (t*X x)),
        mul_nonneg (sq_nonneg (t*X x)) (Real.exp_pos (t*|X x|)).le]
    · rw [show F x = 1/2 from ite_eq_right (show ¬ |X x| ≤ M from hx)]
      have h := Real.one_le_exp_iff.2 (by positivity : 0 ≤ c * |X x|^β)
      unfold G trialWeight
      linarith [mul_le_mul_of_nonneg_left h (sq_nonneg (t*X x)),sq_nonneg (1/2+t*X x)]
  have hiF : Integrable F μ := hg.mono'
    (((trialFactor_measurable M t).comp hm).aestronglyMeasurable)
    (ae_of_all _ fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hpos _)]
      exact hle x)
  refine ⟨hiF, (integral_mono hiF hg hle).trans_eq ?_⟩
  unfold G
  rw [integral_add ((integrable_const _).fun_add (hi.const_mul t)) (hw.const_mul _),
    integral_add (integrable_const _) (hi.const_mul _), integral_const_mul, integral_const_mul, hz]
  simp

end TensorEngine.VardimReal.BorelTails
