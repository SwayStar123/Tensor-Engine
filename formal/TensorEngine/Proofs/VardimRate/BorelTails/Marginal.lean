import TensorEngine.Proofs.Programs.Measurable.GaussShift

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs.Measurable

/-- Gaussian variance loss costs only the inverse standard deviation on positive integrands. -/
lemma shrink_integral {s : ℝ} (hs : 0 < s) (hs₁ : s ≤ 1) {f : ℝ → ℝ}
    (hm : Measurable f) (hn : ∀ x, 0 ≤ f x) (hi : Integrable f (gaussianReal 0 1)) :
    (∫ x, f (s*x) ∂gaussianReal 0 1) ≤ s⁻¹ * ∫ x, f x ∂gaussianReal 0 1 := by
  have he (v : ℝ) (hv : 0 < v) :
      (∫ x, f (v*x) ∂gaussianReal 0 1) = ∫ y, gaussDens 0 v y * f y := by
    simpa only [zero_add] using integral_affine_gaussianReal hv 0 hm
  have h := integrable_gaussDens_mul one_pos 0 hm (by simpa using hi)
  have he₁ := he 1 one_pos
  simp only [one_mul] at he₁
  rw [he s hs, he₁, ← integral_const_mul]
  refine integral_mono_of_nonneg (ae_of_all _ fun y => mul_nonneg (gaussDens_nonneg hs.le _ _) (hn _))
    (h.const_mul _) (ae_of_all _ fun y => ?_)
  dsimp only
  rw [← mul_assoc]
  refine mul_le_mul_of_nonneg_right ?_ (hn y)
  unfold gaussDens
  rw [mul_one, mul_inv_rev, ← mul_assoc]
  refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (by positivity)
  rw [neg_div, neg_div, neg_le_neg_iff]
  exact div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (by gcongr)

/-- A leverage p ≤ 1/4 pays at most exp(2p) in density. -/
lemma leverage_scale {p : ℝ} (hp : 0 ≤ p) (h : p ≤ 1/4) :
    let s := Real.sqrt (1-p)
    0 < s ∧ s ≤ 1 ∧ s⁻¹ ≤ 2 ∧ s⁻¹ ≤ Real.exp (2*p) := by
  intro s
  have hs : 0 < s := Real.sqrt_pos.2 (by linarith)
  have hu : s ≤ 1 := Real.sqrt_le_one.2 (by linarith)
  have hl : 1-p ≤ s := by
    have := Real.sq_sqrt (by linarith : 0 ≤ 1-p)
    change s^2 = _ at this
    nlinarith
  refine ⟨hs,hu,?_,?_⟩
  · rw [inv_le_iff_one_le_mul₀ hs]
    linarith
  · refine le_trans ?_ (Real.add_one_le_exp _)
    rw [inv_le_iff_one_le_mul₀ hs]
    nlinarith [mul_le_mul_of_nonneg_right hl hp]

end TensorEngine.VardimReal.BorelTails
