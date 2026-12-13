import TensorEngine.Proofs.WidthRegion.Statement
import TensorEngine.Proofs.Programs.UsedOnce
import TensorEngine.Proofs.Programs.Stability.Tail

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal
open TensorEngine.Programs (stdG stdPi coefOf indepFun_linear stdG_map_comp)

noncomputable section

namespace TensorEngine.WidthRegion

/-- A narrower centred Gaussian is dominated by a constant times a wider one. -/
lemma gaussianReal_le_smul {v₁ v₂ : ℝ≥0} (h₂ : v₂ ≠ 0) (h : v₂ ≤ v₁) :
    gaussianReal 0 v₂ ≤ ENNReal.ofReal (√((v₁ : ℝ) / v₂)) • gaussianReal 0 v₁ := by
  have h₁ : v₁ ≠ 0 := fun h0 => h₂ (le_antisymm (h0 ▸ h) bot_le)
  rw [gaussianReal_of_var_ne_zero _ h₁, gaussianReal_of_var_ne_zero _ h₂,
    ← withDensity_smul' _ _ ENNReal.ofReal_ne_top]
  refine withDensity_mono (Filter.Eventually.of_forall fun x => ?_)
  simp only [gaussianPDF, gaussianPDFReal, Pi.smul_apply, smul_eq_mul]
  rw [← ENNReal.ofReal_mul (Real.sqrt_nonneg _)]
  refine ENNReal.ofReal_le_ofReal ?_
  have hv₂ : (0 : ℝ) < v₂ := NNReal.coe_pos.2 (pos_iff_ne_zero.2 h₂)
  have hv₁ : (0 : ℝ) < v₁ := NNReal.coe_pos.2 (pos_iff_ne_zero.2 h₁)
  have hle : (v₂ : ℝ) ≤ v₁ := h
  have hexp : Real.exp (-(x - 0) ^ 2 / (2 * v₂)) ≤ Real.exp (-(x - 0) ^ 2 / (2 * v₁)) := by
    apply Real.exp_le_exp.2
    have : -(x - 0) ^ 2 / (2 * (v₂ : ℝ)) ≤ -(x - 0) ^ 2 / (2 * v₁) := by
      rw [neg_div, neg_div, neg_le_neg_iff]
      exact div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) (by linarith)
    exact this
  have hc : (√(2 * Real.pi * v₂))⁻¹ = √((v₁ : ℝ) / v₂) * (√(2 * Real.pi * v₁))⁻¹ := by
    have e1 : ∀ w : ℝ, 0 ≤ w → √(2 * Real.pi * w) = √(2 * Real.pi) * √w := fun w hw =>
      Real.sqrt_mul (by positivity) w
    rw [Real.sqrt_div hv₁.le, e1 _ hv₂.le, e1 _ hv₁.le]
    have : 0 < √(v₁ : ℝ) := Real.sqrt_pos.2 hv₁
    have : 0 < √(v₂ : ℝ) := Real.sqrt_pos.2 hv₂
    have : 0 < √(2 * Real.pi) := Real.sqrt_pos.2 (by positivity)
    field_simp
  rw [hc, mul_assoc]
  exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hexp (by positivity)) (by positivity) |>.trans_eq (by ring)

end TensorEngine.WidthRegion
