/- Lemma N (P448 T3 R5): ‖a/‖a‖ − b/‖b‖‖ ≤ 2‖a − b‖ / max(‖a‖, ‖b‖) in any real normed space, zero vectors included
   (0⁻¹ = 0 and x / 0 = 0). -/
import Mathlib.Analysis.Normed.Module.Basic

namespace TensorEngine.NormChange

/-- With ‖a‖ ≥ ‖b‖ > 0: a/‖a‖ − b/‖b‖ = (a − b)/‖a‖ + b (‖b‖ − ‖a‖)/(‖a‖ ‖b‖), whose second term has norm
    |‖b‖ − ‖a‖| / ‖a‖ ≤ ‖a − b‖ / ‖a‖; b = 0 gives 1 ≤ 2, a = b = 0 gives 0 ≤ 0. -/
theorem normalize_sub_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (a b : E) :
    ‖‖a‖⁻¹ • a - ‖b‖⁻¹ • b‖ ≤ 2 * ‖a - b‖ / max ‖a‖ ‖b‖ := by
  have hmain : ∀ x y : E, ‖y‖ ≤ ‖x‖ →
      ‖‖x‖⁻¹ • x - ‖y‖⁻¹ • y‖ ≤ 2 * ‖x - y‖ / max ‖x‖ ‖y‖ := by
    intro x y hyx
    rw [max_eq_left hyx]
    rcases eq_or_ne x 0 with rfl | hx
    · rw [norm_zero] at hyx
      have hy : y = 0 := norm_le_zero_iff.mp hyx
      rw [hy]
      simp
    · have hxpos : 0 < ‖x‖ := norm_pos_iff.mpr hx
      rcases eq_or_ne y 0 with rfl | hy
      · have hlhs : ‖‖x‖⁻¹ • x - ‖(0 : E)‖⁻¹ • (0 : E)‖ = 1 := by
          rw [smul_zero, sub_zero, norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hxpos.le),
            inv_mul_cancel₀ hxpos.ne']
        have hrhs : 2 * ‖x - 0‖ / ‖x‖ = 2 := by
          rw [sub_zero, mul_div_cancel_right₀ (2 : ℝ) hxpos.ne']
        rw [hlhs, hrhs]
        exact one_le_two
      · have hypos : 0 < ‖y‖ := norm_pos_iff.mpr hy
        have hsplit : ‖x‖⁻¹ • x - ‖y‖⁻¹ • y = ‖x‖⁻¹ • (x - y) + (‖x‖⁻¹ - ‖y‖⁻¹) • y := by
          rw [smul_sub, sub_smul, sub_add_sub_cancel]
        have h1 : ‖‖x‖⁻¹ • (x - y)‖ = ‖x - y‖ / ‖x‖ := by
          rw [norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hxpos.le), inv_mul_eq_div]
        have hinv : ‖x‖⁻¹ - ‖y‖⁻¹ ≤ 0 := sub_nonpos.mpr (inv_anti₀ hypos hyx)
        have h2 : ‖(‖x‖⁻¹ - ‖y‖⁻¹) • y‖ ≤ ‖x - y‖ / ‖x‖ := by
          calc ‖(‖x‖⁻¹ - ‖y‖⁻¹) • y‖
              = ‖‖x‖⁻¹ - ‖y‖⁻¹‖ * ‖y‖ := norm_smul _ _
            _ = (‖y‖⁻¹ - ‖x‖⁻¹) * ‖y‖ := by rw [Real.norm_of_nonpos hinv, neg_sub]
            _ = ‖y‖⁻¹ * ‖y‖ - ‖x‖⁻¹ * ‖y‖ := sub_mul _ _ _
            _ = 1 - ‖y‖ / ‖x‖ := by rw [inv_mul_cancel₀ hypos.ne', inv_mul_eq_div]
            _ = (‖x‖ - ‖y‖) / ‖x‖ := one_sub_div hxpos.ne'
            _ ≤ ‖x - y‖ / ‖x‖ := div_le_div_of_nonneg_right (norm_sub_norm_le x y) hxpos.le
        calc ‖‖x‖⁻¹ • x - ‖y‖⁻¹ • y‖
            = ‖‖x‖⁻¹ • (x - y) + (‖x‖⁻¹ - ‖y‖⁻¹) • y‖ := by rw [hsplit]
          _ ≤ ‖‖x‖⁻¹ • (x - y)‖ + ‖(‖x‖⁻¹ - ‖y‖⁻¹) • y‖ := norm_add_le _ _
          _ ≤ ‖x - y‖ / ‖x‖ + ‖x - y‖ / ‖x‖ := add_le_add (le_of_eq h1) h2
          _ = (‖x - y‖ + ‖x - y‖) / ‖x‖ := (add_div _ _ _).symm
          _ = 2 * ‖x - y‖ / ‖x‖ := by rw [two_mul]
  rcases le_total ‖b‖ ‖a‖ with hba | hab
  · exact hmain a b hba
  · rw [norm_sub_rev (‖a‖⁻¹ • a) (‖b‖⁻¹ • b), norm_sub_rev a b, max_comm]
    exact hmain b a hab

end TensorEngine.NormChange
