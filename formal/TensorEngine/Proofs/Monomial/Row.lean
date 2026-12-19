import Mathlib.MeasureTheory.Function.L2Space
import TensorEngine.Generated.Monomial

open MeasureTheory

namespace TensorEngine

private theorem row_identity (n : ℕ) (x : Fin n → ℝ) (ε : ℝ)
    (h : 0 < Ops.meanSquare n x + ε) :
    Ops.meanSquare n (fun i => x i / Real.sqrt (Ops.meanSquare n x + ε)) =
      Ops.meanSquare n x / (Ops.meanSquare n x + ε) := by
  rw [Ops.meanSquare_eq]
  simp only [div_pow, Real.sq_sqrt h.le, ← Finset.sum_div]
  rw [div_right_comm, Ops.meanSquare_eq]

/-- Integrate a quadratic minorant (the square completion behind Cauchy–Schwarz)
and the tangent majorant at 1. Both work also at zero floor. -/
private theorem row_bounds {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (R : Ω → ℝ) (e D : ℝ) (he : 0 ≤ e) (hr : ∀ ω, 0 ≤ R ω)
    (hd : ∀ᵐ ω, 0 < R ω + e) (hm : MemLp R 2 volume)
    (h1 : (∫ ω, R ω) = 1) (h2 : (∫ ω, R ω ^ 2) ≤ D) :
    let Q := fun ω => R ω / (R ω + e)
    Integrable Q volume ∧ 1 / (D + e) ≤ (∫ ω, Q ω) ∧ (∫ ω, Q ω) ≤ 1 / (1 + e) := by
  intro Q
  have hi := hm.integrable (by norm_num)
  have hs := hm.integrable_sq
  have hQ : Integrable Q volume := by
    refine (integrable_const (1 : ℝ)).mono' ?_ ?_
    · exact (hm.aemeasurable.div (hm.aemeasurable.add aemeasurable_const)).aestronglyMeasurable
    filter_upwards [hd] with ω hω
    rw [Real.norm_eq_abs, abs_of_nonneg (div_nonneg (hr ω) hω.le)]
    exact (div_le_one hω).mpr (le_add_of_nonneg_right he)
  have hD : 1 ≤ D := by
    have h := integral_mono ((hi.const_mul 2).sub (integrable_const 1)) hs
      (fun ω => show 2 * R ω - 1 ≤ R ω ^ 2 by nlinarith [sq_nonneg (R ω - 1)])
    simp only [Pi.sub_apply] at h
    rw [integral_sub (hi.const_mul 2) (integrable_const _), integral_const_mul, h1] at h
    simp at h
    linarith
  refine ⟨hQ, ?_, ?_⟩
  · let c := D + e
    have hc : 0 < c := by
      unfold c
      linarith
    have h := integral_mono_ae ((hi.const_mul (2 * c - e)).sub hs) (hQ.const_mul (c ^ 2)) (by
      filter_upwards [hd] with ω hω
      change (2 * c - e) * R ω - R ω ^ 2 ≤ c ^ 2 * (R ω / (R ω + e))
      field_simp
      nlinarith only [mul_nonneg (hr ω) (sq_nonneg (c - (R ω + e)))])
    simp only [Pi.sub_apply] at h
    rw [integral_sub (hi.const_mul _) hs, integral_const_mul, integral_const_mul, h1] at h
    change 1 / c ≤ _
    rw [div_le_iff₀ hc]
    apply le_of_mul_le_mul_left _ hc
    unfold c at *
    nlinarith
  have h := integral_mono_ae (hQ.const_mul ((1 + e) ^ 2))
    ((hi.const_mul e).add (integrable_const 1)) (by
      filter_upwards [hd] with ω hω
      change (1 + e) ^ 2 * (R ω / (R ω + e)) ≤ e * R ω + 1
      field_simp
      nlinarith only [mul_nonneg he (sq_nonneg (R ω - 1))])
  simp only [Pi.add_apply] at h
  rw [integral_add (hi.const_mul _) (integrable_const _), integral_const_mul, integral_const_mul, h1,
    integral_const] at h
  simp only [probReal_univ, one_smul, mul_one] at h
  have hp : 0 < 1 + e := by positivity
  rw [le_div_iff₀ hp]
  apply le_of_mul_le_mul_left _ hp
  nlinarith

theorem row_quotient_identity_holds : row_quotient_identity := by
  refine ⟨fun n x ε _ => row_identity n x ε, ?_⟩
  intro Ω _ _ n X ε D hε m s e Y hm hs hd h2
  let R := fun ω => m ω / s
  have hR : MemLp R 2 volume := by simpa only [R, div_eq_mul_inv] using hm.mul_const s⁻¹
  have h1 : (∫ ω, R ω) = 1 := (integral_div s m).trans (div_self hs.ne')
  have hp : ∀ᵐ ω, 0 < R ω + e := by
    filter_upwards [hd] with ω hω
    exact (div_pos hω hs).trans_eq (add_div _ _ _)
  have hY : Y =ᵐ[volume] fun ω => R ω / (R ω + e) := by
    filter_upwards [hd] with ω hω
    change Ops.meanSquare n _ = m ω / s / (m ω / s + ε / s)
    rw [row_identity n (X ω) ε hω, ← add_div, div_div_div_cancel_right₀ hs.ne']
  have hb := row_bounds R e D (div_nonneg hε hs.le)
    (fun ω => div_nonneg (Ops.meanSquare_nonneg n (X ω)) hs.le) hp hR h1 h2
  rw [integral_congr_ae hY]
  exact ⟨hb.1.congr hY.symm, hb.2⟩

end TensorEngine
