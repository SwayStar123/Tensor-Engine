/- The certificate's polar shift and its per-seed Cauchy-Schwarz formula. -/
import TensorEngine.Generated.GateLevel
open MeasureTheory ProbabilityTheory Matrix
namespace TensorEngine.GateLevel

theorem polar_shift : TensorEngine.polar_shift_identity := by
  intro W c s G last hG k hk
  have key : ∀ x : Fin W → ℝ, (c - s • Pi.single last 1) ⬝ᵥ x = c ⬝ᵥ x - s * x last := by
    intro x
    simp [sub_dotProduct, smul_dotProduct]
  induction hk using Submodule.span_induction with
  | mem g hg => rw [key]; linarith [hG g hg]
  | zero => simp
  | add x y _ _ hx hy => rw [dotProduct_add]; linarith
  | smul a x _ hx =>
    have : a • x = (a : ℝ) • x := rfl
    rw [this, dotProduct_smul]
    exact mul_nonpos_of_nonneg_of_nonpos a.2 hx

theorem certified_distance_formula : TensorEngine.certified_distance_formula_identity := by
  intro m d Z w hm zbar S total spread
  have hm0 : (m : ℝ) ≠ 0 := by positivity
  have hm1 : (m : ℝ) - 1 ≠ 0 := by
    have : (2 : ℝ) ≤ m := by exact_mod_cast hm
    linarith
  have hz : w ⬝ᵥ zbar = total / m := by
    simp only [zbar, total, dotProduct, Finset.sum_div, Finset.mul_sum, mul_div_assoc]
    rw [Finset.sum_comm]
  have hS : w ⬝ᵥ (S *ᵥ w) * (m - 1) = ∑ s, (w ⬝ᵥ Z s - w ⬝ᵥ zbar) ^ 2 := by
    have h1 : ∀ s, (w ⬝ᵥ Z s - w ⬝ᵥ zbar) ^ 2
        = ∑ i, ∑ j, w i * w j * ((Z s i - zbar i) * (Z s j - zbar j)) := by
      intro s
      have : w ⬝ᵥ Z s - w ⬝ᵥ zbar = ∑ i, w i * (Z s i - zbar i) := by
        simp [dotProduct, mul_sub, Finset.sum_sub_distrib]
      rw [this, sq, Finset.sum_mul_sum]
      refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    simp only [h1]
    rw [Finset.sum_comm]
    simp only [Finset.sum_comm (s := (Finset.univ : Finset (Fin m))) (t := (Finset.univ : Finset (Fin d)))]
    simp only [dotProduct, mulVec, S, Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.mul_sum]
    field_simp
  have hsp : ∑ s, (w ⬝ᵥ Z s - w ⬝ᵥ zbar) ^ 2 = spread := by
    simp only [spread, hz]
    have : ∀ s, (w ⬝ᵥ Z s - total / m) ^ 2
        = (w ⬝ᵥ Z s) ^ 2 - 2 * (total / m) * (w ⬝ᵥ Z s) + (total / m) ^ 2 := fun s => by ring
    simp only [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    change _ - 2 * (total / m) * total + _ = _
    field_simp
    ring
  have hq : w ⬝ᵥ (S *ᵥ w) = spread / (m - 1) := by
    rw [← hsp, ← hS]; field_simp
  rw [hz, hq]
  by_cases h : spread = 0
  · simp [h]
  · field_simp
