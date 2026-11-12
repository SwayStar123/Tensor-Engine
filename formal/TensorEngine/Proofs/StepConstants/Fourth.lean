/- The fourth moment of a weighted sum of independent unit terms (`weighted_sum_fourth_moment`). -/
import TensorEngine.Proofs.SignStein.SmallBall

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace StepConstants

theorem weighted_sum_fourth {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (v : Fin n → Ω → ℝ) (c : Fin n → ℝ) (κ : ℝ) (hind : iIndepFun v) (hL : ∀ k, MemLp (v k) 4)
    (h0 : ∀ k, ∫ ω, v k ω = 0) (h2 : ∀ k, ∫ ω, v k ω ^ 2 = 1) (h4 : ∀ k, ∫ ω, v k ω ^ 4 = κ) :
    ∫ ω, (∑ k, c k * v k ω) ^ 4 = 3 * (∑ k, c k ^ 2) ^ 2 + (κ - 3) * ∑ k, c k ^ 4 := by
  set X : Fin n → Ω → ℝ := fun k ω => c k * v k ω with hX
  have hXind : iIndepFun X := hind.comp (fun k x => c k * x) (fun k => measurable_id.const_mul _)
  have hXL : ∀ k, MemLp (X k) 4 := fun k => (hL k).const_mul (c k)
  have hX0 : ∀ k, ∫ ω, X k ω = 0 := fun k => by simp [hX, integral_const_mul, h0]
  obtain ⟨-, -, h⟩ := SignStein.sum_fourth hXind hXL hX0 Finset.univ
  have hsum : ∀ ω, (∑ k ∈ Finset.univ, X k) ω = ∑ k, c k * v k ω := fun ω => by simp [hX, Finset.sum_apply]
  simp_rw [hsum] at h
  have e2 : ∀ k, ∫ ω, X k ω ^ 2 = c k ^ 2 := fun k => by simp [hX, mul_pow, integral_const_mul, h2]
  have e4 : ∀ k, ∫ ω, X k ω ^ 4 = c k ^ 4 * κ := fun k => by simp [hX, mul_pow, integral_const_mul, h4]
  have hsq : ∑ k, (c k ^ 2) ^ 2 = ∑ k, c k ^ 4 := Finset.sum_congr rfl fun k _ => by ring
  have hκ : ∑ k, c k ^ 4 * κ = (∑ k, c k ^ 4) * κ := by rw [Finset.sum_mul]
  rw [h]
  simp only [e2, e4]
  rw [hsq, hκ]
  ring

end StepConstants
end TensorEngine
