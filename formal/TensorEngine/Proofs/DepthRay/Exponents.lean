/- The SGD depth exponents of the engine's residual stream (`derive_for(prenorm_mlp_stack, SGD)`): residual factor
   c = c0 L^-α and hidden-matrix lr η_W = η0 L^(2α-1) satisfy c² η_W L = c0² η0 (α = 1: L^-1, L^1; α = ½: L^-½, L^0). -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace TensorEngine.DepthRay

/-- `L^(-½)` squares to `L⁻¹`. -/
theorem rpow_neg_half_sq {L : ℝ} (hL : 0 < L) : (L ^ ((-1 : ℝ) / 2)) ^ 2 * L = 1 := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hL.le]
  norm_num
  rw [Real.rpow_neg hL.le, Real.rpow_one]
  exact inv_mul_cancel₀ hL.ne'

/-- The depth invariants of the SGD exponents at α = 1 (`res = -1`, `lr = 1`) and α = ½ (`res = -½`, `lr = 0`). -/
theorem sgd_exponents_identity :
    ∀ (L c0 η0 : ℝ), 0 < L →
      (c0 * L ^ (-1 : ℝ)) ^ 2 * (η0 * L ^ (1 : ℝ)) * L = c0 ^ 2 * η0 ∧
      |c0 * L ^ (-1 : ℝ)| * L = |c0| ∧
      (c0 * L ^ ((-1 : ℝ) / 2)) ^ 2 * (η0 * L ^ (0 : ℝ)) * L = c0 ^ 2 * η0 ∧
      (c0 * L ^ ((-1 : ℝ) / 2)) ^ 2 * L = c0 ^ 2 := by
  intro L c0 η0 hL
  have h1 : L ^ (-1 : ℝ) = L⁻¹ := by rw [Real.rpow_neg_one]
  have h2 := rpow_neg_half_sq hL
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [h1, Real.rpow_one]
    field_simp
  · rw [h1, abs_mul, abs_inv, abs_of_pos hL]
    field_simp
  · rw [Real.rpow_zero, mul_pow, mul_one]
    calc c0 ^ 2 * (L ^ ((-1 : ℝ) / 2)) ^ 2 * η0 * L
        = c0 ^ 2 * η0 * ((L ^ ((-1 : ℝ) / 2)) ^ 2 * L) := by ring
      _ = c0 ^ 2 * η0 := by rw [h2, mul_one]
  · rw [mul_pow, mul_assoc, h2, mul_one]

end TensorEngine.DepthRay
