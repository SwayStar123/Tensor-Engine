import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# The width factor of an aligned readout change

A reader update `d^{-a} v` changes the readout `d^{-1/2} (w + d^{-a} v)ᵀ x` by exactly `d^{1/2-a} Q_d`.
-/

open scoped BigOperators

namespace TensorEngine.Readouts

/-- The empirical aligned inner product used by a width-`d` readout. -/
noncomputable def Q (d : ℕ) (v x : Fin d → ℝ) : ℝ := (d : ℝ)⁻¹ * ∑ i, v i * x i

/-- Scaling every raw readout coordinate gives exactly the fan-in LLN multiplier. -/
theorem aligned_readout_identity {d : ℕ} (hd : 1 ≤ d) (a : ℝ) (v x : Fin d → ℝ) :
    (d : ℝ)⁻¹ ^ (1 / 2 : ℝ) * ∑ i, ((d : ℝ) ^ (-a) * v i) * x i =
      (d : ℝ) ^ (1 / 2 - a) * Q d v x := by
  have hd0 : (0 : ℝ) < d := by positivity
  rw [Q]
  simp only [mul_assoc, ← Finset.mul_sum]
  have hleft : (d : ℝ)⁻¹ ^ (1 / 2 : ℝ) * (d : ℝ) ^ (-a) =
      (d : ℝ) ^ (-(1 / 2) - a) := by
    rw [← Real.rpow_neg_one, ← Real.rpow_mul hd0.le, ← Real.rpow_add hd0]
    congr 1
    ring
  have hright : (d : ℝ) ^ (1 / 2 - a) * (d : ℝ)⁻¹ =
      (d : ℝ) ^ (-(1 / 2) - a) := by
    rw [← Real.rpow_neg_one, ← Real.rpow_add hd0]
    congr 1
    ring
  rw [← mul_assoc, hleft, ← mul_assoc, hright]

end TensorEngine.Readouts
