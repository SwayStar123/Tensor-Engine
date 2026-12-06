import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Generated.MuonSusceptibility

open Matrix Finset
open TensorEngine.MuonSusceptibility

namespace TensorEngine.MuonSusceptibility

private noncomputable def weightedCols {s a : ℕ} (w : Fin s → ℝ) (x : Fin s → Fin a → ℝ) :
    Matrix (Fin a) (Fin s) ℝ :=
  Matrix.of fun i ω => Real.sqrt (w ω) * x ω i

private theorem weightedCols_gram {s a b : ℕ} (w : Fin s → ℝ) (hw : ∀ ω, 0 ≤ w ω)
    (x : Fin s → Fin a → ℝ) (y : Fin s → Fin b → ℝ) :
    weightedCols w x * (weightedCols w y)ᵀ = secondMoment w x y := by
  ext i j
  simp only [mul_apply, transpose_apply, weightedCols, secondMoment, of_apply]
  refine sum_congr rfl fun ω _ => ?_
  rw [show (Real.sqrt (w ω) * x ω i) * (Real.sqrt (w ω) * y ω j) =
    (Real.sqrt (w ω)) ^ 2 * x ω i * y ω j by ring, Real.sq_sqrt (hw ω)]

private theorem weightedCols_residual {s a b : ℕ} (w : Fin s → ℝ) (x : Fin s → Fin a → ℝ)
    (z : Fin s → Fin b → ℝ) (C : Matrix (Fin a) (Fin b) ℝ) :
    weightedCols w (fun ω => x ω - C *ᵥ z ω) = weightedCols w x - C * weightedCols w z := by
  ext i ω
  simp only [weightedCols, of_apply, Pi.sub_apply, mulVec, dotProduct, Matrix.sub_apply, mul_apply, mul_sub,
    mul_sum, mul_left_comm (Real.sqrt (w ω))]

theorem whitened_regression {s a b : ℕ} (w : Fin s → ℝ) (x : Fin s → Fin a → ℝ)
    (z : Fin s → Fin b → ℝ) (hw : ∀ ω, 0 ≤ w ω) (hz : secondMoment w z z = 1) :
    let C := secondMoment w x z
    let r := fun ω => x ω - C *ᵥ z ω
    secondMoment w x x - C * Cᵀ = secondMoment w r r ∧
    (secondMoment w r r).PosSemidef ∧
    (C ≠ 0 → secondMoment w x x ≠ 0) := by
  dsimp only
  set A := weightedCols w x
  set B := weightedCols w z
  set C := secondMoment w x z with hC
  set r := fun ω => x ω - C *ᵥ z ω
  have hAB : A * Bᵀ = C := weightedCols_gram w hw x z
  have hBB : B * Bᵀ = 1 := (weightedCols_gram w hw z z).trans hz
  have hBA : B * Aᵀ = Cᵀ := by rw [← hAB, transpose_mul, transpose_transpose]
  have hr : weightedCols w r = A - C * B := weightedCols_residual w x z C
  rw [← weightedCols_gram w hw r r, ← weightedCols_gram w hw x x]
  refine ⟨?_, ?_, ?_⟩
  · rw [hr, transpose_sub, transpose_mul, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, ← Matrix.mul_assoc A Bᵀ,
      hAB, Matrix.mul_assoc C B Aᵀ, hBA, ← Matrix.mul_assoc (C * B) Bᵀ, Matrix.mul_assoc C B Bᵀ, hBB, Matrix.mul_one, sub_self, sub_zero]
  · simpa only [conjTranspose_eq_transpose_of_trivial] using
      posSemidef_self_mul_conjTranspose (weightedCols w r)
  · intro hn hzero
    have htrace : (A * Aᴴ).trace = 0 := by
      rw [conjTranspose_eq_transpose_of_trivial, hzero, trace_zero]
    have hA := trace_mul_conjTranspose_self_eq_zero_iff.mp htrace
    rw [← hAB, hA, Matrix.zero_mul] at hn
    exact hn rfl

end TensorEngine.MuonSusceptibility

namespace TensorEngine

theorem whitened_regression_identity_holds : whitened_regression_identity :=
  fun _ _ _ w x z hw _ hz => MuonSusceptibility.whitened_regression w x z hw hz

end TensorEngine
