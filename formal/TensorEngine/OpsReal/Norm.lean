/- Area Norm's executable ops (`TensorEngine/Ops/Norm.lean`) over ℝ: bridge lemmas from their fold forms to
   Mathlib's, used by `TensorEngine/Proofs/Norm.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Ops.Norm
import TensorEngine.OpsReal

open Finset

namespace TensorEngine.Ops

theorem sumSq_eq (n : ℕ) (x : Fin n → ℝ) : sumSq n x = ∑ j, x j ^ 2 := by
  simp [sumSq, sumFin_eq_sum, sq]

theorem sumSq_nonneg (n : ℕ) (x : Fin n → ℝ) : 0 ≤ sumSq n x := by
  rw [sumSq_eq]
  exact sum_nonneg fun j _ => sq_nonneg _

theorem l2norm_apply {n : ℕ} (eps : ℝ) (x : Fin n → ℝ) (i : Fin n) :
    l2norm eps x i = x i / Real.sqrt (∑ j, x j ^ 2 + eps) := by
  simp [l2norm, sumSq_eq, div_eq_mul_inv]

theorem l2normGain_apply {n : ℕ} (eps : ℝ) (g x : Fin n → ℝ) (i : Fin n) :
    l2normGain eps g x i = x i / Real.sqrt (∑ j, x j ^ 2 + eps) * g i := by
  simp [l2normGain, l2norm_apply]

theorem rmsnormVjp_apply {n : ℕ} (eps : ℝ) (u x : Fin n → ℝ) (i : Fin n) :
    rmsnormVjp eps u x i
      = u i / Real.sqrt (meanSquare n x + eps)
        - x i * (∑ j, u j * x j) / (n * Real.sqrt (meanSquare n x + eps) ^ 3) := by
  simp only [rmsnormVjp, sqrt_real, ofNat_real, dot_eq]
  ring

theorem l2normVjp_apply {n : ℕ} (eps : ℝ) (u x : Fin n → ℝ) (i : Fin n) :
    l2normVjp eps u x i
      = u i / Real.sqrt (∑ j, x j ^ 2 + eps)
        - x i * (∑ j, u j * x j) / Real.sqrt (∑ j, x j ^ 2 + eps) ^ 3 := by
  simp only [l2normVjp, sqrt_real, dot_eq, sumSq_eq]
  ring

theorem l2normClamp_apply {n : ℕ} (eps : ℝ) (x : Fin n → ℝ) (i : Fin n) :
    l2normClamp eps x i = x i / max (Real.sqrt (∑ j, x j ^ 2)) eps := by
  simp [l2normClamp, sumSq_eq]

theorem l2normClampVjp_apply {n : ℕ} (eps : ℝ) (u x : Fin n → ℝ) (i : Fin n) :
    l2normClampVjp eps u x i
      = if eps < Real.sqrt (∑ j, x j ^ 2) then
          u i / Real.sqrt (∑ j, x j ^ 2) - x i * (∑ j, u j * x j) / Real.sqrt (∑ j, x j ^ 2) ^ 3
        else u i / eps := by
  simp only [l2normClampVjp, sqrt_real, dot_eq, sumSq_eq]
  split_ifs <;> ring

theorem centre_apply (n : ℕ) (x : Fin n → ℝ) (i : Fin n) : centre n x i = x i - (∑ j, x j) / n := by
  simp [centre, sumFin_eq_sum]

theorem layernormVjp_apply {n : ℕ} (eps : ℝ) (u x : Fin n → ℝ) (i : Fin n) :
    layernormVjp eps u x i = rmsnormVjp eps u (centre n x) i - (∑ j, rmsnormVjp eps u (centre n x) j) / n :=
  centre_apply n _ i

end TensorEngine.Ops
