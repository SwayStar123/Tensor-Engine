import TensorEngine.OpsReal.SinkhornFacts
import TensorEngine.Proofs.StreamMix
/-! The `iters ≥ 2` assumption exposes a final column normalization whose input has
row mass below one.  At `iters = 1`, the input to the only column step is
`softmax + eps`, whose row mass is `1 + n * eps`, so this argument is unavailable. -/


open Finset

namespace TensorEngine.HyperDepth

open Ops

/-- Every column of the executed Sinkhorn mixer is uniformly substochastic. -/
theorem sinkhorn_column_sum_le {n iters : ℕ} {eps : ℝ} (hn : 1 ≤ n)
    (heps : 0 < eps) (hiters : 2 ≤ iters) (Z : Fin n → Fin n → ℝ) (j : Fin n) :
    ∑ i, sinkhorn iters eps Z i j ≤ (n : ℝ) / (n + eps) := by
  obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hiters
  have hpos : ∀ i j, 0 < sinkhorn (r + 1) eps Z i j :=
    (sinkhorn_exec_defect eps heps.le (r + 1) Z).1
  have hrows := rows_step eps heps.le (sinkhorn (r + 1) eps Z) hpos
  have hd := cols_defect eps (n : ℝ) (sinkhornRows eps (sinkhorn (r + 1) eps Z))
    hrows.1 heps.le hrows.2
  have hj := hd.2 j
  unfold sinkhorn
  rw [show 2 + r - 1 = r + 1 by omega, TensorEngine.sinkhornRounds_succ_last]
  change ∑ i, sinkhornCols eps (sinkhornRows eps (sinkhorn (r + 1) eps Z)) i j ≤ _
  have heq : 1 - eps / ((n : ℝ) + eps) = (n : ℝ) / (n + eps) := by
    field_simp
    ring
  rw [← heq]
  simpa only [sinkhornCols_apply] using hj

/-- Every column loses at least `eps/(n+eps)` of the constant stream. -/
theorem sinkhorn_constant_leak {n iters : ℕ} {eps : ℝ} (hn : 1 ≤ n)
    (heps : 0 < eps) (hiters : 2 ≤ iters) (Z : Fin n → Fin n → ℝ) :
    ∀ j, eps / (n + eps) ≤ 1 - ∑ i, sinkhorn iters eps Z i j := by
  intro j
  have h := sinkhorn_column_sum_le hn heps hiters Z j
  have heq : (n : ℝ) / (n + eps) = 1 - eps / (n + eps) := by
    field_simp
    ring
  rw [heq] at h
  linarith

end TensorEngine.HyperDepth
