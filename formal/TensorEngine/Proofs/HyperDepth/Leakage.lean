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

/-- Under bounded logits every column sum of the executed mixer is within `4 exp(8 H) eps` of one:
the final column step maps a pre-final column sum `s ≥ 1/(4 exp(8 H))` to `s/(s+eps)`. -/
theorem sinkhorn_column_defect_le {n iters : ℕ} {eps H : ℝ} (hn : 1 ≤ n) (hiters : 2 ≤ iters)
    (heps : 0 ≤ eps) (hsmall : 4 * Real.exp (8 * H) * eps ≤ 1) (Z : Fin n → Fin n → ℝ)
    (hZ : ∀ i j, |Z i j| ≤ H) (j : Fin n) :
    |∑ i, sinkhorn iters eps Z i j - 1| ≤ 4 * Real.exp (8 * H) * eps := by
  obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hiters
  have hm := sinkhorn_prefinal_floor r eps H Z hn hZ heps hsmall j
  set s := ∑ i, sinkhornRows eps (sinkhornRounds eps r (sinkhornCols eps (sinkhornSoftmax eps Z))) i j
  have hmpos : 0 < 1 / (4 * Real.exp (8 * H)) := by positivity
  have hspos : 0 < s := hmpos.trans_le hm
  have hcol : ∑ i, sinkhorn (2 + r) eps Z i j = s / (s + eps) := by
    unfold sinkhorn
    rw [show 2 + r - 1 = r + 1 by omega, TensorEngine.sinkhornRounds_succ_last]
    simp only [sinkhornCols_apply]
    rw [← Finset.sum_div]
  rw [hcol, show s / (s + eps) - 1 = -(eps / (s + eps)) by field_simp; ring, abs_neg,
    abs_of_nonneg (by positivity)]
  calc eps / (s + eps) ≤ eps / (1 / (4 * Real.exp (8 * H))) :=
        div_le_div_of_nonneg_left heps hmpos (by linarith)
    _ = 4 * Real.exp (8 * H) * eps := by field_simp

end TensorEngine.HyperDepth
