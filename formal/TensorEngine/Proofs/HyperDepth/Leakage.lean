import TensorEngine.OpsReal.SinkhornFacts
import TensorEngine.Proofs.StreamMix
/-! The `iters ≥ 2` assumption exposes a final column normalization whose input has
row mass below one.  At `iters = 1`, the input to the only column step is
`softmax + eps`, whose row mass is `1 + n * eps`, so this argument is unavailable. -/


open Finset

namespace TensorEngine.HyperDepth

open Ops

/-- Positive input stays positive through every executed normalization. -/
lemma sinkhornRounds_pos {n r : ℕ} {eps : ℝ} (heps : 0 < eps)
    {A : Fin n → Fin n → ℝ} (hA : ∀ i j, 0 < A i j) :
    ∀ i j, 0 < sinkhornRounds eps r A i j := by
  induction r generalizing A with
  | zero => exact hA
  | succ r ih =>
      apply ih
      intro i j
      rw [sinkhornCols_apply, sinkhornRows_apply]
      have hr : 0 < ∑ k, A i k + eps := add_pos_of_nonneg_of_pos
        (Finset.sum_nonneg fun k _ => (hA i k).le) heps
      have hp : 0 < A i j / (∑ k, A i k + eps) := div_pos (hA i j) hr
      apply div_pos hp
      exact add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun k _ => by
        exact (div_nonneg (hA k j).le (add_nonneg
          (by rw [sumFin_eq_sum]; exact Finset.sum_nonneg fun l _ => (hA k l).le) heps.le))) heps

/-- A positive row normalization has row mass at most one. -/
lemma sinkhornRows_sum_le_one {n : ℕ} {eps : ℝ} (heps : 0 < eps)
    {A : Fin n → Fin n → ℝ} (hA : ∀ i j, 0 ≤ A i j) (i : Fin n) :
    ∑ j, sinkhornRows eps A i j ≤ 1 := by
  simp_rw [sinkhornRows_apply]
  rw [← Finset.sum_div, div_le_one]
  · exact le_add_of_nonneg_right heps.le
  · exact add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun j _ => hA i j) heps

/-- A final column step after a row step loses at least `eps/(n+eps)` mass. -/
lemma row_col_column_bound {n : ℕ} {eps : ℝ} (heps : 0 < eps)
    {A : Fin n → Fin n → ℝ} (hA : ∀ i j, 0 ≤ A i j) (j : Fin n) :
    ∑ i, sinkhornCols eps (sinkhornRows eps A) i j ≤ (n : ℝ) / (n + eps) := by
  have hrow : ∀ i, ∑ k, sinkhornRows eps A i k ≤ 1 :=
    fun i => sinkhornRows_sum_le_one heps hA i
  have hentry : ∀ i, sinkhornRows eps A i j ≤ 1 := by
    intro i
    apply (Finset.single_le_sum (fun k _ => ?_) (mem_univ j)).trans (hrow i)
    rw [sinkhornRows_apply]
    exact div_nonneg (hA i k) (add_nonneg (Finset.sum_nonneg fun l _ => hA i l) heps.le)
  have hs : ∑ i, sinkhornRows eps A i j ≤ (n : ℝ) := calc
    _ ≤ ∑ _i : Fin n, (1 : ℝ) := Finset.sum_le_sum (fun i _ => hentry i)
    _ = (n : ℝ) := by simp
  have hs0 : 0 ≤ ∑ i, sinkhornRows eps A i j := by
    apply Finset.sum_nonneg
    intro i _
    rw [sinkhornRows_apply]
    exact div_nonneg (hA i j) (add_nonneg (Finset.sum_nonneg fun l _ => hA i l) heps.le)
  simp_rw [sinkhornCols_apply]
  rw [← Finset.sum_div]
  apply (div_le_div_iff₀ (add_pos_of_nonneg_of_pos hs0 heps)
    (by positivity : 0 < (n : ℝ) + eps)).mpr
  nlinarith [mul_le_mul_of_nonneg_left hs heps.le]

/-- Every column of the executed Sinkhorn mixer is uniformly substochastic. -/
theorem sinkhorn_column_sum_le {n iters : ℕ} {eps : ℝ} (hn : 1 ≤ n)
    (heps : 0 < eps) (hiters : 2 ≤ iters) (Z : Fin n → Fin n → ℝ) (j : Fin n) :
    ∑ i, sinkhorn iters eps Z i j ≤ (n : ℝ) / (n + eps) := by
  obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le hiters
  unfold sinkhorn
  rw [show 2 + r - 1 = r + 1 by omega, TensorEngine.sinkhornRounds_succ_last]
  apply row_col_column_bound heps
  intro i k
  apply (sinkhornRounds_pos heps (fun a b => ?_) i k).le
  rw [sinkhornCols_apply]
  have hs := (Ops.softmaxRow_prob (n := n) (by omega) (Z a)).1 b
  exact div_pos (add_pos_of_nonneg_of_pos hs heps)
    (add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun q _ =>
      add_nonneg ((Ops.softmaxRow_prob (n := n) (by omega) (Z q)).1 b) heps.le) heps)

/-- Executed Sinkhorn entries are positive, so absolute column mass is ordinary mass. -/
theorem sinkhorn_entry_pos {n iters : ℕ} {eps : ℝ} (hn : 1 ≤ n) (heps : 0 < eps)
    (Z : Fin n → Fin n → ℝ) (i j : Fin n) : 0 < sinkhorn iters eps Z i j := by
  unfold sinkhorn
  apply sinkhornRounds_pos heps
  intro a b
  rw [sinkhornCols_apply]
  have hs := (Ops.softmaxRow_prob (n := n) (by omega) (Z a)).1 b
  exact div_pos (add_pos_of_nonneg_of_pos hs heps)
    (add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun q _ =>
      add_nonneg ((Ops.softmaxRow_prob (n := n) (by omega) (Z q)).1 b) heps.le) heps)

/-- The transpose action has infinity norm at most `n/(n+eps)`, column by column. -/
theorem sinkhorn_transpose_infty_bound {n iters : ℕ} {eps : ℝ} (hn : 1 ≤ n)
    (heps : 0 < eps) (hiters : 2 ≤ iters) (Z : Fin n → Fin n → ℝ) (j : Fin n) :
    ∑ i, |sinkhorn iters eps Z i j| ≤ (n : ℝ) / (n + eps) := by
  rw [show (∑ i, |sinkhorn iters eps Z i j|) = ∑ i, sinkhorn iters eps Z i j by
    apply Finset.sum_congr rfl
    intro i _
    exact abs_of_pos (sinkhorn_entry_pos hn heps Z i j)]
  exact sinkhorn_column_sum_le hn heps hiters Z j

/-- The column defect, witnessed by the all-ones vector, is uniformly nonzero. -/
theorem sinkhorn_ones_defect {n iters : ℕ} {eps : ℝ} (hn : 1 ≤ n)
    (heps : 0 < eps) (hiters : 2 ≤ iters) (Z : Fin n → Fin n → ℝ) :
    ∃ j, eps / (n + eps) ≤ |(∑ i, sinkhorn iters eps Z i j) - 1| := by
  let j : Fin n := ⟨0, hn⟩
  refine ⟨j, ?_⟩
  have h := sinkhorn_column_sum_le hn heps hiters Z j
  have hd : 0 < (n : ℝ) + eps := by positivity
  have hq : (n : ℝ) / (n + eps) = 1 - eps / (n + eps) := by
    field_simp
    ring
  have hs : ∑ i, sinkhorn iters eps Z i j ≤ 1 - eps / (n + eps) := by
    rw [← hq]
    exact h
  have ha := le_abs_self (1 - ∑ i, sinkhorn iters eps Z i j)
  rw [abs_sub_comm]
  linarith

/-- The new contraction factor improves the earlier executed-claim factor. -/
theorem sinkhorn_bound_stronger {n : ℕ} {eps : ℝ} (hn : 1 ≤ n) (heps : 0 < eps) :
    (n : ℝ) / (n + eps) ≤ 1 - eps / (n * (1 + n * eps) + eps) := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have h₁ : 0 < (n : ℝ) + eps := by positivity
  have h₂ : 0 < (n : ℝ) * (1 + n * eps) + eps := by positivity
  field_simp
  nlinarith [mul_nonneg hn0.le heps.le]

end TensorEngine.HyperDepth