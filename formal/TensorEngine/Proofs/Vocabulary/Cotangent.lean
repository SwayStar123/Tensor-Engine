/- The softmax cross-entropy cotangent delta = p - e_y: its l1 / l2 norms, and the backward bound through the
   executed transposed linear (`Ops.linearT`). -/
import TensorEngine.Generated.Vocabulary
import TensorEngine.OpsReal

namespace TensorEngine.Vocabulary

open Finset

/-- The cotangent's norms in terms of the off-target mass. -/
private lemma cotangent_split {V : ℕ} (p : Fin V → ℝ) (y : Fin V) (hp : ∀ k, 0 ≤ p k) (hsum : ∑ k, p k = 1) :
    ∑ k ∈ univ.erase y, p k = 1 - p y ∧ p y ≤ 1 ∧
    ∑ k, |p k - (if k = y then 1 else 0)| = 2 * (1 - p y) ∧
    ∑ k, (p k - (if k = y then 1 else 0)) ^ 2 = (1 - p y) ^ 2 + ∑ k ∈ univ.erase y, p k ^ 2 := by
  have hrest : ∑ k ∈ univ.erase y, p k = 1 - p y := by
    rw [sum_erase_eq_sub (mem_univ y), hsum]
  have hy : p y ≤ 1 := hsum ▸ single_le_sum (fun k _ => hp k) (mem_univ y)
  refine ⟨hrest, hy, ?_, ?_⟩
  · rw [← add_sum_erase _ _ (mem_univ y)]
    have h : ∑ k ∈ univ.erase y, |p k - (if k = y then 1 else 0)| = ∑ k ∈ univ.erase y, p k :=
      sum_congr rfl fun k hk => by simp [ne_of_mem_erase hk, abs_of_nonneg (hp k)]
    rw [h, hrest, ite_eq_left rfl, abs_of_nonpos (by linarith)]
    ring
  · rw [← add_sum_erase _ _ (mem_univ y)]
    have h : ∑ k ∈ univ.erase y, (p k - (if k = y then 1 else 0)) ^ 2 = ∑ k ∈ univ.erase y, p k ^ 2 :=
      sum_congr rfl fun k hk => by simp [ne_of_mem_erase hk]
    rw [h, ite_eq_left rfl]
    ring

theorem ce_cotangent_norms : ce_cotangent_norms_identity := by
  refine ⟨fun V z hV => ?_, fun V p y ⟨hp, hsum⟩ => ?_⟩
  · have : Nonempty (Fin V) := ⟨⟨0, hV⟩⟩
    have hpos : 0 < ∑ j, Real.exp (z j) := sum_pos (fun j _ => Real.exp_pos _) univ_nonempty
    refine ⟨fun k => div_nonneg (Real.exp_pos _).le hpos.le, ?_⟩
    rw [← sum_div, div_self hpos.ne']
  · obtain ⟨hrest, hy, hl1, hl2⟩ := cotangent_split p y hp hsum
    have hsq : ∑ k ∈ univ.erase y, p k ^ 2 ≤ (1 - p y) ^ 2 :=
      hrest ▸ sum_sq_le_sq_sum_of_nonneg fun k _ => hp k
    have hnonneg : 0 ≤ ∑ k ∈ univ.erase y, p k ^ 2 := sum_nonneg fun k _ => sq_nonneg _
    refine ⟨hl1, by linarith, by linarith, fun huni => ?_⟩
    have hV : (V : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr y.pos.ne'
    have h : ∑ k ∈ univ.erase y, p k ^ 2 = (1 / (V : ℝ)) * ∑ k ∈ univ.erase y, p k := by
      rw [mul_sum]
      exact sum_congr rfl fun k _ => by rw [huni k, sq]
    rw [hl2, h, hrest, huni y]
    field_simp
    ring

theorem ce_head_backward_bound : ce_head_backward_bound_identity := by
  intro V n κ M W p y ⟨hp, hsum⟩ hW j
  have hl1 := (cotangent_split p y hp hsum).2.2.1
  rw [Ops.linearT_apply, abs_mul, ← hl1, sum_mul]
  refine mul_le_mul_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k _ => ?_)) (abs_nonneg κ)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (hW k j) (abs_nonneg _)

end TensorEngine.Vocabulary
