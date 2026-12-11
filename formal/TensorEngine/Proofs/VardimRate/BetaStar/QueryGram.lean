-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.InverseIdentity

open Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Queries

variable {M I : Type} [DecidableEq M] [Fintype I] [DecidableEq I] (Q : Queries M)

/-- Coefficients at one query, with zeros in inactive columns. -/
def entry (h : ℕ → Vec I) (r i : ℕ) : ℝ :=
  if r = i then Q.diag h r else if i ∈ Q.prev r false then Q.coeff h r i else 0

theorem entry_eq_zero_of_unit_eq_zero (h : ℕ → Vec I) (r i : ℕ) (hi : Q.unit h i = 0) :
    Q.entry h r i = 0 := by
  by_cases hri : r = i
  · subst r
    have he := Q.input_split h i
    rw [hi,smul_zero,add_zero] at he
    simp only [entry,if_pos rfl,if_true,diag,sub_eq_zero.mpr he,norm_zero,zero_div]
  · simp [entry,hri,coeff,hi]

theorem input_eq_entry_sum (h : ℕ → Vec I) (r : ℕ) (hn : 0 < Q.width (Q.key r)) :
    h r = Real.sqrt (Q.width (Q.key r)) •
      ∑ i ∈ insert r (Q.prev r false), Q.entry h r i • Q.unit h i := by
  let d := Real.sqrt (Q.width (Q.key r))
  have hd : d ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
  have hr : r ∉ Q.prev r false := fun h => (lt_irrefl r) (Q.mem_prev_same.mp h).1
  rw [smul_sum,sum_insert hr]
  have he : d*Q.entry h r r = ‖h r-project (Q.prev r false) (Q.unit h) (h r)‖ := by
    simp only [entry,if_pos rfl,if_true,diag,d,mul_div_cancel₀ _ hd]
  simp_rw [smul_smul]
  rw [he,add_comm]
  have hx : (∑ i ∈ Q.prev r false,
     (d*Q.entry h r i) • Q.unit h i) = project (Q.prev r false) (Q.unit h) (h r) := by
    unfold project
    refine sum_congr rfl fun i hi => ?_
    have hlt := (Q.mem_prev_same.mp hi).1
    simp only [entry,if_neg hlt.ne',if_pos hi,coeff,d,mul_div_cancel₀ _ hd]
  rw [hx]
  exact Q.input_split h r

/-- Exact Gram identity for any two columns of a same-orientation triangular block. -/
theorem query_gram (h : ℕ → Vec I) (t r s : ℕ)
    (hr : r ∈ insert t (Q.prev t false)) (hs : s ∈ insert t (Q.prev t false))
    (hn : 0 < Q.width (Q.key t)) :
    (∑ i ∈ insert t (Q.prev t false), Q.entry h r i * Q.entry h s i) =
      ⟪h r,h s⟫_ℝ / Q.width (Q.key t) := by
  let U := insert t (Q.prev t false)
  let d := Real.sqrt (Q.width (Q.key t))
  have hkeys (j : ℕ) (hj : j ∈ U) : j ≤ t ∧ Q.key j = Q.key t ∧ Q.tr j = Q.tr t := by
    rcases mem_insert.mp hj with rfl | h
    · exact ⟨le_rfl,rfl,rfl⟩
    · obtain ⟨hjk,hjm,hjt⟩ := Q.mem_prev_same.mp h
      exact ⟨hjk.le,hjm,hjt⟩
  have hsub (j : ℕ) (hj : j ∈ U) : insert j (Q.prev j false) ⊆ U := by
    intro i hi
    rcases mem_insert.mp hi with rfl | hi
    · exact hj
    · obtain ⟨hi,hk,htr⟩ := Q.mem_prev_same.mp hi
      obtain ⟨hjt,hjm,hjs⟩ := hkeys j hj
      exact mem_insert_of_mem (Q.mem_prev_same.mpr ⟨hi.trans_le hjt,hk.trans hjm,htr.trans hjs⟩)
  have hsum (j : ℕ) (hj : j ∈ U) : h j =
      d • ∑ i ∈ U, Q.entry h j i • Q.unit h i := by
    have hk := (hkeys j hj).2.1
    have hsplit := Q.input_eq_entry_sum h j (by simpa only [hk] using hn)
    have hzero (i : ℕ) (_ : i ∈ U) (hi : i ∉ insert j (Q.prev j false)) :
        Q.entry h j i • Q.unit h i = 0 := by
      simp [entry,show j ≠ i from fun h => hi (h ▸ mem_insert_self _ _),
        show i ∉ Q.prev j false from fun h => hi (mem_insert_of_mem h)]
    rw [← sum_subset (hsub j hj) hzero]
    simpa only [d,hk] using hsplit
  rw [hsum r hr,hsum s hs,real_inner_smul_left,real_inner_smul_right]
  have hinner : ⟪∑ i ∈ U, Q.entry h r i • Q.unit h i,
      ∑ i ∈ U, Q.entry h s i • Q.unit h i⟫_ℝ =
        ∑ i ∈ U, Q.entry h r i*Q.entry h s i := by
    simp only [sum_inner,inner_sum,real_inner_smul_left,real_inner_smul_right]
    refine sum_congr rfl fun i hi => ?_
    rw [sum_eq_single i]
    · by_cases h0 : Q.unit h i = 0
      · simp [h0,Q.entry_eq_zero_of_unit_eq_zero h r i h0]
      · rw [real_inner_self_eq_norm_sq,Q.norm_unit_of_ne_zero h i h0]
        ring
    · intro j hj hji
      have hi' := hkeys i hi
      have hj' := hkeys j hj
      rw [Q.unit_inner_eq_zero_of_same h hji (hj'.2.1.trans hi'.2.1.symm)
        (hj'.2.2.trans hi'.2.2.symm)]
      simp
    · exact fun h => (h hi).elim
  rw [hinner]
  have hd : d^2 = Q.width (Q.key t) := Real.sq_sqrt (Nat.cast_nonneg _)
  have hpos : (0:ℝ) < Q.width (Q.key t) := by exact_mod_cast hn
  rw [← mul_assoc,← sq,hd,mul_div_cancel_left₀ _ hpos.ne']

end TensorEngine.VardimReal.BetaStar.Queries
