-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Conditioning

open Finset MeasureTheory
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Queries

variable {M I : Type} [DecidableEq M] [Fintype I] [DecidableEq I] (Q : Queries M)

theorem mem_prev_reverse {s t : ℕ} : s ∈ Q.prev t true ↔
    s < t ∧ Q.key s = Q.key t ∧ Q.tr s ≠ Q.tr t := by
  simp [prev]

/-- Distinct directions attached to the same oriented matrix remain orthogonal in both orders. -/
theorem unit_inner_eq_zero_of_same (h : ℕ → Vec I) {r s : ℕ}
    (hne : r ≠ s) (hk : Q.key r = Q.key s) (ht : Q.tr r = Q.tr s) :
    ⟪Q.unit h r,Q.unit h s⟫_ℝ = 0 := by
  rcases lt_or_gt_of_ne hne with hr | hs
  · exact Q.unit_inner_zero h s r (Q.mem_prev_same.mpr ⟨hr,hk,ht⟩)
  · rw [real_inner_comm]
    exact Q.unit_inner_zero h r s (Q.mem_prev_same.mpr ⟨hs,hk.symm,ht.symm⟩)

theorem bool_same_of_ne (a b c : Bool) (h₁ : a ≠ c) (h₂ : b ≠ c) : a = b := by
  revert a b c
  decide

/-- Projection along a masked orthonormal family preserves its own coordinates. -/
theorem inner_project_opposite (h : ℕ → Vec I) (t s : ℕ) (hs : s ∈ Q.prev t true) (v : Vec I) :
    ⟪Q.unit h s, project (Q.prev t true) (Q.unit h) v⟫_ℝ = ⟪Q.unit h s, v⟫_ℝ := by
  by_cases h0 : Q.unit h s = 0
  · simp [h0]
  simp only [project,inner_sum,real_inner_smul_right]
  rw [sum_eq_single s]
  · rw [real_inner_self_eq_norm_sq,Q.norm_unit_of_ne_zero h s h0]
    simp
  · intro j hj hjs
    obtain ⟨_,hjk,hjt⟩ := Q.mem_prev_reverse.mp hj
    obtain ⟨_,hsk,hst⟩ := Q.mem_prev_reverse.mp hs
    have he : Q.tr s = Q.tr j := bool_same_of_ne _ _ _ hst hjt
    rw [Q.unit_inner_eq_zero_of_same h hjs.symm (hsk.trans hjk.symm) he,mul_zero]
  · exact fun h => (h hs).elim

end TensorEngine.VardimReal.BetaStar.Queries
