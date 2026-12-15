import TensorEngine.Proofs.VardimRate.BetaStar.InverseIdentity
import TensorEngine.Proofs.VardimRate.BetaStar.QueryGram

open Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Queries

variable {M I : Type} [DecidableEq M] [Fintype I] [DecidableEq I] (Q : Queries M)

/-- Expanding the earlier reverse inputs in their shared triangular basis does not invert a pivot. -/
theorem reverse_basis_expand (h : ℕ → Vec I) (t : ℕ) (γ : ℕ → ℝ) (ht : 0 < Q.width (Q.key t)) :
    (∑ r ∈ Q.prev t true, γ r • h r) =
      ∑ s ∈ Q.prev t true,
        (Real.sqrt (Q.width (Q.key t)) * ∑ r ∈ Q.prev t true, Q.entry h r s*γ r) • Q.unit h s := by
  let O := Q.prev t true
  let d := Real.sqrt (Q.width (Q.key t))
  have hsub (r : ℕ) (hr : r ∈ O) : insert r (Q.prev r false) ⊆ O := by
    intro s hs
    rcases mem_insert.mp hs with rfl|hs
    · exact hr
    · obtain ⟨hsr,hsk,hst⟩ := Q.mem_prev_same.mp hs
      obtain ⟨hrt,hrk,hor⟩ := Q.mem_prev_reverse.mp hr
      exact Q.mem_prev_reverse.mpr ⟨hsr.trans hrt,hsk.trans hrk,hst ▸ hor⟩
  have hexpand (r : ℕ) (hr : r ∈ O) : h r = d • ∑ s ∈ O, Q.entry h r s • Q.unit h s := by
    have hk := (Q.mem_prev_reverse.mp hr).2.1
    have hh := Q.input_eq_entry_sum h r (by rwa [hk])
    rw [← sum_subset (hsub r hr) (fun s _ hs => ?_)]
    · exact hh.trans (by simp only [d,hk])
    · have h₁ : r ≠ s := fun h => hs (h ▸ mem_insert_self _ _)
      have h₂ : s ∉ Q.prev r false := fun hh => hs (mem_insert_of_mem hh)
      simp [entry,h₁,h₂]
  calc
    _ = ∑ r ∈ O, ∑ s ∈ O, (γ r*d*Q.entry h r s) • Q.unit h s := by
      refine sum_congr rfl fun r hr => ?_
      rw [hexpand r hr,smul_smul,smul_sum]
      exact sum_congr rfl fun _ _ => smul_smul _ _ _
    _ = ∑ s ∈ O, ∑ r ∈ O, (γ r*d*Q.entry h r s) • Q.unit h s := sum_comm
    _ = _ := by
      refine sum_congr rfl fun s _ => ?_
      rw [mul_sum,sum_smul]
      exact sum_congr rfl fun r _ => by
        congr 1
        ring

/-- The inverse-free identity after replacing its leading inner product by a Stein fit and a remainder. -/
theorem inverse_free_stein (A : M → Matrix I I ℝ) (h ξ : ℕ → Vec I) (t : ℕ)
    (ht : 0 < Q.width (Q.key t)) (γ e : ℕ → ℝ)
    (hs : ∀ s ∈ Q.prev t true,
      ⟪Q.innovation A h ξ s,h t⟫_ℝ / Real.sqrt (Q.width (Q.key t)) =
        Real.sqrt (Q.width (Q.key t)) * (∑ r ∈ Q.prev t true,Q.entry h r s*γ r) + e s) :
    let u := Q.unit h
    let G := Q.innovation A h ξ
    let a := Q.coeff h
    let d := Q.diag h t
    mv (Q.orient A t) (h t) =
      (∑ r ∈ Q.prev t false, a t r • G r) + d • G t +
      (∑ r ∈ Q.prev t true, γ r • h r) +
      ∑ s ∈ Q.prev t true,
        (e s - (∑ r ∈ Q.prev s true, a t r * ⟪u r,G s⟫_ℝ) -
          ((∑ r ∈ (Q.prev t false).filter (s < ·), a t r * ⟪u s,G r⟫_ℝ) +
             d * ⟪u s,G t⟫_ℝ)) • u s := by
  have H := Q.inverse_free A h ξ t ht
  unfold InverseEq at H
  dsimp only at H ⊢
  rw [H, Q.reverse_basis_expand h t γ ht]
  let u := Q.unit h
  let G := Q.innovation A h ξ
  let c (s : ℕ) := Real.sqrt (Q.width (Q.key t))*(∑ r ∈ Q.prev t true,Q.entry h r s*γ r)
  let a (s : ℕ) := ∑ r ∈ Q.prev s true, Q.coeff h t r*⟪u r,G s⟫_ℝ
  let b (s : ℕ) := (∑ r ∈ (Q.prev t false).filter (s < ·),Q.coeff h t r*⟪u s,G r⟫_ℝ)+
      Q.diag h t*⟪u s,G t⟫_ℝ
  let g := (∑ r ∈ Q.prev t false,Q.coeff h t r • G r) + Q.diag h t • G t
  change g+(∑ s ∈ Q.prev t true, (⟪G s,h t⟫_ℝ/Real.sqrt (Q.width (Q.key t))-a s) • u s)-
      (∑ s ∈ Q.prev t true, b s • u s) =
    g+(∑ s ∈ Q.prev t true,c s • u s)+∑ s ∈ Q.prev t true,(e s-a s-b s) • u s
  calc
    _ = g + ∑ s ∈ Q.prev t true,
        ((⟪G s,h t⟫_ℝ/Real.sqrt (Q.width (Q.key t))-a s) • u s-b s • u s) := by
      rw [sum_sub_distrib]
      abel
    _ = g + ∑ s ∈ Q.prev t true, (c s • u s+(e s-a s-b s) • u s) := by
      apply congrArg (g + ·)
      refine sum_congr rfl fun s hst => ?_
      rw [hs s hst,← sub_smul,← add_smul]
      congr 1
      ring
    _ = _ := by
      rw [sum_add_distrib]
      abel

end TensorEngine.VardimReal.BetaStar.Queries
