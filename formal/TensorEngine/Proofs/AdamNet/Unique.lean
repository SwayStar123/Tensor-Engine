/- Consistent outer functions are unique: the function of a use is the limit of an outer average that reads only
   the functions of earlier slots. -/
import TensorEngine.Proofs.AdamNet.Consistent

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.AdamNet

namespace Net

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Mat] [Fintype Vec] {net : Net Tag Mat Vec} {T : ℕ}
  {Of Of' : net.OuterFns}

/-- **Two consistent families agree wherever no matrix is used.** -/
theorem consistent_unique (hwf : net.WF) (h : net.Consistent T Of) (h' : net.Consistent T Of')
    (hnu : ∀ a k t, (∀ e, net.ins a ≠ .fwd k e) → (∀ e, net.ins a ≠ .bwd k e) → Of a k t = Of' a k t) :
    Of = Of' := by
  have key : ∀ n a t, net.slot a t = n → ∀ k, Of a k t = Of' a k t := by
    intro n
    induction n using Nat.strong_induction_on with
    | _ n ih =>
    intro a t hn k
    have hA : net.FamAgree n Of Of' := fun a' k' t' h' => ih _ h' a' t' rfl k'
    have hR := hwf a
    rcases hi : net.ins a with ⟨k₀, e⟩ | ⟨k₀, e⟩ | e | ⟨e, e'⟩
    · by_cases hk : k = k₀
      · subst hk
        rw [hi] at hR
        funext x
        rw [h a k e false (Or.inl ⟨hi, rfl⟩) t x, h' a k e false (Or.inl ⟨hi, rfl⟩) t x,
          Form_fam hA hwf T hn.le k false hR]
      · exact hnu a k t (fun e' he' => hk (by rw [hi] at he'; cases he'; rfl)) (fun _ => by simp [hi])
    · by_cases hk : k = k₀
      · subst hk
        rw [hi] at hR
        funext x
        rw [h a k e true (Or.inr ⟨hi, rfl⟩) t x, h' a k e true (Or.inr ⟨hi, rfl⟩) t x,
          Form_fam hA hwf T hn.le k true hR]
      · exact hnu a k t (fun _ => by simp [hi]) (fun e' he' => hk (by rw [hi] at he'; cases he'; rfl))
    all_goals exact hnu a k t (fun _ => by simp [hi]) (fun _ => by simp [hi])
  funext a k t
  exact key _ a t rfl k

/-- The constructed family is zero on an instruction that uses no matrix. -/
lemma Ostar_nonuse (hwf : net.WF) {a : Tag} (k : Mat) (t : ℕ) (hf : ∀ k e, net.ins a ≠ .fwd k e)
    (hb : ∀ k e, net.ins a ≠ .bwd k e) : net.Ostar T a k t = 0 := by
  funext x
  have hfix := congrFun (EventRec.star_fix (fun t => t * net.Pm) net.slot net.lab (net.formFam T)
    (fun a t => lab_slot a t) (fun F F' a t hF => formFam_causal T hwf F F' a t hF) a t) (pad x)
  show EventRec.star (fun t => t * net.Pm) net.slot net.lab (net.formFam T) a t (pad x) = _
  rw [hfix]
  rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
  · exact absurd hi (hf k e)
  · exact absurd hi (hb k e)
  all_goals simp [formFam, hi]

end Net

end TensorEngine.Programs.AdamNet
