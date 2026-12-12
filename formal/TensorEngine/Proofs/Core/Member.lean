/- A route can lose its sparse exposure only with a witness for every source member.
   This checks structural incidence, not the numerical noncancellation of derivatives. -/
import TensorEngine.Core.Member

namespace TensorEngine.Core.Term.Member

variable {t : Term} {i l : Nat} {M : Type}

/-- Any incidence relation containing the input's diagonal and closed under the term's
    coordinate edges and full sums must include every member when the check succeeds. -/
theorem covers_all (inc : Nat → M → M → Prop)
    (diag : ∀ n ls, node t n = .input i ls → ls.contains l = true → ∀ j, inc n j j)
    (step : ∀ n a b, (a, b) ∈ edges t l (node t n) →
      ∀ j k m, (b = true ∨ j = k) → inc a k m → inc n j m)
    (h : covers t i l = true) (j m : M) : inc t.root j m := by
  suffices aux : ∀ fuel n freed, reaches t i l fuel n freed = true →
      ∀ row, (freed = true → row = m) → inc n row m from
    aux t.nodes.size t.root false (Bool.and_eq_true_iff.mp h).2 j (by simp)
  intro fuel
  induction fuel with
  | zero => simp [reaches]
  | succ fuel ih =>
    intro n freed ok row eq
    rw [reaches] at ok
    split at ok
    · rename_i input ls hn
      simp only [Bool.and_eq_true_iff, beq_iff_eq] at ok
      rw [eq ok.2]
      exact diag n ls (by rw [hn, ok.1.1]) ok.1.2 m
    · obtain ⟨⟨a, b⟩, edge, good⟩ := List.any_eq_true.mp ok
      have child := ih a (freed || b) (Bool.and_eq_true_iff.mp good).2
      cases b
      · exact step n a false edge row row m (.inr rfl) (child row (by simpa using eq))
      · exact step n a true edge row m m (.inl rfl) (child m (fun _ => rfl))

end TensorEngine.Core.Term.Member
