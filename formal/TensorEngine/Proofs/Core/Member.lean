/- A route can lose its sparse exposure only with a witness for every source member.
   This checks structural incidence, not the numerical noncancellation of derivatives. -/
import TensorEngine.Core.Member

namespace TensorEngine.Core.Term.Member

variable {t : Term} {i l : Nat} {M : Type}

private theorem reaches_extend (paths : Paths) (n : Nat) (freed : Bool) :
    reaches (extend t i l paths) n freed =
      if n = paths.size then next t i l paths freed else reaches paths n freed := by
  by_cases hn : n = paths.size <;> cases freed <;> simp [extend, reaches, Array.getElem?_push, hn]

/-- Any incidence relation containing the input's diagonal and closed under the term's
    coordinate edges and full sums must include every member when the check succeeds. -/
theorem covers_all (inc : Nat → M → M → Prop)
    (diag : ∀ n ls, node t n = .input i ls → ls.contains l = true → ∀ j, inc n j j)
    (step : ∀ n a b, (a, b) ∈ edges t l (node t n) →
      ∀ j k m, (b = true ∨ j = k) → inc a k m → inc n j m)
    (h : covers t i l = true) (j m : M) : inc t.root j m := by
  suffices aux : ∀ k n freed, reaches (table t i l k) n freed = true →
      ∀ row, (freed = true → row = m) → inc n row m from
    aux t.nodes.size t.root false (Bool.and_eq_true_iff.mp h).2 j (by simp)
  intro k
  induction k with
  | zero => simp [table, reaches]
  | succ k ih =>
    intro n freed ok row eq
    rw [table, reaches_extend] at ok
    split at ok
    · rename_i hn
      subst n
      rw [next] at ok
      split at ok
      · rename_i input ls hn
        simp only [Bool.and_eq_true_iff, beq_iff_eq] at ok
        rw [eq ok.2]
        exact diag _ ls (by rw [hn, ok.1.1]) ok.1.2 m
      · obtain ⟨⟨a, b⟩, edge, good⟩ := List.any_eq_true.mp ok
        have child := ih a (freed || b) good
        cases b
        · exact step _ a false edge row row m (.inr rfl) (child row (by simpa using eq))
        · exact step _ a true edge row m m (.inl rfl) (child m (fun _ => rfl))
    · exact ih n freed ok row eq

end TensorEngine.Core.Term.Member

#print axioms TensorEngine.Core.Term.Member.covers_all
