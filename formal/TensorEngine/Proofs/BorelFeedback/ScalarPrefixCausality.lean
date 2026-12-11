-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Pivots

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L : ℕ} {P : Program M L}

private lemma foldl_preserves_relation {α β : Type*} (R : α → β → Prop) (n : ℕ) :
    ∀ (f : α → Fin n → α) (g : β → Fin n → β),
      (∀ i x y, R x y → R (f x i) (g y i)) →
      ∀ x y, R x y → R (Fin.foldl n f x) (Fin.foldl n g y) := by
  induction n with
  | zero => intro _ _ _ _ _ h; exact h
  | succ n ih =>
    intro f g hfg x y hxy
    simp only [Fin.foldl_succ]
    exact ih (fun a i => f a i.succ) (fun b i => g b i.succ)
      (fun i a b h => hfg i.succ a b h) _ _ (hfg 0 x y hxy)

/-- Restricting the row array preserves every scalar visible at the shorter prefix. -/
lemma evalScalars_restrRow {n a k : ℕ} (hak : a ≤ k) (G : Fin n → Row k) :
    ∀ j : Fin L, P.time j ≤ a →
      P.evalScalars (fun i => GenX.restrRow hak (G i)) j = P.evalScalars G j := by
  let R (t t' : Row L) := ∀ j : Fin L, P.time j ≤ a → t j = t' j
  change R _ _
  unfold Program.evalScalars
  apply foldl_preserves_relation R L
  · intro i x y hxy j hj
    by_cases hij : j = i
    · subst j
      have hprior : prior i x = prior i y := by
        funext l
        exact hxy (Fin.castLT l (l.isLt.trans i.isLt))
          ((P.ordered (show Fin.castLT l (l.isLt.trans i.isLt) ≤ i from l.isLt.le)).trans hj)
      simp only [dif_pos hj, dif_pos (hj.trans hak), Function.update_self, hprior] <;> rfl
    · by_cases hi : P.time i ≤ a
      · simp [hi, hi.trans hak, Function.update_of_ne hij, hxy j hj]
      · by_cases hik : P.time i ≤ k
        · simp [hi, hik, Function.update_of_ne hij, hxy j hj]
        · simp [hi, hik, hxy j hj]
  · exact fun _ _ => rfl

/-- A past input evaluated on a full array sees exactly the parameters computed at its own prefix. -/
lemma xin_eq_inputAt {n k : ℕ} (G : Fin n → Row k) (a : ℕ) (i : Fin n) :
    GenX.xin P.X G a i = P.inputAt a (G i) (P.evalScalars G) := by
  unfold GenX.xin Program.inputAt
  split_ifs with ha
  · change P.input a (GenX.restrRow ha (G i))
      (P.evalScalars (fun j => GenX.restrRow ha (G j))) =
      P.input a (GenX.restrRow ha (G i)) (P.evalScalars G)
    unfold Program.input
    apply congrArg (fun t => P.φ a (GenX.restrRow ha (G i),t))
    funext j
    exact evalScalars_restrRow ha G j.val j.property
  · rfl

end TensorEngine.BorelFeedback
