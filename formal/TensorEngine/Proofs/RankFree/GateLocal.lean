import TensorEngine.Proofs.RankFree.AdmissionDefs

open Finset MeasureTheory
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Agreement at every genuinely read coordinate gives equality of a finite kernel. -/
lemma eq_of_read_coords {a : ℕ} (f : Row a → ℝ) (u v : Row a)
    (h : ∀ j : Fin a, (∃ x y, f x ≠ f (Function.update x j y)) → u j = v j) :
    f u = f v := by
  classical
  let setVal (s : Finset (Fin a)) : Row a := fun j => if j ∈ s then v j else u j
  have hs (s : Finset (Fin a)) : f (setVal s) = f u := by
    induction s using Finset.induction_on with
    | empty => simp [setVal]
    | insert j s hj ih =>
      have hu : setVal (insert j s) = Function.update (setVal s) j (v j) := by
        funext i
        by_cases hi : i = j
        · subst i
          simp [setVal]
        · simp [setVal, hi, Function.update_of_ne hi]
      rw [hu]
      have he : f (setVal s) = f (Function.update (setVal s) j (v j)) := by
        by_contra hn
        have hv := h j ⟨setVal s, v j, hn⟩
        have hself : setVal s j = v j := by simpa [setVal, hj] using hv
        rw [← hself, Function.update_eq_self] at hn
        exact hn rfl
      rw [← he, ih]
  simpa [setVal] using (hs Finset.univ).symm

lemma kernel_eq_of_reads {a b : ℕ} (f : Kernel a b) (u v : Row a) (θ η : Row b)
    (hu : ∀ j : Fin a, reads f j false → u j = v j)
    (hθ : ∀ j : Fin b, reads f j true → θ j = η j) : f (u, θ) = f (v, η) := by
  calc
    f (u, θ) = f (v, θ) := eq_of_read_coords (fun x => f (x, θ)) u v fun j hj => by
      obtain ⟨x, y, h⟩ := hj
      exact hu j ⟨j, rfl, x, θ, y, h⟩
    _ = f (v, η) := eq_of_read_coords (fun x => f (v, x)) θ η fun j hj => by
      obtain ⟨x, y, h⟩ := hj
      exact hθ j ⟨j, rfl, v, x, y, h⟩

variable {M K L : ℕ} (P : Program M K L)

/-- With only row coordinate t changed, scalars not reachable from it are unchanged. -/
lemma emp_eq_of_no_read_path {k n t : ℕ} (G H : Fin n → Row k)
    (hrow : ∀ i (j : Fin k), j.val ≠ t → G i j = H i j) (l : ℕ)
    (hpath : ¬ Relation.TransGen P.edge (.inl t) (.inr l)) :
    P.emp G l = P.emp H l := by
  induction l using Nat.strong_induction_on with
  | h l ih =>
    rw [Program.emp, Program.scalars, Program.emp, Program.scalars]
    by_cases hl : l < count L P.stage k
    · rw [ite_eq_left hl, ite_eq_left hl]
      have hprev (j : Fin l) (hj : P.edge (.inr j.val) (.inr l)) :
          P.emp G j = P.emp H j :=
        ih j j.isLt (fun h => hpath (Relation.TransGen.tail h hj))
      cases he : P.scalar l with
      | inl f =>
        simp only [he]
        change avg (fun i => f (read (G i) (P.stage l), fun j => P.emp G j)) =
          avg (fun i => f (read (H i) (P.stage l), fun j => P.emp H j))
        congr 1
        funext i
        apply kernel_eq_of_reads
        · intro j hj
          have hne : (j : ℕ) ≠ t := by
            intro hh
            apply hpath
            apply Relation.TransGen.single
            simpa [Program.edge, he, hh] using hj
          by_cases hjk : (j : ℕ) < k
          · simpa only [read, eg, dite_eq_left hjk] using hrow i ⟨j, hjk⟩ hne
          · simp only [read, eg, dite_eq_right hjk]
        · intro j hj
          exact hprev j (by simpa [Program.edge, he] using hj)
      | inr f =>
        simp only [he]
        change f (fun j => P.emp G j) = f (fun j => P.emp H j)
        apply eq_of_read_coords
        intro j hj
        obtain ⟨a, b, hb⟩ := hj
        apply hprev j
        simp only [Program.edge, Sum.elim_inr, Sum.isRight_inr, he, reads, ite_eq_left (by decide : true = true)]
        exact ⟨j, rfl, Fin.elim0, a, b, hb⟩
    · rw [ite_eq_right hl, ite_eq_right hl]

/-- An input at use k is unchanged when its read rows and reachable scalars are unchanged. -/
lemma gate_eq_of_omitted_coordinate {k n t : ℕ} (G H : Fin n → Row k)
    (hrow : ∀ i (j : Fin k), j.val ≠ t → G i j = H i j)
    (hgate : ¬ reads (P.φ k) t false)
    (hscalar : ∀ j, P.edge (.inr j) (.inl k) → ¬ Relation.TransGen P.edge (.inl t) (.inr j))
    (i : Fin n) :
    P.φ k (G i, fun l => P.emp G l) = P.φ k (H i, fun l => P.emp H l) := by
  apply kernel_eq_of_reads
  · intro j hj
    apply hrow i j
    intro h
    exact hgate (by simpa [h] using hj)
  · intro j hj
    apply emp_eq_of_no_read_path P G H hrow
    apply hscalar
    simpa [Program.edge] using hj

end TensorEngine.Programs.RankFree
