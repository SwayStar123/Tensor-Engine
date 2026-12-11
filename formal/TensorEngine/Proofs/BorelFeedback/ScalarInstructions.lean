-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Program

noncomputable section

namespace TensorEngine.BorelFeedback

open MeasureTheory TensorEngine.Programs

variable {M L : ℕ} {P : Program M L}

/-- Process a prefix of the scalar indices, updating a visible coordinate at most once. -/
private def triangularScalarFold (ok : Fin L → Prop) [DecidablePred ok]
    (F : Fin L → Row L → ℝ) (t : Row L) (n : ℕ) (hn : n ≤ L) : Row L :=
  Fin.foldl n (fun v j => if ok (j.castLE hn) then
    Function.update v (j.castLE hn) (F (j.castLE hn) v) else v) t

/-- The values written by a triangular update may be evaluated on the final vector. -/
private lemma triangularScalarFold_reads (ok : Fin L → Prop) [DecidablePred ok]
    (F : Fin L → Row L → ℝ) (t : Row L)
    (hF : ∀ i (x y : Row L), (∀ j : Fin L, j < i → x j = y j) → F i x = F i y) :
    ∀ (n : ℕ) (hn : n ≤ L),
      let v := triangularScalarFold ok F t n hn
      (∀ i : Fin L, i.val < n → ok i → v i = F i v) ∧
        (∀ i : Fin L, (n ≤ i.val ∨ ¬ ok i) → v i = t i) := by
  intro n
  induction n with
  | zero =>
    intro hn
    exact ⟨fun i hi => (Nat.not_lt_zero _ hi).elim, fun _ _ => rfl⟩
  | succ n ih =>
    intro hn
    let j : Fin L := ⟨n, hn⟩
    let v := triangularScalarFold ok F t n (Nat.le_of_succ_le hn)
    have hOld := ih (Nat.le_of_succ_le hn)
    have he : triangularScalarFold ok F t (n+1) hn =
        if ok j then Function.update v j (F j v) else v := by
      unfold triangularScalarFold
      rw [Fin.foldl_succ_last]
      rfl
    dsimp only
    rw [he]
    by_cases hj : ok j
    · rw [if_pos hj]
      refine ⟨?_,?_⟩
      · intro i hi hoi
        have hv : F i (Function.update v j (F j v)) = F i v := by
          apply hF
          intro a ha
          have hn' : a ≠ j := by
            intro hEq
            have hval := congrArg Fin.val hEq
            change a.val = n at hval
            have hal : a.val < i.val := ha
            omega
          simp [Function.update_of_ne hn']
        rw [hv]
        by_cases hi' : i = j
        · subst i
          simp
        · rw [Function.update_of_ne hi']
          apply hOld.1 _ _ hoi
          have hn' : i.val ≠ n := fun h => hi' (Fin.ext h)
          omega
      · intro i hi
        have hi' : i ≠ j := by
          intro heq
          subst i
          rcases hi with ha|ha
          · exact (Nat.not_succ_le_self n) ha
          · exact ha hj
        rw [Function.update_of_ne hi']
        exact hOld.2 _ (hi.imp (Nat.le_of_succ_le) id)
    · rw [if_neg hj]
      refine ⟨?_,fun i hi => hOld.2 _ (hi.imp Nat.le_of_succ_le id)⟩
      intro i hi hoi
      apply hOld.1 _ _ hoi
      have hn' : i.val ≠ n := fun heq => hj ((Fin.ext heq : i=j) ▸ hoi)
      omega

private def empiricalScalarRhs (P : Program M L) {n k : ℕ} (G : Fin n → Row k)
    (j : Fin L) (v : Row L) : ℝ :=
  if h : P.time j ≤ k then
    match P.scalar j with
    | .map Φ => Φ (prior j v)
    | .moment ψ => avg fun i => ψ (GenX.restrRow h (G i), prior j v)
  else 0

private lemma empiricalScalarFold (P : Program M L) {n k : ℕ} (G : Fin n → Row k) :
    P.evalScalars G = triangularScalarFold (fun j => P.time j ≤ k) (empiricalScalarRhs P G) 0 L le_rfl := by
  unfold Program.evalScalars triangularScalarFold
  congr 1
  funext t j
  by_cases hj : P.time j ≤ k <;> simp [empiricalScalarRhs,hj] <;> rfl

private lemma empiricalScalarRhs_causal (P : Program M L) {n k : ℕ} (G : Fin n → Row k)
    (j : Fin L) (x y : Row L) (h : ∀ i : Fin L, i < j → x i = y i) :
    empiricalScalarRhs P G j x = empiricalScalarRhs P G j y := by
  have he : prior j x = prior j y := by
    funext i
    exact h (Fin.castLT i (i.isLt.trans j.isLt)) i.isLt
  simp only [empiricalScalarRhs,he]

/-- A visible empirical scalar satisfies its defining update with the final earlier scalars. -/
lemma evalScalars_instruction {n k : ℕ} (G : Fin n → Row k) (j : Fin L) (hj : P.time j ≤ k) :
    P.evalScalars G j = match P.scalar j with
    | .map Φ => Φ (prior j (P.evalScalars G))
    | .moment ψ => avg fun i => ψ (GenX.restrRow hj (G i), prior j (P.evalScalars G)) := by
  have h := (triangularScalarFold_reads (fun i => P.time i ≤ k) (empiricalScalarRhs P G) 0
    (empiricalScalarRhs_causal P G) L le_rfl).1 j j.isLt hj
  rw [← empiricalScalarFold P G] at h
  simpa only [empiricalScalarRhs,dite_eq_left hj] using h

lemma evalScalars_future_zero {n k : ℕ} (G : Fin n → Row k) (j : Fin L) (hj : k < P.time j) :
    P.evalScalars G j = 0 := by
  have h := (triangularScalarFold_reads (fun i => P.time i ≤ k) (empiricalScalarRhs P G) 0
    (empiricalScalarRhs_causal P G) L le_rfl).2 j (Or.inr (not_le_of_gt hj))
  rw [← empiricalScalarFold P G] at h
  exact h

private def populationScalarRhs (P : Program M L) {k : ℕ} (μ : Measure (Row k))
    (j : Fin L) (v : Row L) : ℝ :=
  if h : P.time j = k then
    match P.scalar j with
    | .map Φ => Φ (prior j v)
    | .moment ψ => ∫ u, ψ (GenX.restrRow h.le u, prior j v) ∂μ
  else 0

private lemma populationScalarFold (P : Program M L) {k : ℕ} (μ : Measure (Row k)) (t : Row L) :
    P.popScalars μ t =
      triangularScalarFold (fun j => P.time j = k) (populationScalarRhs P μ) t L le_rfl := by
  unfold Program.popScalars triangularScalarFold
  congr 1
  funext x j
  by_cases hj : P.time j = k <;> simp [populationScalarRhs,hj] <;> rfl

private lemma populationScalarRhs_causal (P : Program M L) {k : ℕ} (μ : Measure (Row k))
    (j : Fin L) (x y : Row L) (h : ∀ i : Fin L, i < j → x i = y i) :
    populationScalarRhs P μ j x = populationScalarRhs P μ j y := by
  have he : prior j x = prior j y := by
    funext i
    exact h (Fin.castLT i (i.isLt.trans j.isLt)) i.isLt
  simp only [populationScalarRhs,he]

/-- Each scalar in a population block satisfies its defining update with the final earlier scalars. -/
lemma popScalars_instruction {k : ℕ} (μ : Measure (Row k)) (t : Row L) (j : Fin L) (hj : P.time j = k) :
    P.popScalars μ t j = match P.scalar j with
    | .map Φ => Φ (prior j (P.popScalars μ t))
    | .moment ψ => ∫ u, ψ (GenX.restrRow hj.le u, prior j (P.popScalars μ t)) ∂μ := by
  have h := (triangularScalarFold_reads (fun i => P.time i = k) (populationScalarRhs P μ) t
    (populationScalarRhs_causal P μ) L le_rfl).1 j j.isLt hj
  rw [← populationScalarFold P μ t] at h
  simpa only [populationScalarRhs,dite_eq_left hj] using h

lemma population_instruction {k : ℕ} (j : Fin L) (hj : P.time j = k) :
    (P.pop k).θ j = match P.scalar j with
    | .map Φ => Φ (prior j (P.pop k).θ)
    | .moment ψ => ∫ u, ψ (GenX.restrRow hj.le u, prior j (P.pop k).θ) ∂(P.pop k).law := by
  cases k <;>
    simp only [Program.pop] <;> exact popScalars_instruction _ _ j hj

end TensorEngine.BorelFeedback
