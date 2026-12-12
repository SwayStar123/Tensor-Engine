import TensorEngine.Proofs.BorelFeedback.Program

noncomputable section

namespace TensorEngine.BorelFeedback

open MeasureTheory TensorEngine.Programs
open TensorEngine.Programs.Measurable (winAvg)

variable {M L : ℕ} {P : Program M L}

/-- Process a prefix of the scalar indices, updating a visible coordinate at most once. -/
def triangularScalarFold (ok : Fin L → Prop) [DecidablePred ok]
    (F : Fin L → Row L → ℝ) (t : Row L) (n : ℕ) (hn : n ≤ L) : Row L :=
  Fin.foldl n (fun v j => if ok (j.castLE hn) then
    Function.update v (j.castLE hn) (F (j.castLE hn) v) else v) t

/-- The values written by a triangular update may be evaluated on the final vector. -/
lemma triangularScalarFold_reads (ok : Fin L → Prop) [DecidablePred ok]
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

private def empiricalRhs (P : Program M L) {N k : ℕ} (active : Fin L → ℕ)
    (mask : Fin L → Row k → Row k) (seed : Fin L → Option ℝ) (G : Fin N → Row k) (j : Fin L) (v : Row L) : ℝ :=
  if h : P.time j ≤ k then
    match seed j with
    | some a => a
    | none => match P.scalar j with
      | .map Φ => Φ (prior j v)
      | .moment ψ => winAvg (active j) fun i =>
          ψ (GenX.restrRow h (mask j (G i)), prior j v)
  else 0

private lemma windowScalarFold (P : Program M L) {N k : ℕ} (active : Fin L → ℕ)
    (mask : Fin L → Row k → Row k) (seed : Fin L → Option ℝ) (G : Fin N → Row k) :
    P.sampleFold active mask seed G = triangularScalarFold (fun j => P.time j ≤ k)
      (empiricalRhs P active mask seed G) 0 L le_rfl := by
  unfold Program.sampleFold triangularScalarFold
  congr 1
  funext t j
  by_cases hj : P.time j ≤ k <;> simp [empiricalRhs,hj] <;> rfl

private lemma empiricalRhs_causal (P : Program M L) {N k : ℕ} (active : Fin L → ℕ)
    (mask : Fin L → Row k → Row k) (seed : Fin L → Option ℝ) (G : Fin N → Row k) (j : Fin L) (x y : Row L)
    (h : ∀ i : Fin L, i < j → x i = y i) :
    empiricalRhs P active mask seed G j x = empiricalRhs P active mask seed G j y := by
  have he : prior j x = prior j y := by
    funext i
    exact h (Fin.castLT i (i.isLt.trans j.isLt)) i.isLt
  simp only [empiricalRhs,he]

/-- The value of a computed scalar uses only its earlier scalars of the final empirical vector. -/
lemma sampleFold_instruction {N k : ℕ} (active : Fin L → ℕ)
    (mask : Fin L → Row k → Row k) (seed : Fin L → Option ℝ) (G : Fin N → Row k) (j : Fin L) (hj : P.time j ≤ k) :
    P.sampleFold active mask seed G j = match seed j with
      | some a => a
      | none => match P.scalar j with
        | .map Φ => Φ (prior j (P.sampleFold active mask seed G))
        | .moment ψ => winAvg (active j) fun i =>
            ψ (GenX.restrRow hj (mask j (G i)), prior j (P.sampleFold active mask seed G)) := by
  have h := (triangularScalarFold_reads (fun i => P.time i ≤ k) (empiricalRhs P active mask seed G) 0
    (empiricalRhs_causal P active mask seed G) L le_rfl).1 j j.isLt hj
  rw [← windowScalarFold P active mask seed G] at h
  simpa only [empiricalRhs,dite_eq_left hj] using h

lemma sampleFold_future_zero {N k : ℕ} (active : Fin L → ℕ)
    (mask : Fin L → Row k → Row k) (seed : Fin L → Option ℝ) (G : Fin N → Row k) (j : Fin L) (hj : k < P.time j) :
    P.sampleFold active mask seed G j = 0 := by
  have h := (triangularScalarFold_reads (fun i => P.time i ≤ k) (empiricalRhs P active mask seed G) 0
    (empiricalRhs_causal P active mask seed G) L le_rfl).2 j (Or.inr (not_le_of_gt hj))
  rw [← windowScalarFold P active mask seed G] at h
  exact h

private def populationRhs (P : Program M L) {k : ℕ} (mask : Fin L → Row k → Row k) (μ : Measure (Row k))
    (j : Fin L) (v : Row L) : ℝ :=
  if h : P.time j = k then
    match P.scalar j with
    | .map Φ => Φ (prior j v)
    | .moment ψ => ∫ u, ψ (GenX.restrRow h.le (mask j u), prior j v) ∂μ
  else 0

private lemma populationScalarFold (P : Program M L) {k : ℕ} (mask : Fin L → Row k → Row k)
    (μ : Measure (Row k)) (t : Row L) :
    P.lawFold mask (fun _ => none) μ t =
      triangularScalarFold (fun j => P.time j = k) (populationRhs P mask μ) t L le_rfl := by
  unfold Program.lawFold triangularScalarFold
  congr 1
  funext x j
  by_cases hj : P.time j = k <;> simp [populationRhs,hj] <;> rfl

private lemma populationRhs_causal (P : Program M L) {k : ℕ} (mask : Fin L → Row k → Row k) (μ : Measure (Row k))
    (j : Fin L) (x y : Row L) (h : ∀ i : Fin L, i < j → x i = y i) :
    populationRhs P mask μ j x = populationRhs P mask μ j y := by
  have he : prior j x = prior j y := by
    funext i
    exact h (Fin.castLT i (i.isLt.trans j.isLt)) i.isLt
  simp only [populationRhs,he]

lemma lawFold_instruction {k : ℕ} (mask : Fin L → Row k → Row k) (μ : Measure (Row k)) (t : Row L)
    (j : Fin L) (hj : P.time j = k) :
    P.lawFold mask (fun _ => none) μ t j = match P.scalar j with
    | .map Φ => Φ (prior j (P.lawFold mask (fun _ => none) μ t))
    | .moment ψ => ∫ u, ψ (GenX.restrRow hj.le (mask j u),
        prior j (P.lawFold mask (fun _ => none) μ t)) ∂μ := by
  have h := (triangularScalarFold_reads (fun i => P.time i = k) (populationRhs P mask μ) t
    (populationRhs_causal P mask μ) L le_rfl).1 j j.isLt hj
  rw [← populationScalarFold P mask μ t] at h
  simpa only [populationRhs,dite_eq_left hj] using h

lemma lawFold_other_time {k : ℕ} (mask : Fin L → Row k → Row k) (μ : Measure (Row k)) (t : Row L)
    (j : Fin L) (hj : P.time j ≠ k) : P.lawFold mask (fun _ => none) μ t j = t j := by
  have h := (triangularScalarFold_reads (fun i => P.time i = k) (populationRhs P mask μ) t
    (populationRhs_causal P mask μ) L le_rfl).2 j (Or.inr hj)
  rwa [← populationScalarFold P mask μ t] at h

/-- A visible empirical scalar satisfies its defining update with the final earlier scalars. -/
lemma evalScalars_instruction {n k : ℕ} (G : Fin n → Row k) (j : Fin L) (hj : P.time j ≤ k) :
    P.evalScalars G j = match P.scalar j with
    | .map Φ => Φ (prior j (P.evalScalars G))
    | .moment ψ => avg fun i => ψ (GenX.restrRow hj (G i), prior j (P.evalScalars G)) := by
  simpa only [Program.evalScalars,id_eq,avg] using
    sampleFold_instruction (P := P) (fun _ => n) (fun _ => id) (fun _ => none) G j hj

/-- Each scalar in a population block satisfies its defining update with the final earlier scalars. -/
lemma popScalars_instruction {k : ℕ} (μ : Measure (Row k)) (t : Row L) (j : Fin L) (hj : P.time j = k) :
    P.popScalars μ t j = match P.scalar j with
    | .map Φ => Φ (prior j (P.popScalars μ t))
    | .moment ψ => ∫ u, ψ (GenX.restrRow hj.le u, prior j (P.popScalars μ t)) ∂μ := by
  simpa only [Program.popScalars,id_eq] using
    lawFold_instruction (P := P) (fun _ => id) μ t j hj

lemma population_instruction {k : ℕ} (j : Fin L) (hj : P.time j = k) :
    (P.pop k).θ j = match P.scalar j with
    | .map Φ => Φ (prior j (P.pop k).θ)
    | .moment ψ => ∫ u, ψ (GenX.restrRow hj.le u, prior j (P.pop k).θ) ∂(P.pop k).law := by
  cases k <;>
    simp only [Program.pop, Program.evolve] <;> exact popScalars_instruction _ _ j hj

end TensorEngine.BorelFeedback
