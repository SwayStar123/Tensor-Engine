import TensorEngine.Proofs.BorelFeedback.VarDim.Model

open Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open TensorEngine.Programs TensorEngine.Programs.Measurable
open VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L : ℕ}
variable {P : Program C M L}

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

private def empiricalRhs (P : Program C M L) (n : PosProfile C) (seed : Fin L → Option ℝ)
    {N k : ℕ} (G : Fin N → Row k) (j : Fin L) (v : Row L) : ℝ :=
  if h : P.time j ≤ k then
    match seed j with
    | some a => a
    | none => match P.scalar j with
      | .map Φ => Φ (prior j v)
      | .moment ψ => winAvg (n.1 (P.momentClass j)) fun i =>
          ψ (GenX.restrRow h (P.mask (P.momentClass j) (G i)), prior j v)
  else 0

private lemma windowScalarFold (P : Program C M L) (n : PosProfile C) (seed : Fin L → Option ℝ)
    {N k : ℕ} (G : Fin N → Row k) :
    P.scalarsWith n seed G = triangularScalarFold (fun j => P.time j ≤ k) (empiricalRhs P n seed G) 0 L le_rfl := by
  unfold Program.scalarsWith triangularScalarFold
  congr 1
  funext t j
  by_cases hj : P.time j ≤ k <;> simp [empiricalRhs,hj] <;> rfl

private lemma empiricalRhs_causal (P : Program C M L) (n : PosProfile C) (seed : Fin L → Option ℝ)
    {N k : ℕ} (G : Fin N → Row k) (j : Fin L) (x y : Row L)
    (h : ∀ i : Fin L, i < j → x i = y i) :
    empiricalRhs P n seed G j x = empiricalRhs P n seed G j y := by
  have he : prior j x = prior j y := by
    funext i
    exact h (Fin.castLT i (i.isLt.trans j.isLt)) i.isLt
  simp only [empiricalRhs,he]

/-- The value of a computed scalar uses only its earlier scalars of the final empirical vector. -/
lemma windowScalars_instruction (n : PosProfile C) (seed : Fin L → Option ℝ)
    {N k : ℕ} (G : Fin N → Row k) (j : Fin L) (hj : P.time j ≤ k) :
    P.scalarsWith n seed G j = match seed j with
      | some a => a
      | none => match P.scalar j with
        | .map Φ => Φ (prior j (P.scalarsWith n seed G))
        | .moment ψ => winAvg (n.1 (P.momentClass j)) fun i =>
            ψ (GenX.restrRow hj (P.mask (P.momentClass j) (G i)), prior j (P.scalarsWith n seed G)) := by
  have h := (triangularScalarFold_reads (fun i => P.time i ≤ k) (empiricalRhs P n seed G) 0
    (empiricalRhs_causal P n seed G) L le_rfl).1 j j.isLt hj
  rw [← windowScalarFold P n seed G] at h
  simpa only [empiricalRhs,dite_eq_left hj] using h

lemma windowScalars_future_zero (n : PosProfile C) (seed : Fin L → Option ℝ)
    {N k : ℕ} (G : Fin N → Row k) (j : Fin L) (hj : k < P.time j) :
    P.scalarsWith n seed G j = 0 := by
  have h := (triangularScalarFold_reads (fun i => P.time i ≤ k) (empiricalRhs P n seed G) 0
    (empiricalRhs_causal P n seed G) L le_rfl).2 j (Or.inr (not_le_of_gt hj))
  rw [← windowScalarFold P n seed G] at h
  exact h

private def populationRhs (P : Program C M L) {k : ℕ} (μ : Measure (Row k))
    (j : Fin L) (v : Row L) : ℝ :=
  if h : P.time j = k then
    match P.scalar j with
    | .map Φ => Φ (prior j v)
    | .moment ψ => ∫ u, ψ (GenX.restrRow h.le (P.mask (P.momentClass j) u), prior j v) ∂μ
  else 0

private lemma populationScalarFold (P : Program C M L) {k : ℕ} (μ : Measure (Row k)) (t : Row L) :
    P.momentBlock μ t (fun _ => none) =
      triangularScalarFold (fun j => P.time j = k) (populationRhs P μ) t L le_rfl := by
  unfold Program.momentBlock triangularScalarFold
  congr 1
  funext x j
  by_cases hj : P.time j = k <;> simp [populationRhs,hj] <;> rfl

private lemma populationRhs_causal (P : Program C M L) {k : ℕ} (μ : Measure (Row k))
    (j : Fin L) (x y : Row L) (h : ∀ i : Fin L, i < j → x i = y i) :
    populationRhs P μ j x = populationRhs P μ j y := by
  have he : prior j x = prior j y := by
    funext i
    exact h (Fin.castLT i (i.isLt.trans j.isLt)) i.isLt
  simp only [populationRhs,he]

private lemma momentBlock_instruction {k : ℕ} (μ : Measure (Row k)) (t : Row L)
    (j : Fin L) (hj : P.time j = k) :
    P.momentBlock μ t (fun _ => none) j = match P.scalar j with
    | .map Φ => Φ (prior j (P.momentBlock μ t (fun _ => none)))
    | .moment ψ => ∫ u, ψ (GenX.restrRow hj.le (P.mask (P.momentClass j) u),
        prior j (P.momentBlock μ t (fun _ => none))) ∂μ := by
  have h := (triangularScalarFold_reads (fun i => P.time i = k) (populationRhs P μ) t
    (populationRhs_causal P μ) L le_rfl).1 j j.isLt hj
  rw [← populationScalarFold P μ t] at h
  simpa only [populationRhs,dite_eq_left hj] using h

private lemma momentBlock_other_time {k : ℕ} (μ : Measure (Row k)) (t : Row L)
    (j : Fin L) (hj : P.time j ≠ k) : P.momentBlock μ t (fun _ => none) j = t j := by
  have h := (triangularScalarFold_reads (fun i => P.time i = k) (populationRhs P μ) t
    (populationRhs_causal P μ) L le_rfl).2 j (Or.inr hj)
  rwa [← populationScalarFold P μ t] at h

/-- A population scalar satisfies its defining map or its own class-window population integral. -/
lemma windowPopulation_instruction (p : Scales) {k : ℕ} (j : Fin L) (hj : P.time j = k) :
    (P.pop p k).θ j = match P.scalar j with
    | .map Φ => Φ (prior j (P.pop p k).θ)
    | .moment ψ => ∫ u, ψ (GenX.restrRow hj.le (P.mask (P.momentClass j) u),
        prior j (P.pop p k).θ) ∂(P.pop p k).law := by
  cases k <;>
    simp only [Program.pop, Program.popWith] <;> exact momentBlock_instruction _ _ j hj

lemma windowPopulation_earlier_slot (p : Scales) {k : ℕ} (j : Fin L) (hj : P.time j ≤ k) :
    (P.pop p (k+1)).θ j = (P.pop p k).θ j := by
  simp only [Program.pop,Program.popWith]
  exact momentBlock_other_time _ _ j (Nat.ne_of_lt (hj.trans_lt (Nat.lt_succ_self k)))

/-- Computed scalar slots survive every further population update. -/
lemma windowPopulation_slot_preserved (p : Scales) {a k : ℕ} (hak : a ≤ k) (j : Fin L)
    (hj : P.time j ≤ a) : (P.pop p k).θ j = (P.pop p a).θ j := by
  induction k with
  | zero =>
    have ha : a = 0 := Nat.eq_zero_of_le_zero hak
    subst a
    rfl
  | succ k ih =>
    by_cases ha : a ≤ k
    · exact (windowPopulation_earlier_slot p j (hj.trans ha)).trans (ih ha)
    · have hk : a = k+1 := by omega
      subst a
      rfl

/-- Frozen gates at earlier stages may be evaluated with the longer population scalar vector. -/
lemma frozen_window_inputAt (p : Scales) {a k : ℕ} (ha : a ≤ k) (u : Row k) :
    inp p.σ (P.freeze p) k a u = p.σ a * P.gate a (GenX.restrRow ha u) (P.pop p k).θ := by
  simp only [inp,dite_eq_left ha,Program.freeze]
  congr 1
  unfold Program.gate BorelFeedback.Program.input
  apply congrArg (fun t => P.φ a (P.mask (P.inputClass a) (GenX.restrRow ha u),t))
  funext j
  exact (windowPopulation_slot_preserved p ha j.val j.property).symm

lemma windowPopulation_future_zero (p : Scales) {k : ℕ} (j : Fin L) (hj : k < P.time j) :
    (P.pop p k).θ j = 0 := by
  induction k with
  | zero =>
    simp only [Program.pop,Program.popWith]
    exact momentBlock_other_time _ _ j hj.ne'
  | succ k ih =>
    simp only [Program.pop,Program.popWith]
    exact (momentBlock_other_time _ _ j hj.ne').trans (ih (Nat.lt_of_succ_lt hj))

end TensorEngine.BorelFeedback.VarDim
