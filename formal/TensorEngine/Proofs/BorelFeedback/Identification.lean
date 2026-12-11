-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Population
import TensorEngine.Proofs.BorelFeedback.PopulationScalars
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded limLaw zRow)

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- The two kinds of scalar instruction in the frozen law's recursion. -/
def FrozenScalarRecursion (P : Program M L) (K : ℕ) : Prop :=
  ∀ j, let t := (P.pop K).θ
    t j = match P.scalar j with
      | .map Φ => Φ (prior j t)
      | .moment ψ => ∫ u, ψ (u, prior j t) ∂(limLaw P.mat P.tr 1 P.freeze 1 (P.time j))

private lemma foldl_preserves {α : Type*} {R : α → Prop} {n : ℕ}
    (f : α → Fin n → α) (h : ∀ t i, R t → R (f t i)) (x : α) (hx : R x) :
    R (Fin.foldl n f x) := by
  induction n generalizing x with
  | zero => exact hx
  | succ n ih =>
    rw [Fin.foldl_succ]
    exact ih (fun t i => f t i.succ) (fun t i => h t i.succ) _ (h x 0 hx)

private lemma popScalars_at_time (P : Program M L) (j : Fin L) (μ : Measure (Row (P.time j)))
    (initial : Row L) :
    let t := P.popScalars μ initial
    t j = match P.scalar j with
      | .map Φ => Φ (prior j t)
      | .moment ψ => ∫ u, ψ (u, prior j t) ∂μ := by
  let value (t : Row j.val) : ℝ := match P.scalar j with
    | .map Φ => Φ t
    | .moment ψ => ∫ u, ψ (u, t) ∂μ
  let f (t : Row L) (i : Fin L) : Row L :=
    if h : P.time i = P.time j then
      Function.update t i (match P.scalar i with
        | .map Φ => Φ (prior i t)
        | .moment ψ => ∫ u, ψ (GenX.restrRow h.le u, prior i t) ∂μ)
    else t
  let R (t : Row L) : Prop := t j = value (prior j t)
  change R (Fin.foldl L f initial)
  let n := j.val + 1
  let m := L - n
  have hn : n + m = L := Nat.add_sub_of_le j.isLt
  rw [Fin.foldl_congr hn.symm, Fin.foldl_add]
  apply foldl_preserves
  · intro t i ht
    let a : Fin L := (i.natAdd n).cast hn
    have ha : j.val < a.val := by
      change j.val < n + i.val
      dsimp [n]
      omega
    change R (f t a)
    by_cases hat : P.time a = P.time j
    · have haj : j ≠ a := fun e => (lt_irrefl a.val) (by simpa only [e] using ha)
      have he : prior j (f t a) = prior j t := by
        funext b
        have hba : (Fin.castLT b (b.isLt.trans j.isLt) : Fin L) ≠ a :=
          fun e => by
            have := congrArg Fin.val e
            change b.val = a.val at this
            omega
        simp [prior, f, hat, Function.update_of_ne hba]
      unfold R
      rw [he]
      simpa [f, hat, Function.update_of_ne haj] using ht
    · simpa only [f, dite_eq_right hat] using ht
  · rw [Fin.foldl_succ_last]
    have he : ((Fin.last j.val).castLE (Nat.le_add_right n m)).cast hn = j := by
      exact Fin.ext rfl
    rw [he]
    suffices ∀ t, R (f t j) from this _
    intro t
    have hprior : prior j (f t j) = prior j t := by
      funext i
      have hi : (Fin.castLT i (i.isLt.trans j.isLt) : Fin L) ≠ j :=
        fun e => i.isLt.ne (congrArg Fin.val e)
      simp [prior, f, Function.update_of_ne hi]
    unfold R
    rw [hprior]
    cases hs : P.scalar j <;> simp [f, value, hs] <;> rfl

lemma scalar_recursion_frozen (h : Standing P K) : FrozenScalarRecursion P K := by
  intro j
  have ht := h.time j
  have hj (i : Fin j.val) : P.time (Fin.castLT i (i.isLt.trans j.isLt)) ≤ P.time j :=
    P.ordered (by exact i.isLt.le)
  have hprior : prior j (P.pop K).θ = prior j (P.pop (P.time j)).θ := by
    funext i
    exact population_scalar_preserved P _ (hj i) ht
  simp only [population_scalar_preserved P j le_rfl ht, hprior, ← pop_eq_frozen h _ ht]
  have hpop (k : ℕ) : ∃ t, (P.pop k).θ = P.popScalars (P.pop k).law t := by
    cases k with
    | zero => exact ⟨0, rfl⟩
    | succ k => exact ⟨(P.pop k).θ, rfl⟩
  obtain ⟨t, ht'⟩ := hpop (P.time j)
  rw [ht']
  exact popScalars_at_time P j _ t

lemma frozen_tp3_law (h : Standing P K) :
    limLaw P.mat P.tr 1 P.freeze 1 K =
      (stdPi K).map (zRow P.mat P.tr 1 P.freeze 1 K) := by
  have hz : ∀ k ≤ K, zRow P.mat P.tr 1 (clipFrozen P K) 1 k = zRow P.mat P.tr 1 P.freeze 1 k := by
    intro k hk
    induction k with
    | zero => rfl
    | succ k ih =>
      simp only [zRow, ih (Nat.le_of_succ_le hk), limLaw_clipFrozen P K k (Nat.le_of_succ_le hk)]
      rw [stepRow_congr_prefix _ P.mat P.tr (f := clipFrozen P K) (g := P.freeze)
        (fun a ha => if_pos (ha.trans_lt hk))]
  rw [← limLaw_clipFrozen P K K le_rfl, Programs.Measurable.limLaw_eq_map_zRow (measurable_clipFrozen h), hz K le_rfl]

/-- Prop. 1.5: square law identification with the existing TP3 expected-partial (normal-equations) Z.
    The scalar continuity and Borel hypotheses on unfrozen code are unused in this identification. -/
theorem borel_feedback_identification (h : Standing P K) :
    (∀ k ≤ K, (P.pop k).law = limLaw P.mat P.tr 1 P.freeze 1 k) ∧
    (P.pop K).law = (stdPi K).map (zRow P.mat P.tr 1 P.freeze 1 K) ∧
    FrozenScalarRecursion P K :=
  ⟨pop_eq_frozen h, (pop_eq_frozen h K le_rfl).trans (frozen_tp3_law h), scalar_recursion_frozen h⟩

end TensorEngine.BorelFeedback
