import TensorEngine.Proofs.BorelFeedback.ScalarInstructions
import TensorEngine.Proofs.BorelFeedback.VarDim.Model

open Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open TensorEngine.Programs TensorEngine.Programs.Measurable
open VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L : ℕ}
variable {P : Program C M L}

/-- The value of a computed scalar uses only its earlier scalars of the final empirical vector. -/
lemma windowScalars_instruction (n : PosProfile C) (seed : Fin L → Option ℝ)
    {N k : ℕ} (G : Fin N → Row k) (j : Fin L) (hj : P.time j ≤ k) :
    P.scalarsWith n seed G j = match seed j with
      | some a => a
      | none => match P.scalar j with
        | .map Φ => Φ (prior j (P.scalarsWith n seed G))
        | .moment ψ => winAvg (n.1 (P.momentClass j)) fun i =>
            ψ (GenX.restrRow hj (P.mask (P.momentClass j) (G i)), prior j (P.scalarsWith n seed G)) := by
  have h := sampleFold_instruction (P := P.toProgram) (fun j => n.1 (P.momentClass j))
    (fun j => P.mask (P.momentClass j)) seed G j hj
  cases hs : seed j <;> cases ht : P.scalar j <;> simpa only [hs,ht,Program.scalarsWith] using h

lemma windowScalars_future_zero (n : PosProfile C) (seed : Fin L → Option ℝ)
    {N k : ℕ} (G : Fin N → Row k) (j : Fin L) (hj : k < P.time j) :
    P.scalarsWith n seed G j = 0 := by
  exact sampleFold_future_zero (P := P.toProgram) (fun j => n.1 (P.momentClass j))
    (fun j => P.mask (P.momentClass j)) seed G j hj

private lemma momentBlock_instruction {k : ℕ} (μ : Measure (Row k)) (t : Row L)
    (j : Fin L) (hj : P.time j = k) :
    P.momentBlock μ t (fun _ => none) j = match P.scalar j with
    | .map Φ => Φ (prior j (P.momentBlock μ t (fun _ => none)))
    | .moment ψ => ∫ u, ψ (GenX.restrRow hj.le (P.mask (P.momentClass j) u),
        prior j (P.momentBlock μ t (fun _ => none))) ∂μ := by
  have h := lawFold_instruction (P := P.toProgram) (fun j => P.mask (P.momentClass j)) μ t j hj
  cases hs : P.scalar j <;> simpa only [hs,Program.momentBlock] using h

private lemma momentBlock_other_time {k : ℕ} (μ : Measure (Row k)) (t : Row L)
    (j : Fin L) (hj : P.time j ≠ k) : P.momentBlock μ t (fun _ => none) j = t j := by
  exact lawFold_other_time (P := P.toProgram) (fun j => P.mask (P.momentClass j)) μ t j hj

/-- A population scalar satisfies its defining map or its own class-window population integral. -/
lemma windowPopulation_instruction (p : Scales) {k : ℕ} (j : Fin L) (hj : P.time j = k) :
    (P.pop p k).θ j = match P.scalar j with
    | .map Φ => Φ (prior j (P.pop p k).θ)
    | .moment ψ => ∫ u, ψ (GenX.restrRow hj.le (P.mask (P.momentClass j) u),
        prior j (P.pop p k).θ) ∂(P.pop p k).law := by
  cases k <;>
    simp only [Program.pop, Program.popWith, BorelFeedback.Program.evolve] <;> exact momentBlock_instruction _ _ j hj

lemma windowPopulation_earlier_slot (p : Scales) {k : ℕ} (j : Fin L) (hj : P.time j ≤ k) :
    (P.pop p (k+1)).θ j = (P.pop p k).θ j := by
  simp only [Program.pop,Program.popWith, BorelFeedback.Program.evolve]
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
    simp only [Program.pop,Program.popWith, BorelFeedback.Program.evolve]
    exact momentBlock_other_time _ _ j hj.ne'
  | succ k ih =>
    simp only [Program.pop,Program.popWith, BorelFeedback.Program.evolve]
    exact (momentBlock_other_time _ _ j hj.ne').trans (ih (Nat.lt_of_succ_lt hj))

end TensorEngine.BorelFeedback.VarDim
