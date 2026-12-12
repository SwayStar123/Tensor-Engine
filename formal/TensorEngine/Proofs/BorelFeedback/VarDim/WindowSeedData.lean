import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveWindow
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarEvaluation

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- A seed uses the reference population scale even when the actual finite-width query
    uses a different normalizing width. -/
def windowSeedGate (P : Program C M L) (p : Scales) {k : ℕ} (a : ℕ) (u : Row k × Row L) : ℝ :=
  if h : a ≤ k then p.σ a * P.gate a (GenX.restrRow h u.1) u.2 else 0

lemma windowSeedGate_population (a : ℕ) (u : Row k) :
    windowSeedGate P p a (u,(P.pop p k).θ) = inp p.σ (P.freeze p) k a u := by
  by_cases ha : a ≤ k
  · rw [frozen_window_inputAt p ha]
    simp [windowSeedGate,ha]
  · simp [windowSeedGate,inp,ha]

/-- The seed tuple comprises both retained Grams, same/cross regressors and the opposite fourth moment. -/
def SeedTests (P : Program C M L) (p : Scales) (k : ℕ) : Set (C × (Row k × Row L → ℝ)) :=
  let X := P.keep p k (cls P.mat P.tr k)
  let U := P.keep p k (oppClass P.mat P.tr k)
  let x := windowSeedGate (k := k) P p
  {t | (t.1 = P.inputClass k ∧
    ((∃ a ∈ insert k X, ∃ b ∈ insert k X, t.2 = fun u => x a u * x b u) ∨
     (∃ a ∈ U, ∃ b ∈ insert k X, t.2 = fun u => eg u.1 a * x b u))) ∨
    (t.1 = P.outputClass k ∧
    ((∃ a ∈ U, ∃ b ∈ U, t.2 = fun u => x a u * x b u) ∨
      t.2 = fun u => (∑ a ∈ U, x a u ^ 2) ^ 2))}

/-- The same frozen seed means and rate constants work for each execution family. -/
def FamilySeedRates (P : Program C M L) (v : Convention) (p : Scales)
    (D : WindowFamily C L) (q : StagePolicy L) (k : ℕ) : Prop :=
  ∀ t ∈ SeedTests P p k, ∀ ε > (0 : ℝ), familyResRate D (fun z =>
    familyRestrict (P := P) (p := p) (v := v) D q z k ∩
      {E | ε ≤ |winAvg ((D.profile z).1 t.1) (fun i =>
        let G := familyResampled (P := P) (v := v) D z E
        t.2 (G i, P.scalarsWith (D.profile z) (D.seed z) G)) -
        ∫ u, t.2 (u, (P.pop p k).θ) ∂(P.pop p k).law|})

abbrev SeedRates (P : Program C M L) (v : Convention) (p : Scales)
    (F : Filter (PosProfile C)) := FamilySeedRates P v p (WindowFamily.fixed (L := L) F)

end TensorEngine.BorelFeedback.VarDim
