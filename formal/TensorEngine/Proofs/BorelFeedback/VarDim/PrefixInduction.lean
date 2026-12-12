import TensorEngine.Proofs.BorelFeedback.VarDim.UniformRates

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- The shared prefix induction, uniform for nearby stage-zero seeds against one frozen population. -/
lemma active_prefix_induction_uniform {J : Finset (Fin L)} {B : Set (Row L)} {x₀ : Row L}
    (hB : IsCompact B) (hx₀ : x₀ ∈ B) (hseed : InitialSeedSlots P J x₀)
    (h : Valid P p q K) (hl : ActiveLimits P v p F K) :
    ∀ k ≤ K, FamilyInvariant (D := WindowFamily.seeded F J B x₀) (P := P) (v := v) (p := p)
      (fun _ => PolyBounded) q k := by
  sorry

end TensorEngine.BorelFeedback.VarDim
