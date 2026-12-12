import TensorEngine.Proofs.BorelFeedback.VarDim.TerminalWindowTransfer
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeedAdmission

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- All seed tails are instances of the one terminal transfer applied before narrowing the rank event. -/
lemma family_seed_rates {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    (h : Valid P p q K) (hk : k < K)
    (hs : FamilyInvariant (D := D) (P := P) (v := v) (p := p) (fun _ => PolyBounded) q k) :
    FamilySeedRates P v p D q k := by
  intro t ht ε hε
  have ht' := family_window_transfer hD h hk.le hs t.1 (active_seed_admitted h hk t ht)
  have he (u : Row k) (θ : Row L) : t.2 (P.mask t.1 u,θ) = t.2 (u,θ) :=
    congrFun (seed_class_mask t ht) (u,θ)
  simpa only [FamilyTerminalRows,Program.realLimit,he] using ht' ε hε

lemma active_seed_rates (h : Valid P p q K) (hk : k < K)
    (hs : Invariant P v p F q k) : SeedRates P v p F q k :=
  family_seed_rates fixed_window_rate_algebra h hk hs

end TensorEngine.BorelFeedback.VarDim
