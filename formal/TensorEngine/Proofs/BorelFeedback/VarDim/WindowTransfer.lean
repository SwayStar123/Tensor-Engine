import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeeds

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- Propagate scalar moments in their own windows after the next G-coordinate is available. -/
lemma active_scalar_block (h : Valid P p q K) (hk : k < K)
    (hs : Invariant P v p F q k) (S : WindowSupport P v p F q (k+1))
    (hr : Reconstruction P v p F q S) (ht : ReducedRates P v p F q (k+1)) :
    ScalarRates P v p F q (k+1) := by
  sorry

end TensorEngine.BorelFeedback.VarDim
