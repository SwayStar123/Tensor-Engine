import TensorEngine.Proofs.BorelFeedback.G4
import TensorEngine.Proofs.BorelFeedback.C3Execution

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- Varying coefficients separate the exact classes; coded feedback defeats reduced exactness. -/
lemma oscillation_relation_witnesses :
    (∃ (Q : Program 1 1) (c : Coefficients 1), HybridHyp Q 2 ∅ c ∧ ¬ ConstantHyp Q 2) ∧
    (∃ Q : Program 1 4, Standing Q 3 ∧ Q.integrands 3 (fun _ F => Q.osc F) ∧
      Q.pivot 1 = 0 ∧ ∀ c : Coefficients 4, ¬ Q.exact ∅ c 1) := by
  obtain ⟨q, Φ, _, _, h, hi, _, hz, hn, _, _, _⟩ := counterexample_c3
  exact ⟨⟨g4, _, g4_strict⟩, ⟨c3 Φ, h, hi, hz, hn⟩⟩

end TensorEngine.BorelFeedback
