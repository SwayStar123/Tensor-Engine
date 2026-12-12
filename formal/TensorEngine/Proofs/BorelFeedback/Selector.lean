import TensorEngine.Proofs.BorelFeedback.DyadicGaussian
import TensorEngine.Proofs.BorelFeedback.CodeDecode
import TensorEngine.Proofs.BorelFeedback.BaireSelector

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

/-- Dyadic coding, Lusin–Souslin decoding and a Borel Baire selector. -/
theorem borel_feedback_selector (q : ℕ ≃ ℚ) :
    CodeOscillation ∧ CodeH2b ∧ CodeIndependent ∧ CodeDecoding ∧ BaireSelection q :=
  ⟨code_oscillation, code_h2b code_oscillation, code_independent, code_decoding code_independent,
    borel_baire_selection q⟩

end TensorEngine.BorelFeedback
