-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Terminal
import TensorEngine.Proofs.BorelFeedback.HybridTerminal

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L}

/-- Transport both test and scalar rates from the resampling space to execution. -/
lemma rates_of_feedback_stage (q : StagePolicy L) (h : q.Valid P K) (hs : q.Invariant P K) :
    ScalarRate (k := K) P (fun _ => q.event P) ∧
    ∀ F : Row K × Row L → ℝ, Measurable F → q.Test P F → TestRate P (fun _ => q.event P) F := by
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  refine ⟨fun ε hε => resampled_event_rate hP (fun n => scalar_dev_borel hP q n ε) ?_, ?_⟩
  · simpa only [Set.preimage_inter, Set.preimage_ofPred_eq] using hs.2.2 ε hε
  · intro F hm hf ε hε
    apply resampled_event_rate hP (fun n => test_dev_borel hP q n ε hm)
    cases q with
    | restricted =>
      simpa only [StagePolicy.event, Set.preimage_inter, Set.preimage_ofPred_eq]
        using restricted_terminal_rate h hs hm hf ε hε
    | hybrid dead c =>
      simpa only [StagePolicy.event, Set.preimage_univ, Set.univ_inter, Set.preimage_ofPred_eq]
        using hybrid_terminal_rate h hs hm hf ε hε

end TensorEngine.BorelFeedback
