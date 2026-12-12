-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PositiveConcentration
import TensorEngine.Proofs.BorelFeedback.PositiveAC
import TensorEngine.Proofs.BorelFeedback.PositiveReconstruction

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

open TensorEngine.Programs.Measurable (GoodPrefix projU condF condK)

lemma feedback_positive_rows (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) :
    ∃ s : RowSupport P q (k+1), q.Reconstruction P (k+1) s ∧ q.ReducedRates P (k+1) := by
  obtain ⟨s, hc⟩ := hs.1
  obtain ⟨T, hsub⟩ := positive_prefix_event h hk hp s hc hseed
  obtain ⟨s', he⟩ := positive_ac_step h hk hp T hsub
  exact ⟨s', positive_reconstruction h hk hp hc T hsub he, positive_reduced_rates h hk hp hs hseed T⟩

end TensorEngine.BorelFeedback
