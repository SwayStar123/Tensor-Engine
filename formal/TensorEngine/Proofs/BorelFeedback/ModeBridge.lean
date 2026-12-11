-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ModeModel

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

open TensorEngine.ProgramsModes

lemma packed_rows_measurable (h : Standing P K) (hp : IsProbabilityMeasure (P.pop K).law) :
    ∀ n, Measurable ((P.modeModel K hp).row n) := by
  sorry

lemma packed_limit_measurable (hp : IsProbabilityMeasure (P.pop K).law) :
    Measurable (P.modeModel K hp).limitRow := by
  sorry

lemma packed_limit_moments (h : Standing P K) (hp : IsProbabilityMeasure (P.pop K).law) :
    ∀ p : ℕ, Integrable (fun x => (1 + ‖(P.modeModel K hp).limitRow x‖)^p) (P.modeModel K hp).noise := by
  sorry

lemma packed_exchangeable (h : Standing P K) (hp : IsProbabilityMeasure (P.pop K).law)
    (he : AugmentedExchangeable P K) :
    ∀ n, Blocks.Exchangeable (((P.modeModel K hp).law n).map ((P.modeModel K hp).row n)) := by
  sorry

lemma packed_test_class (h : HybridHyp P K ∅ c) (bounded : Bool) :
    TestClass (ModeTests P c K bounded) := by
  sorry

lemma packed_complete_averages (h : HybridHyp P K ∅ c) (hp : IsProbabilityMeasure (P.pop K).law) (bounded : Bool) :
    (P.modeModel K hp).CompleteAverages (ModeTests P c K bounded) := by
  sorry

lemma packed_bounded_envelope (hp : IsProbabilityMeasure (P.pop K).law) :
    ∀ f ∈ ModeTests P c K true, ∃ p B, (P.modeModel K hp).PolyRowMoments p ∧
      ∀ x, |f x| ≤ B * (1 + ‖x‖)^p := by
  sorry

lemma bounded_row_modes (h : HybridHyp P K ∅ c) (hp : IsProbabilityMeasure (P.pop K).law)
    (he : AugmentedExchangeable P K) :
    (P.modeModel K hp).Modes.{u} (ModeTests P c K true) :=
  RowModel.modes_of_polyRowMoments _ (packed_test_class h true) tendsto_id
    (packed_rows_measurable h.standing hp) (packed_limit_measurable hp) (packed_exchangeable h.standing hp he)
    (packed_limit_moments h.standing hp) (packed_bounded_envelope hp) (packed_complete_averages h hp true)

lemma polynomial_row_modes (h : HybridHyp P K ∅ c) (hp : IsProbabilityMeasure (P.pop K).law)
    (he : AugmentedExchangeable P K) (hm : ∀ p, (P.modeModel K hp).PolyRowMoments p) :
    (P.modeModel K hp).Modes.{u} (ModeTests P c K false) := by
  refine RowModel.modes_of_polyRowMoments _ (packed_test_class h false) tendsto_id
    (packed_rows_measurable h.standing hp) (packed_limit_measurable hp) (packed_exchangeable h.standing hp he)
    (packed_limit_moments h.standing hp) ?_ (packed_complete_averages h hp false)
  intro f hf
  obtain ⟨B, p, hb⟩ := hf.2.1
  exact ⟨p, B, hm p, hb⟩

end TensorEngine.BorelFeedback
