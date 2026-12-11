-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.RankModel

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K d : ℕ} {P : Program M L} {c : Coefficients L}

/-- The retained Gram controls the lower rank bound; exact zero inputs control the upper rank bound. -/
lemma rank_class_rates (h : HybridHyp P K ∅ c) (hs : ∀ k ≤ K, (StagePolicy.hybrid ∅ c).Invariant P k) :
    ∀ k ≤ K, ∀ w, P.badRate k fun _ =>
      {G | Module.finrank ℝ (finiteInputSpan P w G) ≠ popInputRank P k w} := by
  sorry

/-- A common exact support at each prefix controls the rank-event complement. -/
lemma rank_event_rates (h : HybridHyp P K ∅ c) (hs : ∀ k ≤ K, (StagePolicy.hybrid ∅ c).Invariant P k) :
    ∀ k ≤ K, P.badRate k (fun _ => P.rankEventᶜ) := by
  sorry

/-- Transfer finitely many summable rank events under an arbitrary coupling. -/
lemma rank_events_eventually {Ω : Type*} [MeasurableSpace Ω]
    (hr : ∀ k ≤ K, ∀ w, P.badRate k fun _ =>
      {G | Module.finrank ℝ (finiteInputSpan P w G) ≠ popInputRank P k w})
    (he : ∀ k ≤ K, P.badRate k (fun _ => P.rankEventᶜ))
    (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hc : Coupled μ W) :
    ∀ᵐ x ∂μ, ∀ᶠ n in atTop, ∀ k ≤ K, (P.run n k (W n x) ∈ P.rankEvent) ∧
      ∀ w, Module.finrank ℝ (finiteInputSpan P w (P.run n k (W n x))) = popInputRank P k w := by
  sorry

lemma rank_from_feedback (h : HybridHyp P K ∅ c) (hs : ∀ k ≤ K, (StagePolicy.hybrid ∅ c).Invariant P k) :
    PrefixRankStable P K :=
  ⟨rank_class_rates h hs, rank_event_rates h hs, rank_events_eventually (rank_class_rates h hs) (rank_event_rates h hs)⟩

lemma relation_from_feedback (h : HybridHyp P K ∅ c) (hs : (StagePolicy.hybrid ∅ c).Invariant P K)
    {y : Row K × Row L → ℝ} {Y : Row K × Row L → Row d} {b : Row L → Row d}
    (hr : UniformRelation P c y Y b) : RelationRate P y Y b := by
  sorry

end TensorEngine.BorelFeedback
