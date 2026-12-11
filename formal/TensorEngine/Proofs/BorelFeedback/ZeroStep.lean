-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Seeds

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- The prefix event used for a zero-pivot step, with input-level exactness on the live branch. -/
structure ZeroPrefix (P : Program M L) (q : StagePolicy L) (k : ℕ) where
  event : ∀ n, Set (Fin n → Row k)
  borel : ∀ n, MeasurableSet (event n)
  high : resRate (k := k) fun n => (P.resampled ⁻¹' q.event P) \ event n
  exactInput : match q with
    | .restricted => True
    | .hybrid dead c => k ∉ dead → ∀ n E, E ∈ event n →
      let G := P.resampled E
      GenX.xin P.X G k = ∑ a ∈ P.same k, c k (P.evalScalars G) a • GenX.xin P.X G a

/-- Exact input equality or the empirical Gram cutoff selects a test-independent zero event. -/
lemma zero_prefix_event (h : q.Valid P K) (hk : k < K) (hz : P.pivot k = 0)
    (s : RowSupport P q k) (hc : q.Reconstruction P k s) (hseed : SeedRates P q k) :
    ∃ T : ZeroPrefix P q k, ∀ n, T.event n ⊆ s.good n := by
  sorry

/-- Reduced coordinates do not change at a zero pivot; AC transports to the next support. -/
lemma zero_support (h : q.Valid P K) (hk : k < K) (hz : P.pivot k = 0)
    {s : RowSupport P q k} (T : ZeroPrefix P q k) (hsub : ∀ n, T.event n ⊆ s.good n) :
    ∃ s' : RowSupport P q (k+1), ∀ n, s'.good n = initCol ⁻¹' T.event n ∩ P.resampled ⁻¹' q.event P := by
  sorry

/-- At a zero pivot the reduced test rates come from the preceding reduced row, restricted if necessary. -/
lemma zero_reduced_rates (h : q.Valid P K) (hk : k < K) (hz : P.pivot k = 0) (hs : q.Invariant P k) : q.ReducedRates P (k+1) := by
  sorry

/-- Recover the empirical zero-coordinate regression on the specific support constructed for the zero step.
    In hybrid mode the new dead-coordinate errors have vanishing empirical powers. -/
lemma zero_reconstruction_step (h : q.Valid P K) (hk : k < K) (hz : P.pivot k = 0)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) {s : RowSupport P q k}
    (hc : q.Reconstruction P k s) (T : ZeroPrefix P q k) (hsub : ∀ n, T.event n ⊆ s.good n)
    {s' : RowSupport P q (k+1)}
    (he : ∀ n, s'.good n = initCol ⁻¹' T.event n ∩ P.resampled ⁻¹' q.event P) :
    q.Reconstruction P (k+1) s' := by
  sorry

lemma feedback_zero_rows (h : q.Valid P K) (hk : k < K) (hz : P.pivot k = 0)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) :
    ∃ s : RowSupport P q (k+1), q.Reconstruction P (k+1) s ∧ q.ReducedRates P (k+1) := by
  obtain ⟨s, hc⟩ := hs.1
  obtain ⟨T, hsub⟩ := zero_prefix_event h hk hz s hc hseed
  obtain ⟨s', he⟩ := zero_support h hk hz T hsub
  exact ⟨s', zero_reconstruction_step h hk hz hs hseed hc T hsub he, zero_reduced_rates h hk hz hs⟩

end TensorEngine.BorelFeedback
