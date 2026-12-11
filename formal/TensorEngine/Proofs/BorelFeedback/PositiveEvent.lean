-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Seeds
import TensorEngine.Proofs.Programs.Measurable.CondFluct

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

open TensorEngine.Programs.Measurable (GoodPrefix projU condF condK)

/-- A Borel structural prefix event with the right retained bases and small leverage. -/
structure PositivePrefix (P : Program M L) (q : StagePolicy L) (k : ℕ) where
  event : ∀ n, Set (Fin n → Row k)
  measurable : ∀ n, MeasurableSet (event n)
  high : resRate (k := k) fun n => (P.resampled ⁻¹' q.event P) \ event n
  basis : ∀ n E, E ∈ event n → GoodPrefix P.mat P.tr P.X (P.same k) (P.opposite k) E
  leverage : ∀ n E, E ∈ event n → ∀ i,
    projU (GenX.xin P.X (P.resampled E)) (P.opposite k) i i ≤ 1 / 2

/-- Seed tolerances imply Gram invertibility, retained membership and the leverage bound. -/
lemma positive_prefix_event (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (s : RowSupport P q k) (hc : q.Reconstruction P k s) (hseed : SeedRates P q k) :
    ∃ T : PositivePrefix P q k, ∀ n, T.event n ⊆ s.good n := by
  sorry

/-- Conditional coordinatewise Gaussian AC extends the reduced row support across the new positive pivot. -/
lemma positive_ac_step (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    {s : RowSupport P q k} (T : PositivePrefix P q k) (hsub : ∀ n, T.event n ⊆ s.good n) :
    ∃ s' : RowSupport P q (k+1), ∀ n, s'.good n = initCol ⁻¹' T.event n := by
  sorry

/-- Old zero-coordinate reconstructions and dead-coordinate errors are not changed by a positive pivot. -/
lemma positive_reconstruction (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    {s : RowSupport P q k} (hc : q.Reconstruction P k s) (T : PositivePrefix P q k)
    (hsub : ∀ n, T.event n ⊆ s.good n) {s' : RowSupport P q (k+1)}
    (he : ∀ n, s'.good n = initCol ⁻¹' T.event n) : q.Reconstruction P (k+1) s' := by
  sorry

end TensorEngine.BorelFeedback
