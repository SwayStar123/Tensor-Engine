-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Seeds

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- The test-independent support and reconstruction before the first Gaussian column. -/
lemma empty_support (h : q.Valid P K) : ∃ s : RowSupport P q 0, q.Reconstruction P 0 s := by
  sorry

/-- The law of an empty row equals its constant empirical test on positive widths. -/
lemma empty_reduced_rates (h : q.Valid P K) : q.ReducedRates P 0 := by
  sorry

/-- Before the first column every scalar instruction evaluates deterministically. -/
lemma initial_scalar_rate (h : q.Valid P K) : q.ResampledScalars P 0 := by
  sorry

/-- One scalar prefix at stage k, measured on the stage-k rank event. -/
def ScalarPrefixRate (P : Program M L) (q : StagePolicy L) (k j : ℕ) : Prop :=
  ∀ i : Fin L, i.val < j → ∀ ε > 0, resRate (k := k) fun _ =>
    P.resampled ⁻¹' (q.event P) ∩
      {E | ε ≤ |P.evalScalars (P.resampled E) i - (P.pop k).θ i|}

/-- Transfer one moment or continuous scalar map given convergence of the earlier scalars. -/
lemma scalar_instruction_step (h : q.Valid P K) (hk : k < K) (hs : q.Invariant P k)
    (s : RowSupport P q (k+1)) (hc : q.Reconstruction P (k+1) s) (hr : q.ReducedRates P (k+1))
    {j : ℕ} (hj : j < L) (hprev : ScalarPrefixRate P q (k+1) j) :
    ScalarPrefixRate P q (k+1) (j+1) := by
  sorry

/-- Finite scalar coordinate rate equals the norm rate. -/
lemma scalar_norm_rate (h : ScalarPrefixRate P q (k+1) L) :
    q.ResampledScalars P (k+1) := by
  sorry

lemma feedback_scalar_block (h : q.Valid P K) (hk : k < K) (hs : q.Invariant P k)
    (s : RowSupport P q (k+1)) (hc : q.Reconstruction P (k+1) s) (hr : q.ReducedRates P (k+1)) :
    q.ResampledScalars P (k+1) := by
  apply scalar_norm_rate
  suffices ∀ j ≤ L, ScalarPrefixRate P q (k+1) j from this L le_rfl
  intro j
  induction j with
  | zero =>
    intro _ i hi
    omega
  | succ j ih =>
    intro hj
    exact scalar_instruction_step h hk hs s hc hr hj (ih (Nat.le_of_lt hj))

end TensorEngine.BorelFeedback
