-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PositiveStep
import TensorEngine.Proofs.BorelFeedback.ZeroReconstruction
import TensorEngine.Proofs.BorelFeedback.ScalarInstructionStep
import TensorEngine.Proofs.BorelFeedback.SeedTransfer

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- Assemble the empty row step and the initial scalar block. -/
lemma feedback_stage_zero (h : q.Valid P K) : q.Invariant P 0 :=
  ⟨empty_support h, empty_reduced_rates h, initial_scalar_rate h⟩

/-- One shared feedback stage; all seeds are obtained before intersecting the next rank event. -/
lemma feedback_stage_succ (h : q.Valid P K) (hk : k < K) (hs : q.Invariant P k)
    (hseed : SeedRates P q k) : q.Invariant P (k+1) := by
  have hq : 0 ≤ P.pivot k := integral_nonneg fun _ => sq_nonneg _
  rcases hq.eq_or_lt with hz | hp
  · obtain ⟨s, hs', hr⟩ := feedback_zero_rows h hk hz.symm hs hseed
    exact ⟨⟨s, hs'⟩, hr, feedback_scalar_block h hk hs s hs' hr⟩
  · obtain ⟨s, hs', hr⟩ := feedback_positive_rows h hk hp hs hseed
    exact ⟨⟨s, hs'⟩, hr, feedback_scalar_block h hk hs s hs' hr⟩

/-- Shared induction interface: the feedback envelopes are not a JointPL or row-weighted instantiation. -/
lemma feedback_prefix_induction (q : StagePolicy L) (h : q.Valid P K) :
    ∀ k ≤ K, q.Invariant P k := by
  intro k
  induction k with
  | zero => exact fun _ => feedback_stage_zero h
  | succ k ih =>
    intro hk
    have hk' : k < K := hk
    have hs := ih (Nat.le_of_lt hk')
    exact feedback_stage_succ h hk' hs (feedback_seed_rates h hk' hs)

end TensorEngine.BorelFeedback
