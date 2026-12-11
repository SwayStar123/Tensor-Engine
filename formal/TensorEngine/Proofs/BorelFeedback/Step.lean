import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.Programs.Measurable.Leverage

open Finset MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

/-- The seven P446 seed blocks: same/opposite Grams, input correlations, and opposite-row fourth-moment. -/
def SeedTest (P : Program M L) (k : ℕ) : Set (Row k × Row L → ℝ) :=
  let X := P.same k
  let U := retained P.mat P.tr 1 P.freeze (P.pop k).law (oppClass P.mat P.tr k)
  let x := fun a (p : Row k × Row L) => P.inputAt a p.1 p.2
  {F | (∃ a ∈ insert k X, ∃ b ∈ insert k X, F = fun p => x a p * x b p) ∨
    (∃ a ∈ U, ∃ b ∈ U, F = fun p => x a p * x b p) ∨
    (∃ a ∈ U, ∃ b ∈ insert k X, F = fun p => eg p.1 a * x b p) ∨
    F = fun p => (∑ a ∈ U, x a p ^ 2) ^ 2}

/-- Every seed converges on the current rank event R_k before this event is narrowed to R_(k+1). -/
def SeedRates (P : Program M L) (q : StagePolicy L) (k : ℕ) : Prop :=
  ∀ F ∈ SeedTest P k, ∀ ε > 0, resRate (k := k) fun _ =>
    (P.resampled ⁻¹' (q.event P)) ∩ {E | ε ≤ |P.stat F (P.resampled E) - P.center F|}

/-- Corrected six-product smoothing estimate, collecting every envelope cross-term into Q(D+D^(p+1)). -/
lemma smoothing_cross_terms (p : ℕ) {α D ψ W Δ τ : ℝ} (hα : α ∈ Set.Icc 0 2)
    (hD : 0 ≤ D) (hψ : 0 ≤ ψ) (hW : 0 ≤ W) (hΔ : Δ ∈ Set.Icc 0 (α * ψ + D))
    (hτ : τ ∈ Set.Icc 0 (α * ψ + D)) :
    ∃ C : ℝ, C = 2 ^ (2*p + 4) ∧
      (Δ + τ) * (W + Δ ^ p) ≤
        C * (α * (1 + ψ + W) ^ (p+2) + (1 + ψ + W) ^ (p+2) * (D + D ^ (p+1))) := by
  sorry

/-- From the previous common stage, apply the appropriate envelope transfer to seed integrands. -/
lemma feedback_seed_rates (h : q.Valid P K) (hk : k < K) (hs : q.Invariant P k) :
    SeedRates P q k := by
  sorry

/-- Initialize the empty-row stage and its deterministic scalar block. -/
lemma feedback_stage_zero (h : q.Valid P K) : q.Invariant P 0 := by
  sorry

/-- Zero-pivot propagation: use exact, empirical, or dead-row equations according to the policy. -/
lemma feedback_zero_succ (h : q.Valid P K) (hk : k < K) (hz : P.pivot k = 0)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) : q.Invariant P (k+1) := by
  sorry

/-- Positive-pivot propagation: old-event seed rates, structural leverage and conditional Borel fluctuation. -/
lemma feedback_positive_succ (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (hs : q.Invariant P k) (hseed : SeedRates P q k)
    (hsmooth : ∀ (p : ℕ) (α D ψ W Δ τ : ℝ), α ∈ Set.Icc 0 2 →
      0 ≤ D → 0 ≤ ψ → 0 ≤ W → Δ ∈ Set.Icc 0 (α * ψ + D) → τ ∈ Set.Icc 0 (α * ψ + D) →
      ∃ C : ℝ, C = 2 ^ (2*p + 4) ∧
        (Δ + τ) * (W + Δ ^ p) ≤
          C * (α * (1 + ψ + W) ^ (p+2) + (1 + ψ + W) ^ (p+2) * (D + D ^ (p+1)))) :
    q.Invariant P (k+1) := by
  sorry

/-- One shared feedback stage; all seeds are obtained before intersecting the next rank event. -/
lemma feedback_stage_succ (h : q.Valid P K) (hk : k < K) (hs : q.Invariant P k)
    (hseed : SeedRates P q k) : q.Invariant P (k+1) := by
  have hq : 0 ≤ P.pivot k := integral_nonneg fun _ => sq_nonneg _
  rcases hq.eq_or_lt with hz | hp
  · exact feedback_zero_succ h hk hz.symm hs hseed
  · exact feedback_positive_succ h hk hp hs hseed
      (fun p _ _ _ _ _ _ => smoothing_cross_terms p)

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
