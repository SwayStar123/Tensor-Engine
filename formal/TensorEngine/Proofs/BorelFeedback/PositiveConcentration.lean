-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PositiveEvent

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

open TensorEngine.Programs.Measurable (GoodPrefix projU condF condK)

/-- Lift a reduced test to the full next-stage row for the Gaussian conditioning calculus. -/
def reducedTest (P : Program M L) {k : ℕ} (g : Row (Fintype.card ↑(P.pos k)) → ℝ) : Row k → ℝ :=
  fun u => g (pick (P.pos k) u)

/-- Moment cutoff data for a fixed test and exponent on a positive structural event. -/
def ConditionalMomentCutoff (P : Program M L) (T : PositivePrefix P q k)
    (g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ) (s : ℕ) : Prop :=
    ∃ C : ℝ, ∃ U : ∀ n, Set (Fin n → Row k),
      (∀ n, MeasurableSet (U n) ∧ U n ⊆ T.event n) ∧
      resRate (k := k) (fun n => T.event n \ U n) ∧
      (∀ n E, E ∈ U n →
        (∀ i : Fin n, MemLp (condF P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i)
          (4*s+4 : ℕ) (gaussianReal 0 1)) ∧
        avg (fun i => ∫ z, |condF P.mat P.tr P.X (P.same k) (P.opposite k)
          (reducedTest P g) E i z|^(4*s+4) ∂gaussianReal 0 1) ≤ C)

/-- Truncate to a further high-probability prefix event so conditional test moments are uniformly bounded. -/
lemma positive_conditional_moments (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) (T : PositivePrefix P q k)
    {g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ} (hm : Measurable g) (hg : PolyBounded g)
    (s : ℕ) :
    ConditionalMomentCutoff P T g s := by
  sorry

/-- Conditional smoothing plus the previous reduced-row LLN control the conditional mean. -/
lemma positive_conditional_bias (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) (T : PositivePrefix P q k)
    {g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ} (hm : Measurable g) (hg : PolyBounded g) :
    ∀ ε > 0, resRate (k := k) fun n => T.event n ∩ {E |
      ε ≤ |avg (fun i => condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i)
        - ∫ u, g u ∂(P.reducedLaw (k+1))|} := by
  sorry

/-- Integrate the centered conditional fluctuation estimate on the moment cutoff event. -/
lemma positive_conditional_fluctuation (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) (T : PositivePrefix P q k)
    {g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ} (hm : Measurable g) (hg : PolyBounded g)
    (hM : ∀ s : ℕ, ConditionalMomentCutoff P T g s) :
    ∀ ε > 0, resRate (k := k+1) fun n => initCol ⁻¹' T.event n ∩ {E |
      ε ≤ |avg (fun i => reducedTest P g (P.resampled E i) -
        condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) (initCol E) i)|} := by
  sorry

/-- Split the final deviation into prefix failure, centered fluctuation and conditional bias. -/
lemma positive_rate_of_parts (q : StagePolicy L) (P : Program M L) (k : ℕ) (T : PositivePrefix P q k)
    (hparts : ∀ g : Row (Fintype.card ↑(P.pos (k+1))) → ℝ, Measurable g → PolyBounded g → ∀ ε > 0,
      (resRate (k := k+1) fun n => initCol ⁻¹' T.event n ∩ {E |
        ε ≤ |avg (fun i => reducedTest P g (P.resampled E i) -
          condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) (initCol E) i)|}) ∧
      (resRate (k := k) fun n => T.event n ∩ {E | ε ≤
        |avg (fun i => condK P.mat P.tr P.X (P.same k) (P.opposite k) (reducedTest P g) E i)
        - ∫ u, g u ∂(P.reducedLaw (k+1))|})) : q.ReducedRates P (k+1) := by
  sorry

lemma positive_reduced_rates (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) (T : PositivePrefix P q k) :
    q.ReducedRates P (k+1) :=
  positive_rate_of_parts q P k T fun _ hm hg _ hε =>
    ⟨positive_conditional_fluctuation h hk hp hs hseed T hm hg
        (positive_conditional_moments h hk hp hs hseed T hm hg) _ hε,
      positive_conditional_bias h hk hp hs hseed T hm hg _ hε⟩

end TensorEngine.BorelFeedback
