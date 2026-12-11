import TensorEngine.Proofs.BorelFeedback.Pivots
import TensorEngine.Proofs.BorelFeedback.Gaussian
import TensorEngine.Proofs.ProgramsAS.InvSq

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC limLaw)

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- The empty-prefix and Gaussian extensions give the frozen prefix laws. -/
lemma pop_eq_frozen (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    (P.pop k).law = limLaw P.mat P.tr 1 P.freeze 1 k := by
  sorry

/-- Reduced row laws have positive densities and push forward by the frozen reconstruction. -/
lemma population_reduction (h : Standing P K) (k : ℕ) (hk : k ≤ K) :
    IsProbabilityMeasure (P.reducedLaw k) ∧ AllMoments (P.reducedLaw k) ∧
    P.reducedLaw k ≪ volume ∧ volume ≪ P.reducedLaw k ∧
    (P.reducedLaw k).map (P.frozenEmbed k) = (P.pop k).law := by
  sorry

/-- Regression uniqueness and local invertibility identify the exact zero-step coefficients at the center. -/
lemma continuous_exact_coeff (h : Hyp P K c) (k : ℕ) (hk : k < K) (hz : P.pivot k = 0) :
    ∀ a ∈ P.same k, c k (P.pop k).θ a = P.coef k a ∧
      ContinuousAt (fun t => c k t a) (P.pop k).θ := by
  sorry

/-- Actual square resampling on the iid prefix array. -/
def Program.resampled (P : Program M L) {n k : ℕ} (E : Fin n → Row k) : Fin n → Row k :=
  GenX.resGen P.mat P.tr P.X k E

/-- Unconditional exact, event-restricted, and hybrid induction policies. -/
inductive StagePolicy (L : ℕ) where
  | exact (c : Coefficients L)
  | restricted
  | hybrid (dead : Set ℕ) (c : Coefficients L)

/-- The analytic assumptions for each mode of the shared resampling interface. -/
def StagePolicy.Valid (q : StagePolicy L) (P : Program M L) (K : ℕ) : Prop :=
  match q with
  | .exact c => Hyp P K c
  | .restricted => Standing P K ∧ P.integrands K (fun _ F => P.osc F)
  | .hybrid dead c => HybridHyp P K dead c

/-- Discard no outcomes except in the prefix-rank-restricted mode. -/
def StagePolicy.event (q : StagePolicy L) (P : Program M L) {n k : ℕ} : Set (Fin n → Row k) :=
  match q with
  | .restricted => P.rankEvent
  | _ => Set.univ

/-- The public terminal observable condition in each mode. -/
def StagePolicy.Test (q : StagePolicy L) (P : Program M L) {k : ℕ} (F : Row k × Row L → ℝ) : Prop :=
  match q with
  | .exact c => H1 (P.reducedLaw k) (P.pop k).θ (P.comp c F)
  | .restricted => P.osc F
  | .hybrid dead c => P.deadOsc dead c F

/-- The square rate of a resampled prefix event on its iid Gaussian array. -/
def resRate {k : ℕ} (B : ∀ n, Set (Fin n → Row k)) : Prop :=
  TensorEngine.Rate.FastRate fun n => Limits.weightLaw n k (B n)

/-- Prefix control for the reduced row law, independent of the test. -/
structure ReducedStage (P : Program M L) (q : StagePolicy L) (k : ℕ) where
  good : ∀ n, Set (Fin n → Row k)
  borel : ∀ n, MeasurableSet (good n)
  sub : ∀ n, good n ⊆ P.resampled ⁻¹' (q.event P)
  high : resRate (k := k) fun n => (P.resampled ⁻¹' (q.event P)) \ good n
  ac : ∀ n, RestrictedAC (Limits.weightLaw n k) (P.reducedLaw k) (good n)
    (fun i E => pick (P.pos k) (P.resampled E i))
  rate : ∀ g : Row (Fintype.card ↑(P.pos k)) → ℝ, Measurable g → PolyBounded g → ∀ ε > 0,
    resRate (k := k) fun _ => (P.resampled ⁻¹' (q.event P)) ∩
      {E | ε ≤ |avg (fun i => g (pick (P.pos k) (P.resampled E i))) - ∫ u, g u ∂(P.reducedLaw k)|}
  scalar : ∀ ε > 0, resRate (k := k) fun _ => (P.resampled ⁻¹' (q.event P)) ∩
    {E | ε ≤ ‖P.evalScalars (P.resampled E) - (P.pop k).θ‖}

/-- Exact-mode stage witness: on the common good event all zero inputs and rows are exact. -/
def ReducedStage.Exact {k : ℕ} (s : ReducedStage P (.exact c) k) : Prop :=
  ∀ n E, E ∈ s.good n →
    let G := P.resampled E
    let t := P.evalScalars G
    (∀ i, G i = P.embed ∅ c k t (pick (P.pos k) (G i)) 0) ∧
    ∀ j < k, P.pivot j = 0 →
      GenX.xin P.X G j = ∑ a ∈ P.same j, c j t a • GenX.xin P.X G a

/-- Restricted-mode witness: a measurable empirical zero-coordinate map approaching the frozen map. -/
def ReducedStage.Restricted {k : ℕ} (s : ReducedStage P .restricted k) : Prop :=
  ∃ A : ∀ n, (Fin n → Row (k - 1)) →
      (Row (Fintype.card ↑(P.pos k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt Set.univ k))),
    (∀ n, Measurable (A n)) ∧
    (∀ n E, E ∈ s.good n → ∀ i,
      let u := pick (P.pos k) (P.resampled E i)
      P.resampled E i = P.merge k u (A n (fun j => GenX.restrRow (Nat.sub_le k 1) (E j)) u)) ∧
    ∀ ε > 0, resRate (k := k) fun n => (P.resampled ⁻¹' (StagePolicy.event (.restricted (L := L)) P)) ∩
      {E | ε ≤ ‖A n (fun j => GenX.restrRow (Nat.sub_le k 1) (E j)) - P.surrogate Set.univ k‖}

/-- Hybrid-mode witness: exact reconstruction is independent of the dead errors, small in every empirical L²q. -/
def ReducedStage.Hybrid {k : ℕ} {dead : Set ℕ} (s : ReducedStage P (.hybrid dead c) k) : Prop :=
  (∀ n E, E ∈ s.good n →
    let G := P.resampled E
    let t := P.evalScalars G
    (∀ i, G i = P.embed dead c k t (pick (P.pos k) (G i)) (pick (P.deadAt dead k) (G i))) ∧
    ∀ j < k, P.pivot j = 0 → j ∉ dead →
      GenX.xin P.X G j = ∑ a ∈ P.same j, c j t a • GenX.xin P.X G a) ∧
  ∀ q : ℕ, 0 < q → ∀ ε > 0, resRate (k := k) fun _ =>
    {E | ε ≤ avg fun i =>
      let u := P.resampled E i
      ‖pick (P.deadAt dead k) u - P.surrogate dead k (pick (P.pos k) u)‖ ^ (2 * q)}

/-- Policy-specific records supplement the common I1/I3/I4/I5 fields. -/
def StagePolicy.Invariant (q : StagePolicy L) (P : Program M L) (k : ℕ) : Prop :=
  match q with
  | .exact c => ∃ s : ReducedStage P (.exact c) k, s.Exact
  | .restricted => ∃ s : ReducedStage P .restricted k, s.Restricted
  | .hybrid dead c => ∃ s : ReducedStage P (.hybrid dead c) k, s.Hybrid

/-- Recover the rates for actual execution using exact, restricted or hybrid terminal transfer. -/
lemma rates_of_feedback_stage (q : StagePolicy L) (h : q.Valid P K) (hs : q.Invariant P K) :
    ScalarRate (k := K) P (fun _ => q.event P) ∧
    ∀ F : Row K × Row L → ℝ, Measurable F → q.Test P F → TestRate P (fun _ => q.event P) F := by
  sorry

/-- Every width coupling has the Gaussian matrix marginals. -/
def Coupled {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) : Prop :=
  (∀ n, Measurable (W n)) ∧ ∀ n, P.map (W n) = matsLaw M n

/-- Almost-sure convergence of the test and entire parameter vector on every width coupling. -/
def ASLimit (P : Program M L) {k : ℕ} (F : Row k × Row L → ℝ) : Prop :=
  ∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ), Coupled μ W →
    ∀ᵐ w ∂μ,
      Tendsto (fun n => P.stat F (P.run n k (W n w))) atTop (𝓝 (P.center F)) ∧
      Tendsto (fun n => P.evalScalars (P.run n k (W n w))) atTop (𝓝 (P.pop k).θ)

lemma as_of_test_and_scalar_rate {F : Row K × Row L → ℝ} (h : Standing P K) (hF : Measurable F)
    (ht : TestRate P (fun _ => Set.univ) F) (hs : ScalarRate (k := K) P (fun _ => Set.univ)) : ASLimit P F := by
  sorry

end TensorEngine.BorelFeedback
