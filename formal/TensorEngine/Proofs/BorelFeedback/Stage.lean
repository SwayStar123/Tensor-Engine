-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Population
import TensorEngine.Proofs.Programs.Measurable.ZeroInnovation

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments)

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC limLaw)

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- Regression uniqueness and local invertibility identify the exact zero-step coefficients at the center. -/
lemma continuous_exact_coeff (h : HybridHyp P K ∅ c) (k : ℕ) (hk : k < K) (hz : P.pivot k = 0) :
    ∀ a ∈ P.same k, c k (P.pop k).θ a = P.coef k a ∧
      ContinuousAt (fun t => c k t a) (P.pop k).θ := by
  sorry

/-- Actual square resampling on the iid prefix array. -/
def Program.resampled (P : Program M L) {n k : ℕ} (E : Fin n → Row k) : Fin n → Row k :=
  GenX.resGen P.mat P.tr P.X k E

/-- Unconditional exact, event-restricted, and hybrid induction policies. -/
inductive StagePolicy (L : ℕ) where
  | restricted
  | hybrid (dead : Set ℕ) (c : Coefficients L)

/-- The analytic assumptions for each mode of the shared resampling interface. -/
def StagePolicy.Valid (q : StagePolicy L) (P : Program M L) (K : ℕ) : Prop :=
  match q with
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
  | .restricted => P.osc F
  | .hybrid dead c => P.deadOsc dead c F

/-- The square rate of a resampled prefix event on its iid Gaussian array. -/
def resRate {k : ℕ} (B : ∀ n, Set (Fin n → Row k)) : Prop :=
  TensorEngine.Rate.FastRate fun n => Limits.weightLaw n k (B n)

/-- A test-independent support event and its restricted absolute continuity. -/
structure RowSupport (P : Program M L) (q : StagePolicy L) (k : ℕ) where
  good : ∀ n, Set (Fin n → Row k)
  borel : ∀ n, MeasurableSet (good n)
  sub : ∀ n, good n ⊆ P.resampled ⁻¹' (q.event P)
  high : resRate (k := k) fun n => (P.resampled ⁻¹' (q.event P)) \ good n
  ac : ∀ n, RestrictedAC (Limits.weightLaw n k) (P.reducedLaw k) (good n)
    (fun i E => pick (P.pos k) (P.resampled E i))

/-- Parameter-free Borel rates on the reduced rows. -/
def StagePolicy.ReducedRates (q : StagePolicy L) (P : Program M L) (k : ℕ) : Prop :=
  ∀ g : Row (Fintype.card ↑(P.pos k)) → ℝ, Measurable g → PolyBounded g → ∀ ε > 0,
    resRate (k := k) fun _ => (P.resampled ⁻¹' (q.event P)) ∩
      {E | ε ≤ |avg (fun i => g (pick (P.pos k) (P.resampled E i))) - ∫ u, g u ∂(P.reducedLaw k)|}

/-- Scalar rates on the prefix rank event, kept separate from the row step. -/
def StagePolicy.ResampledScalars (q : StagePolicy L) (P : Program M L) (k : ℕ) : Prop :=
  ∀ ε > 0, resRate (k := k) fun _ => (P.resampled ⁻¹' (q.event P)) ∩
    {E | ε ≤ ‖P.evalScalars (P.resampled E) - (P.pop k).θ‖}

/-- Restricted-mode witness: a measurable empirical zero-coordinate map approaching the frozen map. -/
def RowSupport.Restricted {k : ℕ} (s : RowSupport P .restricted k) : Prop :=
  ∃ A : ∀ n, (Fin n → Row (k - 1)) →
      (Row (Fintype.card ↑(P.pos k)) →L[ℝ] Row (Fintype.card ↑(P.deadAt Set.univ k))),
    (∀ n, Measurable (A n)) ∧
    (∀ n E, E ∈ s.good n → ∀ i,
      let u := pick (P.pos k) (P.resampled E i)
      P.resampled E i = P.merge k u (A n (fun j => GenX.restrRow (Nat.sub_le k 1) (E j)) u)) ∧
    ∀ ε > 0, resRate (k := k) fun n => (P.resampled ⁻¹' (StagePolicy.event (.restricted (L := L)) P)) ∩
      {E | ε ≤ ‖A n (fun j => GenX.restrRow (Nat.sub_le k 1) (E j)) - P.surrogate Set.univ k‖}

/-- Hybrid-mode witness: exact reconstruction is independent of the dead errors, small in every empirical L²q. -/
def RowSupport.Hybrid {k : ℕ} {dead : Set ℕ} (s : RowSupport P (.hybrid dead c) k) : Prop :=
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

/-- The policy selects the appropriate reconstruction on the support event. -/
def StagePolicy.Reconstruction (q : StagePolicy L) (P : Program M L) (k : ℕ) :
    RowSupport P q k → Prop :=
  match q with
  | .restricted => fun s => s.Restricted
  | .hybrid _ _ => fun s => s.Hybrid

/-- The shared prefix invariant. -/
def StagePolicy.Invariant (q : StagePolicy L) (P : Program M L) (k : ℕ) : Prop :=
  (∃ s : RowSupport P q k, q.Reconstruction P k s) ∧
    q.ReducedRates P k ∧ q.ResampledScalars P k

/-- Every width coupling has the Gaussian matrix marginals. -/
def Coupled {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) : Prop :=
  (∀ n, Measurable (W n)) ∧ ∀ n, P.map (W n) = matsLaw M n

/-- Almost-sure convergence of the test and entire parameter vector on every width coupling. -/
def ASLimit (P : Program M L) {k : ℕ} (F : Row k × Row L → ℝ) : Prop :=
  ∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ), Coupled μ W →
    ∀ᵐ w ∂μ,
      Tendsto (fun n => P.stat F (P.run n k (W n w))) atTop (𝓝 (P.center F)) ∧
      Tendsto (fun n => P.evalScalars (P.run n k (W n w))) atTop (𝓝 (P.pop k).θ)

end TensorEngine.BorelFeedback
