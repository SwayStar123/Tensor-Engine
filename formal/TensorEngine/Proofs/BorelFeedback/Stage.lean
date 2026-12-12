import TensorEngine.Proofs.BorelFeedback.Pivots
import TensorEngine.Proofs.Programs.Measurable.ZeroInnovation

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments)

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC limLaw)

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- Unconditional exact, event-restricted, and hybrid induction policies. -/
inductive StagePolicy (L : ℕ) where
  | restricted
  | hybrid (dead : Set ℕ) (c : Coefficients L)

/-- The analytic assumptions for each mode of the shared resampling interface. -/
def StagePolicy.Valid (q : StagePolicy L) (P : Program M L) (K : ℕ) : Prop :=
  match q with
  | .restricted => Standing P K ∧ P.integrands K (fun _ F => P.osc F)
  | .hybrid dead c => HybridHyp P K dead c

lemma StagePolicy.Valid.standing {q : StagePolicy L} (h : q.Valid P K) : Standing P K := by
  cases q with
  | restricted => exact h.1
  | hybrid dead c => exact HybridHyp.standing h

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

/-- Every width coupling has the Gaussian matrix marginals. -/
def Coupled {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) : Prop :=
  (∀ n, Measurable (W n)) ∧ ∀ n, P.map (W n) = matsLaw M n

/-- Almost-sure convergence of the test and entire parameter vector on every width coupling. -/
def ASLimit (P : Program M L) {k : ℕ} (F : Row k × Row L → ℝ) : Prop :=
  ∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ), Coupled μ W →
    ∀ᵐ w ∂μ,
      Tendsto (fun n => P.stat F (P.run n k (W n w))) atTop (𝓝 (P.center F)) ∧
      Tendsto (fun n => P.evalScalars (P.run n k (W n w))) atTop (𝓝 (P.pop k).θ)

universe u

/-- Tail, probability, and almost-sure upgrades from a rate restricted to a prefix event. -/
def RankUpgrades (P : Program M L) {k : ℕ} (F : Row k × Row L → ℝ) : Prop :=
  (P.badRate k (fun _ => P.rankEventᶜ) → TestRate P (fun _ => Set.univ) F ∧ ASLimit.{u} P F) ∧
  (Tendsto (fun n => matsLaw M n (P.run n k ⁻¹' P.rankEventᶜ)) atTop (𝓝 0) →
    ∀ ε > 0, Tendsto (fun n => matsLaw M n (P.run n k ⁻¹' {G | ε ≤ |P.stat F G - P.center F|}))
      atTop (𝓝 0)) ∧
  ∀ {Ω : Type u} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ), Coupled μ W →
    (∀ᵐ w ∂μ, ∀ᶠ n in atTop, P.run n k (W n w) ∈ P.rankEvent) →
    ∀ᵐ w ∂μ, Tendsto (fun n => P.stat F (P.run n k (W n w))) atTop (𝓝 (P.center F))

end TensorEngine.BorelFeedback
