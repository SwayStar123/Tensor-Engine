-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.Defs
import TensorEngine.Proofs.TPCor.RMT.Moments
import Mathlib.Probability.Independence.Basic

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

/-- Input and moment maps with a shared finite-dimensional external parameter. -/
structure ExtSpec (M l : ℕ) where
  mat : ℕ → Fin M
  tr : ℕ → Bool
  σ : ℕ → ℝ
  φ : (k : ℕ) → (Fin k → ℝ) × (Fin l → ℝ) → (Fin k → ℝ) → ℝ
  ψ : (k : ℕ) → (Fin k → ℝ) × (Fin l → ℝ) → (Fin k → ℝ) → ℝ
  K : ℕ
  center : Fin l → ℝ

variable {M l : ℕ} (e : ExtSpec M l)

/-- Evaluate the family at a deterministic parameter. -/
def ExtSpec.atParam (θ : Fin l → ℝ) : Spec M :=
  ⟨e.mat, e.tr, e.σ, fun a m => e.φ a (m, θ), fun a m => e.ψ a (m, θ), e.K⟩

/-- Frozen-parameter layout used for every predicted limit. -/
abbrev ExtSpec.limit := e.atParam e.center

/-- Joint local regularity in moments and external parameters. -/
structure ExtLocal : Prop where
  measPhi : ∀ a, Measurable (Function.uncurry (e.φ a))
  measPsi : ∀ a, Measurable (Function.uncurry (e.ψ a))
  inputs : ∀ a < e.K, LocalRegAt (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a)
  moments : ∀ a ≤ e.K, LocalRegAt (e.ψ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a)

/-- All n share one probability space but need not be independent across widths. -/
structure Coupling (M : ℕ) (Ω : Type*) [MeasurableSpace Ω] (P : Measure Ω) where
  weights : ∀ n, Ω → Idx M n → ℝ
  measurable : ∀ n, Measurable (weights n)
  marginal : ∀ n, P.map (weights n) = matsLaw M n

/-- Test reading the terminal moment, the external parameter, and the row. -/
abbrev ExtSpec.Test := ((Fin (e.K+1) → ℝ) × (Fin l → ℝ)) → (Fin e.K → ℝ) → ℝ

/-- The executed test uses θ, not the center. -/
def ExtSpec.average (f : e.Test) (θ : Fin l → ℝ) (n : ℕ) (W : Idx M n → ℝ) :=
  (e.atParam θ).average (fun m => f (m, θ)) n W

/-- Test limit uses the center. -/
def ExtSpec.expect (f : e.Test) :=
  e.limit.expect (fun m => f (m, e.center))

/-- Local test condition for an external-parameter program. -/
abbrev ExtSpec.LocalTest (f : e.Test) :=
  LocalRegAt f ((fun b => e.limit.mstar b), e.center) (e.limit.row e.K)

/-- Rank failure up to stage u, comparing executed θ to the limit at the center. -/
def ExtSpec.badRank (θ : Fin l → ℝ) (u n : ℕ) : Set (Idx M n → ℝ) :=
  {W | ∃ a < u, usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0 ∧
    (e.atParam θ).pivot n a W ≠ 0}

/-- A.s. convergence to a constant on the given space. -/
abbrev ConvergesAS {Ω A : Type*} [MeasurableSpace Ω] [TopologicalSpace A]
    (P : Measure Ω) (X : ℕ → Ω → A) (c : A) : Prop :=
  TPCor.RMT.ASLimit P X c

/-- Norm deviations whose probability tails belong to the rate ideal. -/
def ParamCvI {Ω A : Type*} [MeasurableSpace Ω] [NormedAddCommGroup A]
    (I : (ℕ → ℝ≥0∞) → Prop) (P : Measure Ω) (X : ℕ → Ω → A) (c : A) : Prop :=
  ∀ ε > 0, I (fun n => P {ω | ε ≤ ‖X n ω - c‖})

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

/-- The driven program eventually avoids rank failures, without requiring summability. -/
def EventualRank (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ) : Prop :=
  ∀ᵐ ω ∂P, ∀ᶠ n in atTop, W.weights n ω ∉ e.badRank (Θ n ω) e.K n

/-- Complete readout conclusion in a rate ideal for the driven program. -/
def ExtConclusion (I : (ℕ → ℝ≥0∞) → Prop) (W : Coupling M Ω P)
    (Θ : ℕ → Ω → Fin l → ℝ) : Prop :=
  (∀ b ≤ e.K, CvI I (fun _ => P) (fun n ω => (e.atParam (Θ n ω)).moment e.K b n (W.weights n ω))
    (e.limit.mstar b)) ∧
  ∀ f : e.Test, e.LocalTest f → CvI I (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω))
    (e.expect f)

/-- Almost-sure readout conclusion for the given coupling. -/
def ExtConclusionAS (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ) : Prop :=
  (∀ b ≤ e.K, ConvergesAS P (fun n ω => (e.atParam (Θ n ω)).moment e.K b n (W.weights n ω))
    (e.limit.mstar b)) ∧
  ∀ f : e.Test, e.LocalTest f → ConvergesAS P (fun n ω => e.average f (Θ n ω) n (W.weights n ω))
    (e.expect f)

end TensorEngine.Programs.GenX.ParamControlled
