/- Programs with an external parameter near a fixed center. -/
import TensorEngine.Proofs.Programs.Resampling.Spec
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

/-- A limit along the coupled weights is a limit under the width laws. -/
lemma Coupling.cvI {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {I : (ℕ → ℝ≥0∞) → Prop} (W : Coupling M Ω P)
    {Y : ∀ n, (Idx M n → ℝ) → ℝ} {c : ℝ} (hm : ∀ n, Measurable (Y n))
    (h : CvI I (fun _ => P) (fun n ω => Y n (W.weights n ω)) c) : CvI I (matsLaw M) Y c :=
  CvI.of_map_eq hm (fun n => (hm n).comp (W.measurable n))
    (fun n => by rw [← W.marginal n, Measure.map_map (hm n) (W.measurable n)] <;> rfl) h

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

end TensorEngine.Programs.GenX.ParamControlled
