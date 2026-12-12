/- Coupled convergence modes and rank events for externally parameterized programs. -/
import TensorEngine.Proofs.Programs.Resampling.ExtSpec
import TensorEngine.Proofs.TPCor.RMT.Moments

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M l : ℕ} (e : ExtSpec M l)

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
