/- Coupled convergence modes and rank events for externally parameterized programs. -/
import TensorEngine.Proofs.Programs.Resampling.ExtSpec
import TensorEngine.Proofs.Programs.Resampling.External

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M l : ℕ} (e : ExtSpec M l)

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
