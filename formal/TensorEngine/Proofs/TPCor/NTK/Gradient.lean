import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

noncomputable section

namespace TensorEngine.TPCor.NTK

variable {ι X : Type*} [Fintype ι] [DecidableEq ι]

/-- Coordinate derivative in the unscaled parameter, as in TP2 `eqn:NTKparam` [M:165-172]. -/
def gradient (f : (ι → ℝ) → X → ℝ) (w : ι → ℝ) (x : X) (i : ι) : ℝ :=
  fderiv ℝ (fun u => f u x) w (Pi.single i 1)

/-- A genuine Fréchet derivative with the coordinate values emitted by the reverse pass. -/
def HasCoordinates (f : (ι → ℝ) → ℝ) (w g : ι → ℝ) : Prop :=
  ∃ D : (ι → ℝ) →L[ℝ] ℝ, HasFDerivAt f D w ∧ ∀ j, D (Pi.single j 1) = g j

theorem HasCoordinates.gradient_eq {f : (ι → ℝ) → X → ℝ} {w g : ι → ℝ} {x : X}
    (h : HasCoordinates (fun u => f u x) w g) (j : ι) : gradient f w x j = g j := by
  obtain ⟨D, hD, hj⟩ := h
  simpa only [gradient, hD.fderiv] using hj j

def tangentKernel (f : (ι → ℝ) → X → ℝ) (w : ι → ℝ) (x y : X) : ℝ :=
  ∑ i, gradient f w x i * gradient f w y i

end TensorEngine.TPCor.NTK
