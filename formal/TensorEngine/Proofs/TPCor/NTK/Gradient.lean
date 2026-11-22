import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

noncomputable section

namespace TensorEngine.TPCor.NTK

variable {ι X : Type*} [Fintype ι] [DecidableEq ι]

/-- Coordinate derivative in the unscaled parameter, as in TP2 `eqn:NTKparam` [M:165-172]. -/
def gradient (f : (ι → ℝ) → X → ℝ) (w : ι → ℝ) (x : X) (i : ι) : ℝ :=
  fderiv ℝ (fun u => f u x) w (Pi.single i 1)

def tangentKernel (f : (ι → ℝ) → X → ℝ) (w : ι → ℝ) (x y : X) : ℝ :=
  ∑ i, gradient f w x i * gradient f w y i

end TensorEngine.TPCor.NTK
