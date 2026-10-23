/- Gaussian entries give the moment fields of the forward claim: an init matrix W0 = sd Z with Z of independent
   standard Gaussian entries has L² entries, orthogonal entries within a row and second moment sd². -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.FunProp
import TensorEngine.Proofs.ElementwiseBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

variable {Ω : Type} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

theorem memLp_of_stdGauss {X : Ω → ℝ} (h : HasLaw X (gaussianReal 0 1)) : MemLp X 2 := by
  have h2 := memLp_id_gaussianReal (μ := 0) (v := 1) 2
  have := (memLp_map_measure_iff (aestronglyMeasurable_id) h.aemeasurable).1
    (by rw [h.map_eq]; simpa using h2)
  simpa [Function.comp_def] using this

theorem integral_of_stdGauss {X : Ω → ℝ} (h : HasLaw X (gaussianReal 0 1)) : ∫ ω, X ω = 0 := by
  rw [h.integral_eq, integral_id_gaussianReal]

theorem integral_sq_of_stdGauss {X : Ω → ℝ} (h : HasLaw X (gaussianReal 0 1)) : ∫ ω, (X ω) ^ 2 = 1 := by
  have h1 : ∫ ω, (X ω) ^ 2 = ∫ x : ℝ, x ^ 2 ∂(gaussianReal 0 1) :=
    h.integral_comp (f := fun x : ℝ => x ^ 2) (by fun_prop)
  rw [h1]
  simpa using integral_sq_gaussianReal_zero 1

theorem integral_mul_of_stdGauss {X Y : Ω → ℝ} (hX : HasLaw X (gaussianReal 0 1)) (hY : HasLaw Y (gaussianReal 0 1))
    (hind : IndepFun X Y) : ∫ ω, X ω * Y ω = 0 := by
  have h2 := hind.integral_mul_eq_mul_integral (memLp_of_stdGauss hX).aestronglyMeasurable
    (memLp_of_stdGauss hY).aestronglyMeasurable
  rw [integral_of_stdGauss hX, zero_mul] at h2
  exact h2

end TensorEngine.Rules.Trained
