/- Elementary `L²` identities for real functions (Jensen for the square, expansion of `(f ± g)²`). -/
import Mathlib.Probability.Moments.Variance

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.L2

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f g : Ω → ℝ}

/-- Jensen for the square: `(E f)² ≤ E f²`. -/
lemma sq_integral_le [IsProbabilityMeasure μ] (hf : MemLp f 2 μ) :
    (∫ x, f x ∂μ) ^ 2 ≤ ∫ x, f x ^ 2 ∂μ := by
  have h := variance_eq_sub hf
  simp only [Pi.pow_apply] at h
  linarith [variance_nonneg f μ]

lemma integral_add_sq (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    ∫ x, (f x + g x) ^ 2 ∂μ
      = ∫ x, f x ^ 2 ∂μ + 2 * ∫ x, f x * g x ∂μ + ∫ x, g x ^ 2 ∂μ := by
  have hfg : Integrable (fun x => f x * g x) μ := hf.integrable_mul hg
  have h : ∀ x, (f x + g x) ^ 2 = f x ^ 2 + 2 * (f x * g x) + g x ^ 2 := fun x => by ring
  simp only [h]
  have i3 : Integrable (fun x => f x ^ 2 + 2 * (f x * g x)) μ :=
    hf.integrable_sq.add (hfg.const_mul 2)
  rw [integral_add i3 hg.integrable_sq, integral_add hf.integrable_sq (hfg.const_mul 2),
    integral_const_mul]

lemma integral_sub_sq (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    ∫ x, (f x - g x) ^ 2 ∂μ
      = ∫ x, f x ^ 2 ∂μ - 2 * ∫ x, f x * g x ∂μ + ∫ x, g x ^ 2 ∂μ := by
  have := integral_add_sq hf hg.neg
  simpa [sub_eq_add_neg, integral_neg, mul_neg] using this

end TensorEngine.L2
