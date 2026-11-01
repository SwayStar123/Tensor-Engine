/- Minkowski for standard deviations (`claims/adam_sde_limit.py`): |√Var(X + Y) − √Var X| ≤ √Var Y for X, Y ∈ L²
   (Cauchy–Schwarz for the covariance from the nonnegative quadratic t ↦ Var(t X + Y)). -/
import Mathlib.Probability.Moments.Variance
import Mathlib.Algebra.QuadraticDiscriminant

open MeasureTheory ProbabilityTheory

namespace TensorEngine.AdamSdeLimit

variable {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ] {X Y : Ω → ℝ}

lemma covariance_sq_le (hX : MemLp X 2 μ) (hY : MemLp Y 2 μ) : cov[X, Y; μ] ^ 2 ≤ Var[X; μ] * Var[Y; μ] := by
  have hq : ∀ t : ℝ, 0 ≤ Var[X; μ] * (t * t) + 2 * cov[X, Y; μ] * t + Var[Y; μ] := fun t => by
    have h := variance_fun_add (hX.const_mul t) hY
    rw [variance_const_mul, covariance_const_mul_left] at h
    have := variance_nonneg (fun ω => t * X ω + Y ω) μ
    nlinarith
  have := discrim_le_zero hq
  unfold discrim at this
  nlinarith

lemma abs_sqrt_variance_add_sub_le (hX : MemLp X 2 μ) (hY : MemLp Y 2 μ) :
    |Real.sqrt Var[fun ω => X ω + Y ω; μ] - Real.sqrt Var[X; μ]| ≤ Real.sqrt Var[Y; μ] := by
  have hvX := variance_nonneg X μ
  have hvY := variance_nonneg Y μ
  have hc : |cov[X, Y; μ]| ≤ Real.sqrt Var[X; μ] * Real.sqrt Var[Y; μ] := by
    rw [← Real.sqrt_mul hvX, ← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt (covariance_sq_le hX hY)
  have hadd := variance_fun_add hX hY
  have sX := Real.sq_sqrt hvX
  have sY := Real.sq_sqrt hvY
  have h0X := Real.sqrt_nonneg Var[X; μ]
  have h0Y := Real.sqrt_nonneg Var[Y; μ]
  have hup : Var[fun ω => X ω + Y ω; μ] ≤ (Real.sqrt Var[X; μ] + Real.sqrt Var[Y; μ]) ^ 2 := by
    nlinarith [le_abs_self cov[X, Y; μ]]
  have hlow : (Real.sqrt Var[X; μ] - Real.sqrt Var[Y; μ]) ^ 2 ≤ Var[fun ω => X ω + Y ω; μ] := by
    nlinarith [neg_abs_le cov[X, Y; μ]]
  have u := Real.sqrt_le_sqrt hup
  have l := Real.sqrt_le_sqrt hlow
  rw [Real.sqrt_sq (by positivity)] at u
  rw [Real.sqrt_sq_eq_abs] at l
  rw [abs_sub_le_iff]
  constructor
  · linarith
  · linarith [le_abs_self (Real.sqrt Var[X; μ] - Real.sqrt Var[Y; μ])]

end TensorEngine.AdamSdeLimit
