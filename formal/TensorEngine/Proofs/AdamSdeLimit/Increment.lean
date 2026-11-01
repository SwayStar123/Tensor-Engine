/- The horizon increment S(r) = Σ_t u_t(r) of K Adam steps at shift r, for general rows (`claims/adam_sde_limit.py`;
   its bounds are in `Efree.lean`). -/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.MeasureTheory.Function.SpecialFunctions.Basic

noncomputable section

namespace TensorEngine.AdamSdeLimit

variable {K : ℕ}

/-- Step t at shift r as a function of the innovations x. -/
def stepAt (a c : Fin K → Fin K → ℝ) (e r : ℝ) (t : Fin K) (x : Fin K → ℝ) : ℝ :=
  (∑ k, a t k * (r + x k)) / (Real.sqrt (∑ k, c t k * (r + x k) ^ 2) + e)

/-- The horizon increment S(r) = Σ_t u_t(r). -/
def incr (a c : Fin K → Fin K → ℝ) (e r : ℝ) (x : Fin K → ℝ) : ℝ := ∑ t, stepAt a c e r t x

lemma measurable_incr (a c : Fin K → Fin K → ℝ) (e r : ℝ) : Measurable (incr a c e r) := by
  unfold incr stepAt
  fun_prop

/-- (Σ_t y_t)² ≤ K Σ_t y_t². -/
lemma sq_sum_le (y : Fin K → ℝ) : (∑ t, y t) ^ 2 ≤ K * ∑ t, y t ^ 2 := by
  simpa using sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := y)

end TensorEngine.AdamSdeLimit
