import Mathlib.Topology.Algebra.InfiniteSum.Real
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Geometric interpolation error

Successive interpolation errors bounded by a geometric sequence give an explicit bound on the
distance from any finite interpolation level to its limit.
-/

namespace TensorEngine.Readouts

open Filter Topology

/-- A geometric increment envelope gives the explicit denominator in the chaining bound. -/
theorem geometric_interpolation_chaining_bound {X : Type*} [PseudoMetricSpace X]
    (I : ℕ → X) (f : X) (A r : ℝ) (hr0 : 0 ≤ r) (hr1 : r < 1)
    (hstep : ∀ j, dist (I j) (I (j + 1)) ≤ A * r ^ (j + 1))
    (hlim : Tendsto I atTop (𝓝 f)) (J : ℕ) :
    dist f (I J) ≤ A * r ^ (J + 1) / (1 - r) := by
  rw [dist_comm]
  have hsum : Summable (fun n : ℕ ↦ A * r ^ (n + 1)) := by
    have hrnorm : ‖r‖ < 1 := by
      simpa [Real.norm_eq_abs, abs_of_nonneg hr0]
    exact (summable_geometric_of_norm_lt_one hrnorm).mul_left A |>.comp_injective
      Nat.succ_injective
  have h := dist_le_tsum_of_dist_le_of_tendsto (fun n ↦ A * r ^ (n + 1))
    (fun n ↦ by simpa [Nat.add_comm] using hstep n) hsum hlim J
  calc
    dist (I J) f ≤ ∑' n : ℕ, A * r ^ (J + n + 1) := h
    _ = A * r ^ (J + 1) / (1 - r) := by
      rw [show (fun n : ℕ ↦ A * r ^ (J + n + 1)) =
          fun n ↦ (A * r ^ (J + 1)) * r ^ n by
        funext n
        rw [pow_add]
        ring]
      rw [tsum_mul_left, tsum_geometric_of_lt_one hr0 hr1]
      rfl

end TensorEngine.Readouts
