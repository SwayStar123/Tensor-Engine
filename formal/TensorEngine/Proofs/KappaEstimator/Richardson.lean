/- richardson_step_bound and particle_bias_weights: tp.kappa's step and particle extrapolations. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Probability.IdentDistrib
import Mathlib.Analysis.SpecificLimits.Basic

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace KappaEstimator

theorem richardson_step_bound :
  ∀ (κ ρ : ℝ) (x : ℕ → ℝ), 0 ≤ ρ → ρ ^ 2 < 3 / 7 → (∀ j, |x j| ≤ ρ ^ (2 * j) * |x 0|) →
    let q : ℝ := ρ ^ 2 / (1 - ρ ^ 2)
    let κh : ℝ := κ + ∑' j, x j
    let κh2 : ℝ := κ + ∑' j, x j * (1 / 4) ^ (j + 1)
    let T : ℝ := (κh2 - κh) / 3
    let rem : ℝ := (4 * κh2 - κh) / 3 - κ
    Summable x ∧ T = ∑' j, x j * ((1 / 4) ^ (j + 1) - 1) / 3 ∧ rem = ∑' j, x j * ((1 / 4) ^ j - 1) / 3 ∧
      |x 0| * (1 / 4 - q / 3) ≤ |T| ∧ |rem| ≤ |x 0| * q / 3 ∧
      ∀ t : ℝ, |T| ≤ t → |T| + |rem| ≤ 3 * t / (3 - 4 * q) := by
  sorry

theorem particle_bias_weights :
  (∀ (κ c1 c2 c3 V : ℝ) (R : ℝ → ℝ), 0 < V →
    let κN : ℝ → ℝ := fun N => κ * (1 + c1 / N + c2 / N ^ 2 + c3 / N ^ 3) + R N
    (8 * κN (2 * V) - 6 * κN V + κN (V / 2)) / 3
        = κ * (1 + c3 / V ^ 3) + (8 * R (2 * V) - 6 * R V + R (V / 2)) / 3 ∧
      (6 * κN V - κN (V / 2) - 5 * κN (2 * V)) / 3
        = (κN (2 * V) - κ) - κ * c3 / V ^ 3 - (8 * R (2 * V) - 6 * R V + R (V / 2)) / 3) ∧
  (∀ (j : ℕ) (V : ℝ), 0 < V →
    (8 * ((2 * V) ^ j)⁻¹ - 6 * (V ^ j)⁻¹ + ((V / 2) ^ j)⁻¹) / 3 = ((2 : ℝ) ^ j - 6 + 8 / 2 ^ j) / 3 * (V ^ j)⁻¹) ∧
  ((2 : ℝ) ^ 0 - 6 + 8 / 2 ^ 0) / 3 = 1 ∧ ((2 : ℝ) ^ 1 - 6 + 8 / 2 ^ 1) / 3 = 0 ∧
    ((2 : ℝ) ^ 2 - 6 + 8 / 2 ^ 2) / 3 = 0 ∧ ((2 : ℝ) ^ 3 - 6 + 8 / 2 ^ 3) / 3 = 1 := by
  sorry

end KappaEstimator
end TensorEngine
