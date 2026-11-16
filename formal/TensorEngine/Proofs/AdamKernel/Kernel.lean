/- damped_derivative_kernel and damped_sign_mixture: the damped derivative's half-line form and bounds, and the damped sign as a sign mixture (P85 (3.12)). -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.Basic
import Mathlib.Basic.Real.Sign

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace AdamKernel

theorem damped_derivative_kernel :
  ∀ v ε : ℝ, 0 < v → 0 < ε →
    let e : ℝ := ε / Real.sqrt v
    let Ke : ℝ := ∫ x in Set.Ioi 0, 2 * e / (x + e) ^ 2 * gaussianPDFReal 0 1 x
    ∫ z, ε / (Real.sqrt v * |z| + ε) ^ 2 ∂(gaussianReal 0 1) = Ke / Real.sqrt v ∧
      0 ≤ Ke ∧ Ke ≤ 2 * gaussianPDFReal 0 1 0 ∧ Ke ≤ 1 / e := by
  sorry

theorem damped_sign_mixture :
  ∀ η t : ℝ, 0 < η →
    (∫ n, η / (2 * (η + |n|) ^ 2) = 1) ∧
      ∫ n, Real.sign (t + n) * (η / (2 * (η + |n|) ^ 2)) = t / (|t| + η) := by
  sorry

end AdamKernel
end TensorEngine
