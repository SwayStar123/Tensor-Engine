/- The all-time width limit of the executed tanh network, with the repo's fixed-time limit discharged. -/
import TensorEngine.Proofs.UniformInTime.Uniform
import TensorEngine.Proofs.Programs.Degenerate.FrozenMlpLimit

open MeasureTheory Filter TensorEngine.Programs TensorEngine.Programs.GenX
open scoped Topology

namespace TensorEngine.UniformInTime.Tanh

/-- For 0 < η ≤ 1/784 and |y| ≤ 2⁻⁷⁹, the executed output converges to `fixedLimit` uniformly in time, in
    probability over the Gaussian initialization. -/
theorem uniform_in_time (η y : ℝ) (hη : 0 < η) (hstep : η ≤ 1 / 784) (hy : |y| ≤ (2 ^ 79 : ℝ)⁻¹) :
    ∀ ε > 0, Tendsto (fun n => weightsLaw n {w | ∃ t, ε ≤
      |netOut Real.tanh (run η y w t).W (run η y w t).U (run η y w t).v input -
        fixedLimit η y t|}) atTop (𝓝 0) :=
  uniform_in_time_of_fixed_time η y hη hstep hy (by
    intro t
    exact tExec_out_limit_free tanh_lip D_lip D_bounds (loss_lip y) (η := η) (T := t) le_rfl)

set_option exponentiation.threshold 2048 in
/-- For 0 < η ≤ 2⁻⁹⁶⁰ and every |y| ≤ 1 (order-one targets), the executed output converges to `fixedLimit`
    uniformly in time, in probability over the Gaussian initialization. -/
theorem uniform_in_time_order_one (η y : ℝ) (hη : 0 < η) (hstep : η ≤ (2 ^ 960 : ℝ)⁻¹) (hy : |y| ≤ 1) :
    ∀ ε > 0, Tendsto (fun n => weightsLaw n {w | ∃ t, ε ≤
      |netOut Real.tanh (run η y w t).W (run η y w t).U (run η y w t).v input -
        fixedLimit η y t|}) atTop (𝓝 0) :=
  uniform_in_time_order_one_of_fixed_time η y hη hstep hy (by
    intro t
    exact tExec_out_limit_free tanh_lip D_lip D_bounds (loss_lip y) (η := η) (T := t) le_rfl)

end TensorEngine.UniformInTime.Tanh

#print axioms TensorEngine.UniformInTime.Tanh.uniform_in_time
#print axioms TensorEngine.UniformInTime.Tanh.uniform_in_time_order_one
