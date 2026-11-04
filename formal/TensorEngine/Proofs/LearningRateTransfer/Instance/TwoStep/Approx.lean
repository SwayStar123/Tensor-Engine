import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Nodes
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Mixture

/-! The two-step certificate's tolerances of the erf mixture (P5e (36)–(37)): |tanh − φ̃| ≤ 1/4800 and
|d − d̃| ≤ 1/2850 everywhere, from the node checks at j/128 (`Check.nodes_ok`) by `Window.approx_within`. -/

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

open Window

/-- The tolerance of the tanh replacement. -/
def tol0 : ℝ := 1 / 4800

/-- The tolerance of the d replacement. -/
def tol1 : ℝ := 1 / 2850

theorem approx_two_step : ApproxWithin tol0 tol1 :=
  approx_within (N := 128) (by norm_num) (Check.node_bounds_of fun j hj => TwoStep.Check.nodes_ok j (by omega))
    (by norm_num [tol0]) (by norm_num [tol1]) (by norm_num [tol0]) (by norm_num [tol1])

#print axioms approx_two_step

end TensorEngine.LearningRateTransfer.Instance
