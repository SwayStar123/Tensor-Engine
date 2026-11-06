/- Proofs of the SinkhornSensitivity claims (`tensor_engine/claims/sinkhorn_sensitivity.py`): the executed
   `Ops.sinkhorn`'s log-sensitivity, column-sum value and column-sum sensitivity. -/
import TensorEngine.Generated.SinkhornSensitivity
import TensorEngine.Proofs.SinkhornSensitivity.Balanced
import TensorEngine.Proofs.SinkhornSensitivity.BlockForced
import TensorEngine.Proofs.SinkhornSensitivity.BlockOsc
import TensorEngine.Proofs.SinkhornSensitivity.Conditional
import TensorEngine.Proofs.SinkhornSensitivity.Constants
import TensorEngine.Proofs.SinkhornSensitivity.Defs
import TensorEngine.Proofs.SinkhornSensitivity.Executed
import TensorEngine.Proofs.SinkhornSensitivity.FixedRatios
import TensorEngine.Proofs.SinkhornSensitivity.Interval
import TensorEngine.Proofs.SinkhornSensitivity.Iterates
import TensorEngine.Proofs.SinkhornSensitivity.LogSumExp
import TensorEngine.Proofs.SinkhornSensitivity.Oscillation
import TensorEngine.Proofs.SinkhornSensitivity.Potential
import TensorEngine.Proofs.SinkhornSensitivity.Scalar
import TensorEngine.Proofs.SinkhornSensitivity.Segment
import TensorEngine.Proofs.SinkhornSensitivity.SweepDeriv
import TensorEngine.Proofs.SinkhornSensitivity.SweepHessian
import TensorEngine.Proofs.SinkhornSensitivity.SweepJacobian

namespace TensorEngine

-- PLACEHOLDER: to be proved by the Lean agent (S3, value, S5b of the claim).
theorem sinkhorn_column_sensitivity_identity_holds : sinkhorn_column_sensitivity_identity := by
  sorry


-- A corollary of the identity (its third conjunct).
theorem sinkhorn_column_sensitivity_column_sum_sensitivity_holds : sinkhorn_column_sensitivity_column_sum_sensitivity :=
  sinkhorn_column_sensitivity_identity_holds.2.2

end TensorEngine
