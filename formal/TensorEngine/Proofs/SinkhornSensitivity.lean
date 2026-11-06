/- Proofs of the SinkhornSensitivity claims (`tensor_engine/claims/sinkhorn_sensitivity.py`): the executed
   `Ops.sinkhorn`'s log-sensitivity, column-sum value and column-sum sensitivity. -/
import TensorEngine.Generated.SinkhornSensitivity
import TensorEngine.Proofs.SinkhornSensitivity.Column
import TensorEngine.Proofs.SinkhornSensitivity.ColumnValue
import TensorEngine.Proofs.SinkhornSensitivity.Divisors
import TensorEngine.Proofs.SinkhornSensitivity.Iterates
import TensorEngine.Proofs.SinkhornSensitivity.Main
import TensorEngine.Proofs.SinkhornSensitivity.UniformMain

namespace TensorEngine

theorem sinkhorn_column_sensitivity_identity_holds : sinkhorn_column_sensitivity_identity := by
  unfold sinkhorn_column_sensitivity_identity
  refine ⟨?_, ?_, ?_⟩
  · intro n ε H K Z E i j hn hε0 hε1 hK hZ hE
    exact SinkhornSensitivity.sinkhorn_log_sensitivity hn ε H hε0 hε1 Z E hZ hE K hK i j
  · intro n ε H K Z j hn hε0 hε1 hK hZ
    exact SinkhornSensitivity.sinkhorn_column_value hn hε0 hε1 hZ K hK j
  · exact SinkhornSensitivity.sinkhorn_column_sensitivity_uniform


-- A corollary of the identity (its third conjunct).
theorem sinkhorn_column_sensitivity_column_sum_sensitivity_holds : sinkhorn_column_sensitivity_column_sum_sensitivity :=
  by
    unfold sinkhorn_column_sensitivity_column_sum_sensitivity
    exact sinkhorn_column_sensitivity_identity_holds.2.2

#print axioms sinkhorn_column_sensitivity_identity_holds
#print axioms sinkhorn_column_sensitivity_column_sum_sensitivity_holds

end TensorEngine
