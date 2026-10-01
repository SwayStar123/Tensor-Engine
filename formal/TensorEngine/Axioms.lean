/- Axioms each claim proof depends on. A proof is complete iff `sorryAx` is absent from its list
   (the standard ones are `propext`, `Classical.choice`, `Quot.sound`).
   `tests/test_claims.py` runs this file and reports the result; it fails if a claim of
   `tensor_engine/claims.py` is missing here. -/
import TensorEngine.Proofs

namespace TensorEngine

#print axioms sum_of_mean_plus_noise_identity_holds
#print axioms sum_of_mean_plus_noise_scaling_holds
#print axioms linear_init_forward_identity_holds
#print axioms linear_init_forward_scaling_holds
#print axioms aligned_update_action_identity_holds
#print axioms aligned_update_action_scaling_holds
#print axioms rms_norm_output_identity_holds
#print axioms rms_norm_output_scaling_holds
#print axioms rope_rotation_identity_holds
#print axioms rope_rotation_scaling_holds
#print axioms attend_mean_plus_noise_identity_holds
#print axioms attend_mean_plus_noise_scaling_holds

-- bridge lemmas from the executable ops to Mathlib sums
#print axioms Ops.sumFin_eq_sum
#print axioms Ops.causalSoftmaxRow_eq
#print axioms Ops.causalSoftmaxRow_sum

end TensorEngine
