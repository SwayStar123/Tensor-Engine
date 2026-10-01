/- Axioms each claim proof depends on. A proof is complete iff `sorryAx` is absent from its list
   (the standard ones are `propext`, `Classical.choice`, `Quot.sound`).
   `tests/test_claims.py` runs this file and reports the result. -/
import TensorEngine.Proofs

namespace TensorEngine

#print axioms sum_of_mean_plus_noise_identity_holds
#print axioms sum_of_mean_plus_noise_scaling_holds
#print axioms linear_init_forward_identity_holds
#print axioms linear_init_forward_scaling_holds
#print axioms aligned_update_action_identity_holds
#print axioms aligned_update_action_scaling_holds

end TensorEngine
