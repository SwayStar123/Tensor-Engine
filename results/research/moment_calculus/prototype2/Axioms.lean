/- Axiom audit of the Gram calculus: soundness theorems and every certified instance. -/
import TensorEngine.GramProto.Instances

#print axioms TensorEngine.Gram.expand
#print axioms TensorEngine.Gram.expand_affine
#print axioms TensorEngine.Gram.expand_orth
#print axioms TensorEngine.Gram.expand_affine_orth
#print axioms TensorEngine.Gram.expand_mean_noise
#print axioms TensorEngine.Gram.expand_ge_diag
#print axioms TensorEngine.Gram.mean_noise_moment
#print axioms TensorEngine.Gram.expand_rows
#print axioms TensorEngine.Gram.entry_vec_indep
#print axioms TensorEngine.Gram.mask_moments
#print axioms TensorEngine.GramInst.weighted_sum_orthogonal
#print axioms TensorEngine.GramInst.add_forward
#print axioms TensorEngine.GramInst.residual_forward
#print axioms TensorEngine.GramInst.sum_of_mean_plus_noise
#print axioms TensorEngine.GramInst.attend_mean_plus_noise
#print axioms TensorEngine.GramInst.grouped_member_sum
#print axioms TensorEngine.GramInst.linear_init_forward
#print axioms TensorEngine.GramInst.linear_backward_random
#print axioms TensorEngine.GramInst.independent_update_action
#print axioms TensorEngine.GramInst.dropout_noise_sum
#print axioms TensorEngine.GramInst.attend_backward_values
#print axioms TensorEngine.GramInst.attend_backward_probs
#print axioms TensorEngine.GramInst.contract_backward_keys
#print axioms TensorEngine.GramInst.contract_backward_queries
#print axioms TensorEngine.GramInst.noncancel_sum
#print axioms TensorEngine.GramInst.mul_forward
#print axioms TensorEngine.GramInst.delta_rule_readout_moment
#print axioms TensorEngine.GramInst.coefficient_gradient
#print axioms TensorEngine.GramInst.gain_param_gradient
#print axioms TensorEngine.GramInst.broadcast_backward_sum
