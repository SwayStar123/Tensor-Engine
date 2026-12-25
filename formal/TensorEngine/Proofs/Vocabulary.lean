/- Proofs of the Vocabulary claims (`tensor_engine/claims/vocabulary.py`): the cross-entropy cotangent's norms and
   head backward bound, the Zipf law's Rényi sums, a lookup row's gradient and Adam moments, the softmax init loss. -/
import TensorEngine.Proofs.Vocabulary.Cotangent
import TensorEngine.Proofs.Vocabulary.Loss
import TensorEngine.Proofs.Vocabulary.Renyi
import TensorEngine.Proofs.Vocabulary.Rows

namespace TensorEngine

theorem ce_cotangent_norms_identity_holds : ce_cotangent_norms_identity := Vocabulary.ce_cotangent_norms

theorem ce_head_backward_bound_identity_holds : ce_head_backward_bound_identity := Vocabulary.ce_head_backward_bound

theorem zipf_renyi_exponent_identity_holds : zipf_renyi_exponent_identity := Vocabulary.zipf_renyi_exponent

theorem row_gradient_moments_identity_holds : row_gradient_moments_identity := Vocabulary.row_gradient_moments

theorem sparse_row_adam_moments_identity_holds : sparse_row_adam_moments_identity :=
  Vocabulary.sparse_row_adam_moments

theorem softmax_init_loss_identity_holds : softmax_init_loss_identity := Vocabulary.softmax_init_loss

end TensorEngine
