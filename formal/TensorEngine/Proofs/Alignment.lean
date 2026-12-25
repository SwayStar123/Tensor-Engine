/- Proofs of the Alignment claims (`tensor_engine/claims/alignment.py`): the update's alignment decomposition, the
   inputs' participation rank, the in-batch self term and a noise-dominated normalised step's linear action. -/
import TensorEngine.Proofs.Alignment.Decomposition

namespace TensorEngine

theorem update_alignment_decomposition_identity_holds : update_alignment_decomposition_identity :=
  Alignment.update_alignment_decomposition

theorem input_participation_rank_identity_holds : input_participation_rank_identity :=
  Alignment.input_participation_rank

theorem in_batch_self_term_identity_holds : in_batch_self_term_identity := Alignment.in_batch_self_term

theorem normalised_linear_action_identity_holds : normalised_linear_action_identity :=
  Alignment.normalised_linear_action

end TensorEngine
