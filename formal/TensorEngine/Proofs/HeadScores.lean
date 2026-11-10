/- Proofs of the HeadScores claims (`tensor_engine/claims/head_scores.py`): each identity is the tuple of the theorems
   in `Proofs/HeadScores/` it states. -/
import TensorEngine.Generated.HeadScores
import TensorEngine.Proofs.HeadScores.Softmax

namespace TensorEngine

theorem head_softmax_extremes_identity_holds : head_softmax_extremes_identity :=
  ⟨fun q s _ _ hj hk => HeadScores.weight_ratio q s hj hk,
    fun q s _ _ hj hk => HeadScores.weight_le_exp_gap q s hj hk,
    fun q s r hr hG => HeadScores.tied_keys q s r hr hG,
    fun q G _ hG hk => HeadScores.group_weight_tendsto q G hG hk⟩

theorem head_share_sup_identity_holds : head_share_sup_identity :=
  fun A r p V H D T N β hNW I hC hβ hS => HeadScores.headSup_of_shares A r p V H D T N β hNW I hC hβ hS

end TensorEngine
