/- Proofs of the HeadScores claims (`tensor_engine/claims/head_scores.py`): each identity is the tuple of the theorems
   in `Proofs/HeadScores/` it states, reusing `Positivity.softmax_sum_sq_lower` (K_eff ≤ K) and
   `causalSoftmaxRow_zero_self` (row 0). -/
import TensorEngine.Generated.HeadScores
import TensorEngine.Proofs.HeadScores.Powers
import TensorEngine.Proofs.HeadScores.Softmax
import TensorEngine.Proofs.Positivity.Attention
import TensorEngine.Proofs.AttentionAdam.OutOne

namespace TensorEngine

theorem head_softmax_extremes_identity_holds : head_softmax_extremes_identity :=
  ⟨fun q s _ _ hj hk => HeadScores.weight_ratio q s hj hk,
    fun q s R _ _ hR hj hk hjk => HeadScores.min_weight_range q s R hR hj hk hjk,
    fun q s G _ hk hG => HeadScores.group_le q s G hk hG,
    fun q s r hr hG => HeadScores.sumSq_le_of_groups q s r hr hG,
    fun q s => Positivity.softmax_sum_sq_lower q s,
    fun q G _ hG hk => HeadScores.group_weight_tendsto q G hG hk,
    fun _ s h₀ => Programs.AttentionAdam.Prog.causalSoftmaxRow_zero_self h₀ s⟩

theorem head_share_sup_identity_holds : head_share_sup_identity :=
  ⟨fun D c μ hμ hc hm h => HeadScores.share_le D c μ hμ hc hm h,
    fun x c μ hμ hc hm h => HeadScores.headSq_share_le x c μ hμ hc hm h,
    fun I => HeadScores.shareSup_card I,
    fun A r p V H D T N β hNW I hC hβ hS => HeadScores.headSup_of_shares A r p V H D T N β hNW I hC hβ hS⟩

theorem head_score_powers_identity_holds : head_score_powers_identity :=
  HeadScores.power_recursion

end TensorEngine
