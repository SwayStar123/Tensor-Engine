/- Proofs of the generated claim statements of area UpdateActions (`TensorEngine/Generated/UpdateActions.lean`, generated
   from `tensor_engine/claims/update_actions.py`). One `<claim>_identity_holds` per claim. Lemmas under `Proofs/UpdateActions/`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.UpdateActions
import TensorEngine.Proofs.UpdateActions.SignGaussian
import TensorEngine.Proofs.RuleCheck.Backward3Model
import TensorEngine.Proofs.RuleCheck.Bridge3
import TensorEngine.Proofs.RuleCheck.Link
import TensorEngine.Proofs.RuleCheck.Link2
import TensorEngine.Proofs.RuleCheck.Link8
import TensorEngine.Proofs.RuleCheck.Link9
import TensorEngine.Proofs.RuleCheck.Param
import TensorEngine.Proofs.UpdateActions.Witness

open MeasureTheory ProbabilityTheory

namespace TensorEngine

theorem bounded_matrix_action_identity_holds : bounded_matrix_action_identity := by
  refine ⟨fun m n W u => Rules.Actions.opBound_frobenius W u, fun m n q W h u => ?_, fun m n k s2 W hm hn h u => ?_,
    fun m n T W s2 h u => ?_⟩
  · exact (Rules.Actions.opBound_of_entries h) u
  · exact Rules.Actions.meanSquare_linear_le h hm hn k u
  · have := Rules.Actions.opBound_sum (Finset.univ : Finset (Fin T)) W s2 (fun t _ => h t) u
    simpa [Finset.card_univ, Fintype.card_fin] using this

theorem muon_operator_norm_identity_holds : muon_operator_norm_identity := by
  intro m n steps eps heps g u
  exact Rules.Actions.orthogonalise_opBound steps eps heps g u

theorem adam_direction_bound_identity_holds : adam_direction_bound_identity :=
  ⟨fun b1 b2 ε hb1 hb hb2 hε g t => Rules.Actions.abs_adamDir_le hb1 hb hb2 hε g t,
    fun b1 b2 ε hb1 hb1' hb2 hb2' hε g t ht => Rules.Actions.abs_adamDir_le_cs hb1 hb1' hb2 hb2' hε g ht,
    fun b ε hb hb' hε g t ht => Rules.Actions.abs_adamDir_le_one_of_eq hb hb' hε g ht,
    fun b1 b2 g s => Rules.Actions.abs_lionDir_le b1 b2 g s, fun b g s => Rules.Actions.sgdBuf_eq b g s⟩

theorem sign_row_action_identity_holds : sign_row_action_identity := by
  intro Ω _ _ n X W b P hP hX hWm hW hind hcoh
  exact Rules.Actions.integral_sq_sum_coherent X W hP hX hWm hW hind hcoh

theorem sign_gaussian_model_identity_holds : sign_gaussian_model_identity := by
  intro Ω _ _ n c hc v hv X R hind hXR hX hR
  exact Rules.Actions.sign_gaussian_row_action hc hv X R hind hXR hX hR

theorem update_gains_cover_identity_holds : update_gains_cover_identity :=
  Rules.Actions.gainsCoverStatement_holds

theorem adam_actions_identity_holds : adam_actions_identity :=
  ⟨Rules.Actions.adamActionsStatement_holds, Rules.Actions.adamCsActionsStatement_holds,
    Rules.Actions.lionActionsStatement_holds⟩

theorem sign_coherent_actions_identity_holds : sign_coherent_actions_identity :=
  Rules.Actions.signCoherentActionsStatement_holds

theorem muon_actions_identity_holds : muon_actions_identity := Rules.Actions.muonActionsStatement_holds

theorem sgd_actions_identity_holds : sgd_actions_identity := Rules.Actions.sgdActionsStatement_holds

end TensorEngine
