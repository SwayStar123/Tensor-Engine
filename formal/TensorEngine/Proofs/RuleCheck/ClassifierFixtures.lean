/- Regression fixtures for the statement classifier in `tools/lean_decl_deps.lean`. -/
import TensorEngine.Rules.Claims.AddForward
import TensorEngine.Rules.Gains
import TensorEngine.Proofs.TrainedDeep.ModelBasic

namespace TensorEngine.Rules

theorem classifier_ruleM_data_only (_ : RuleM Nat) : True := trivial

theorem classifier_claim_data_only (_ : Claim) : True := trivial

theorem classifier_claim_constant_only : Claims.ADD_FORWARD = Claims.ADD_FORWARD := rfl

def EffectiveCountRuns : Prop := ∀ size how dilutedBy, ∃ result, (effectiveCount size how dilutedBy).run {} = result

theorem classifier_effectiveCount_via_predicate (h : EffectiveCountRuns) : EffectiveCountRuns := h

theorem classifier_exponent_literal_only : PreNorm.width (-1) = PreNorm.width (-1) := rfl

theorem classifier_value_type_only (_ : ChangeVal) : True := trivial

theorem classifier_model_value : PreNorm.vals.length = 10 := rfl

end TensorEngine.Rules
