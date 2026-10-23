/- Regression fixtures for the statement classifier in `tools/lean_decl_deps.lean`. -/
import TensorEngine.Rules.Claims.AddForward
import TensorEngine.Rules.Gains

namespace TensorEngine.Rules

theorem classifier_ruleM_data_only (_ : RuleM Nat) : True := trivial

theorem classifier_claim_data_only (_ : Claim) : True := trivial

theorem classifier_claim_constant_only : Claims.ADD_FORWARD = Claims.ADD_FORWARD := rfl

def EffectiveCountRuns : Prop := ∀ size how dilutedBy, ∃ result, (effectiveCount size how dilutedBy).run {} = result

theorem classifier_effectiveCount_via_predicate (h : EffectiveCountRuns) : EffectiveCountRuns := h

end TensorEngine.Rules
