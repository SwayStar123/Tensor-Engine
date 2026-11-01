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

theorem classifier_pure_model_function : prune [] = [] := rfl

theorem classifier_exponent_literal_only : PreNorm.width (-1) = PreNorm.width (-1) := rfl

theorem classifier_exponent_algebra_only (e : Exp) : e.max e = e.max e := rfl

theorem classifier_value_type_only (_ : ChangeVal) : True := trivial

theorem classifier_literal_table : PreNorm.vals.length = 10 := rfl

theorem classifier_applies_literal_table : PreNorm.vals.length = 10 := classifier_literal_table

structure ClassifierBundle : Prop where
  holds : PreNorm.vals.length = 10

theorem classifier_reads_bundle (b : ClassifierBundle) : PreNorm.vals.length = 10 := b.holds

/-! Via-use credit through a definition: each `_holds` applies a shared step and a definition (a hypothesis bundle)
    whose value applies an own-area lemma; only `classifier_lemma_used` has a user. The two definitions' proofs have
    different types: Lean shares auxiliary proofs of equal type. -/

theorem classifier_lemma_used : PreNorm.vals.length = 10 := rfl

theorem classifier_lemma_unused : PreNorm.vals.length = 10 := rfl

def classifier_build_used : { n : Nat // n = PreNorm.vals.length } := ⟨10, classifier_lemma_used.symm⟩

def classifier_build_unused : { n : Nat // PreNorm.vals.length = n } := ⟨10, classifier_lemma_unused⟩

theorem classifier_step {p : Nat → Prop} (b : Subtype p) : p b.1 := b.2

theorem classifier_holds_used : classifier_build_used.1 = PreNorm.vals.length :=
  classifier_step classifier_build_used

theorem classifier_holds_unused : PreNorm.vals.length = classifier_build_unused.1 :=
  classifier_step classifier_build_unused

theorem classifier_uses_step : (⟨PreNorm.vals.length, rfl⟩ : { n : Nat // n = PreNorm.vals.length }).1 =
    PreNorm.vals.length := classifier_step (p := (· = PreNorm.vals.length)) ⟨_, rfl⟩

theorem classifier_uses_lemma : PreNorm.vals.length = 10 ∧ True := ⟨classifier_lemma_used, trivial⟩

end TensorEngine.Rules
