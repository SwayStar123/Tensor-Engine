/- The part of `Proofs/RuleCheck/Forward2.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import TensorEngine.Proofs.RuleCheck.Scale

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

theorem upper_of_val_eq {q : ℝ → ℝ} {e f : Exp} (h : Upper A r q e) (hv : val A r f = val A r e) :
    Upper A r q f := by
  obtain ⟨C, hC⟩ := h
  exact ⟨C, fun N hN => by rw [hv]; exact hC N hN⟩

theorem ok_pure_inj {α : Type} {a b : α} (h : (pure a : Except String α) = .ok b) : a = b := Except.ok.inj h

end TensorEngine.Rules
