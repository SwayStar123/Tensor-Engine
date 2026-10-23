/- The part of `Proofs/RuleCheck/Forward3.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Rules.Claim

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

theorem run_map_ok {α β : Type} (f : α → β) (m : RuleM α) (s : Effects) (b : β) (s' : Effects)
    (h : (f <$> m).run s = .ok (b, s')) : ∃ a, m.run s = .ok (a, s') ∧ b = f a := by
  rw [StateT.run_map] at h
  cases hm : m.run s with
  | error e => rw [hm] at h; cases h
  | ok v =>
    rw [hm] at h
    obtain ⟨a, s1⟩ := v
    have := Except.ok.inj h
    simp only [Prod.mk.injEq] at this
    obtain ⟨rfl, rfl⟩ := this
    exact ⟨a, rfl, rfl⟩

end TensorEngine.Rules
