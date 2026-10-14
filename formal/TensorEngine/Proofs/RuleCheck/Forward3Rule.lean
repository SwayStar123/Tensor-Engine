/- The part of `Proofs/RuleCheck/Forward3.lean` with the results about the rule model's records and helpers. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.ScaleRule

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

theorem prune_ne_nil {ts : List Exp} (h : ts ≠ []) : prune ts ≠ [] := by
  obtain ⟨t, ht⟩ := List.exists_mem_of_ne_nil ts h
  obtain ⟨u, hu, -⟩ := prune_dominates ts t ht
  exact List.ne_nil_of_mem hu

end TensorEngine.Rules
