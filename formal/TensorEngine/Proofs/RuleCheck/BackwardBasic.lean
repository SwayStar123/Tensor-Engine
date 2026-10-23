/- The part of `Proofs/RuleCheck/Backward.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import TensorEngine.Proofs.RuleCheck.Scale

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

theorem run_bind_ok' {α β : Type} (m : RuleM α) (f : α → RuleM β) (s : Effects) (ts : β) (s' : Effects)
    (h : (m >>= f).run s = .ok (ts, s')) : ∃ a s1, m.run s = .ok (a, s1) ∧ (f a).run s1 = .ok (ts, s') := by
  rw [StateT.run_bind] at h
  cases hm : m.run s with
  | error e => rw [hm] at h; cases h
  | ok v => rw [hm] at h; exact ⟨v.1, v.2, rfl, h⟩

theorem upperSum_append {q q1 q2 : ℝ → ℝ} {ts1 ts2 : List Exp} (h1 : UpperSum A r q1 ts1)
    (h2 : UpperSum A r q2 ts2) (hq : ∀ N : ℝ, 1 ≤ N → q N ≤ q1 N + q2 N) : UpperSum A r q (ts1 ++ ts2) := by
  obtain ⟨C1, hC1⟩ := h1
  obtain ⟨C2, hC2⟩ := h2
  refine ⟨max C1 0 + max C2 0, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hS : ∀ ts : List Exp, 0 ≤ (ts.map fun t => N ^ (2 * val A r t)).sum := fun ts =>
    List.sum_nonneg fun x hx => by
      obtain ⟨u, _, rfl⟩ := List.mem_map.mp hx
      exact Real.rpow_nonneg hN0.le _
  have e1 := (hC1 N hN).trans (mul_le_mul_of_nonneg_right (le_max_left C1 0) (hS ts1))
  have e2 := (hC2 N hN).trans (mul_le_mul_of_nonneg_right (le_max_left C2 0) (hS ts2))
  simp only [List.map_append, List.sum_append]
  have := hS ts1; have := hS ts2
  nlinarith [hq N hN, le_max_right C1 0, le_max_right C2 0]

end TensorEngine.Rules
