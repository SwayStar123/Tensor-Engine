import TensorEngine.Proofs.RuleCheck.PerOp7
namespace TensorEngine.Rules
open Exp Claims

/-- The computation keeps the emitted terms (it emits nothing). -/
def KE {α : Type} (m : RuleM α) : Prop := ∀ s a s', m.run s = .ok (a, s') → s'.emits = s.emits

theorem ke_pure {α : Type} (a : α) : KE (pure a : RuleM α) := by
  intro s b s' h; cases h; rfl
theorem ke_throw {α : Type} (e : String) : KE (throw e : RuleM α) := by
  intro s b s' h; cases h
theorem ke_bind {α β : Type} {m : RuleM α} {f : α → RuleM β} (hm : KE m) (hf : ∀ a, KE (f a)) : KE (m >>= f) := by
  intro s b s' h
  obtain ⟨a, s1, h1, h2⟩ := run_bind_ok' _ _ _ _ _ h
  rw [hf a s1 b s' h2, hm s a s1 h1]
theorem ke_map {α β : Type} {m : RuleM α} (f : α → β) (hm : KE m) : KE (f <$> m) := by
  intro s b s' h
  obtain ⟨a, h1, rfl⟩ := run_map_ok _ _ _ _ _ h
  exact hm s a s' h1
theorem ke_ite {α : Type} (c : Prop) [Decidable c] {m1 m2 : RuleM α} (h1 : KE m1) (h2 : KE m2) :
    KE (if c then m1 else m2) := by
  split_ifs; exact h1; exact h2
theorem ke_lift {α : Type} (e : Except String α) : KE (StateT.lift e : RuleM α) := by
  intro s a s' h
  simp only [StateT.run, StateT.lift] at h
  cases e with
  | error x => cases h
  | ok v => cases h; rfl
theorem ke_requireLe (e b : Exp) : KE (requireLe e b) := by
  intro s a s' h; cases h; rfl
theorem ke_need {α : Type} (o : Option α) (w : String) : KE (need o w) := by
  cases o <;> [exact ke_throw _; exact ke_pure _]

example (op : OpInfo) (hk : op.kind = "act") (xs ds p ctx) : KE (delta op xs ds p ctx) := by
  simp (config := { decide := true }) only [delta, hk, ↓reduceIte]
  trace_state
  sorry
