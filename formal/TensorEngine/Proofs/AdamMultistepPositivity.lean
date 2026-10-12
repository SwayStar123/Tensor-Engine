import TensorEngine.Generated.AdamMultistepPositivity

namespace TensorEngine

open Programs.Training

theorem adam_relu_dead_row_identity_holds : adam_relu_dead_row_identity := by
  intro d η ε β₁ β₂ ξ θ r hdead t
  induction t with
  | zero => rfl
  | succ t ih =>
      have hn : ¬0 < hu (Fin.init r) ξ := not_lt_of_ge hdead
      have hz : max (hu (Fin.init r) ξ) 0 = 0 := max_eq_right hdead
      simp only [rsA]
      rw [ih]
      simp [rsA, Ops.relu, Ops.reluVjp, hn, hz]

end TensorEngine
