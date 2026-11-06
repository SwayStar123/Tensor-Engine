/- The part of `Proofs/RuleCheck/Link5.lean` with the results that use proven claims. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.Routing
import TensorEngine.Proofs.RuleCheck.Link5Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

section Defs

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

end Defs

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]

/-- An activation claims.ACT_LIPSCHITZ covers: ms(f(x + d) - f(x)) ≤ (7/4)² ms d for every x and d, one uniform
    bound at least every `k_lipschitz_<fn>`. -/
theorem act_change_le (f : String)
    (hf : f = "relu" ∨ f = "tanh" ∨ f = "sigmoid" ∨ f = "silu" ∨ f = "gelu" ∨ f = "identity" ∨ f = "relu6" ∨
      f = "hardsigmoid" ∨ f = "hardswish" ∨ f = "gelu_tanh" ∨ f = "sin" ∨ f = "bounded_decay")
    (n : ℕ) (x d : Fin n → ℝ) :
    Ops.meanSquare n (fun i => actFn f (x i + d i) - actFn f (x i)) ≤ (7 / 4) ^ 2 * Ops.meanSquare n d := by
  have h0 := Ops.meanSquare_nonneg n d
  have key : ∀ {c A : ℝ}, 0 ≤ c → c ≤ 7 / 4 → A ≤ c ^ 2 * Ops.meanSquare n d →
      A ≤ (7 / 4) ^ 2 * Ops.meanSquare n d :=
    fun hc hc' h => h.trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hc hc' 2) h0)
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩ := act_lipschitz_identity_holds n x d
  rcases hf with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp only [actFn, actOp, Option.getD_some]
  · exact key (by norm_num) (by norm_num) h1
  · exact key (by norm_num) (by norm_num) h2
  · exact key (by norm_num) (by norm_num) h3
  · exact key (by norm_num) (by norm_num) h4
  · exact key (by norm_num) (by norm_num) h5
  · exact key (by norm_num) (by norm_num) h6
  · exact key (by norm_num) (by norm_num) h7
  · exact key (by norm_num) (by norm_num) h8
  · exact key (by norm_num) (by norm_num) h9
  · exact key (by norm_num) (by norm_num) h10
  · exact key (by norm_num) (by norm_num) h11
  · exact key (by norm_num) (by norm_num) h12

/-- An activation claims.ACT_SOFTPLUS_LIPSCHITZ covers: ms(f(x + d) - f(x)) ≤ ms d when no entry straddles torch's
    threshold 20 (activations.SOFTPLUS_NO_STRADDLE, the hypothesis the engine states). -/
theorem act_softplus_change_le (f : String) (hf : f = "softplus" ∨ f = "sqrt_softplus") (n : ℕ) (x d : Fin n → ℝ)
    (hs : ∀ i, (x i ≤ 20 ↔ x i + d i ≤ 20)) :
    Ops.meanSquare n (fun i => actFn f (x i + d i) - actFn f (x i)) ≤ Ops.meanSquare n d := by
  obtain ⟨h1, h2⟩ := act_softplus_lipschitz_identity_holds.2.2.2 n x d hs
  rcases hf with rfl | rfl <;> simp only [actFn, actOp, Option.getD_some]
  · exact h1
  · nlinarith [Ops.meanSquare_nonneg n d]

end TensorEngine.Rules
