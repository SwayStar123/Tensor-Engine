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
    (hf : f = "relu" ∨ f = "silu" ∨ f = "gelu" ∨ f = "identity" ∨ f = "relu6" ∨ f = "hardsigmoid" ∨
      f = "hardswish" ∨ f = "gelu_tanh" ∨ f = "sin" ∨ f = "bounded_decay" ∨ f = "abs")
    (n : ℕ) (x d : Fin n → ℝ) :
    Ops.meanSquare n (fun i => actFn f (x i + d i) - actFn f (x i)) ≤ (7 / 4) ^ 2 * Ops.meanSquare n d := by
  have h0 := Ops.meanSquare_nonneg n d
  have key : ∀ {c A : ℝ}, 0 ≤ c → c ≤ 7 / 4 → A ≤ c ^ 2 * Ops.meanSquare n d →
      A ≤ (7 / 4) ^ 2 * Ops.meanSquare n d :=
    fun hc hc' h => h.trans (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hc hc' 2) h0)
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11⟩ := act_lipschitz_identity_holds n x d
  rcases hf with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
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

/-- An activation claims.ACT_SATURATING_CHANGE covers: ms(f(x + d) - f(x)) ≤ ms d for every x and d (its upper side;
    tanh's constant 1, sigmoid's 1/4). -/
theorem act_saturating_change_le (f : String) (hf : f = "tanh" ∨ f = "sigmoid") (n : ℕ) (x d : Fin n → ℝ) :
    Ops.meanSquare n (fun i => actFn f (x i + d i) - actFn f (x i)) ≤ 1 * Ops.meanSquare n d := by
  obtain ⟨-, t, -, s⟩ := act_saturating_change_identity_holds.2.2.2 n 0 x d
  have h0 := Ops.meanSquare_nonneg n d
  rcases hf with rfl | rfl <;> simp only [actFn, actOp, Option.getD_some]
  · simpa using t
  · nlinarith

/-- An activation claims.ACT_SOFTPLUS_LIPSCHITZ covers: ms(f(x + d) - f(x)) ≤ 2 (ms d + ms s), with s the indicator
    of the entries straddling torch's threshold 20 (τ², τ_s² ≤ 1). -/
theorem act_softplus_change_le (f : String) (hf : f = "softplus" ∨ f = "sqrt_softplus") (n : ℕ) (x d : Fin n → ℝ) :
    Ops.meanSquare n (fun i => actFn f (x i + d i) - actFn f (x i))
      ≤ 2 * (Ops.meanSquare n d +
        Ops.meanSquare n (fun i => if (x i ≤ 20 ↔ x i + d i ≤ 20) then (0 : ℝ) else 1)) := by
  obtain ⟨h1, h2⟩ := act_softplus_lipschitz_identity_holds.2.2.2 n x d
  have hs := Ops.meanSquare_nonneg n (fun i => if (x i ≤ 20 ↔ x i + d i ≤ 20) then (0 : ℝ) else 1)
  have hd := Ops.meanSquare_nonneg n d
  set τ := Real.log (1 + Real.exp (-20))
  have hτ0 : 0 ≤ τ := Real.log_nonneg (by linarith [Real.exp_pos (-20)])
  have hτ1 : τ ≤ 1 := (Real.log_le_sub_one_of_pos (by positivity)).trans
    (by linarith [Real.exp_le_one_iff.mpr (show (-20 : ℝ) ≤ 0 by norm_num)])
  have h20 : 1 ≤ Real.sqrt 20 := Real.one_le_sqrt.mpr (by norm_num)
  have hτs0 : 0 ≤ τ / (2 * Real.sqrt 20) := by positivity
  have hτs1 : τ / (2 * Real.sqrt 20) ≤ 1 := (div_le_one (by positivity)).mpr (by linarith)
  rcases hf with rfl | rfl <;> simp only [actFn, actOp, Option.getD_some]
  · nlinarith [mul_le_mul_of_nonneg_right (pow_le_one₀ hτ0 hτ1 : τ ^ 2 ≤ 1) hs]
  · nlinarith [mul_le_mul_of_nonneg_right (pow_le_one₀ hτs0 hτs1 : (τ / (2 * Real.sqrt 20)) ^ 2 ≤ 1) hs]

end TensorEngine.Rules
