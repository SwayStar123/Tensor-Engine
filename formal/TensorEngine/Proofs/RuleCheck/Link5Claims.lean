/- The part of `Proofs/RuleCheck/Link5.lean` with the results that use proven claims. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Elementwise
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

/-- An activation f ∈ {relu, tanh, sigmoid, SiLU, GELU}, from claims.ACT_LIPSCHITZ: ms(f(x + d) - f(x)) ≤ L² ms d
    for every x and d (L² = 1, 1, 1/16, 9/4, 25/16; all ≤ 9/4). -/
theorem act_change_le (f : String) (hf : f = "relu" ∨ f = "tanh" ∨ f = "sigmoid" ∨ f = "silu" ∨ f = "gelu")
    (n : ℕ) (x d : Fin n → ℝ) :
    Ops.meanSquare n (fun i => actFn f (x i + d i) - actFn f (x i)) ≤ 9 / 4 * Ops.meanSquare n d := by
  have h0 := Ops.meanSquare_nonneg n d
  obtain ⟨h1, h2, h3, h4, h5, -⟩ := act_lipschitz_identity_holds n x d
  rcases hf with rfl | rfl | rfl | rfl | rfl
  · have e : actFn "relu" = Ops.relu := by unfold actFn; simp
    rw [e]; linarith
  · have e : actFn "tanh" = Ops.tanhAct := by unfold actFn; simp
    rw [e]; linarith
  · have e : actFn "sigmoid" = Ops.sigmoid := by unfold actFn; simp
    rw [e]; nlinarith
  · have e : actFn "silu" = Ops.silu := by unfold actFn; simp
    rw [e]; nlinarith
  · have e : actFn "gelu" = Ops.gelu := by unfold actFn; simp
    rw [e]; nlinarith

end TensorEngine.Rules
