/- The second SGD step of the attention limit, by the limit calculus (area AttentionLimit, formalization round 6).

   The network is the one of `Programs.AttnNet` with S = 2 positions, orthonormal frozen token representations
   (⟨H_p, H_p'⟩ = δ) and the squared loss. Round 4 proved the attention is exactly uniform at steps 0 and 1 (the limit
   scores vanish: `attnMomStar_sc_zero` and the dP_0 argument), so the causal weights P are those of the uniform window.
   With the rules of the limit calculus (fresh Gaussian vectors are orthonormal; W^T W / n = I on vectors independent of
   W; W_O^T v_0 / √n =: G is fresh with ⟨G, G⟩ = 1) the limit quantities of step 1 and the limit score of step 2 are the
   explicit polynomials below. THIS FILE PROVES THE ALGEBRA OF THAT CALCULUS (the closed form of the step-2 score, its
   vanishing pattern and that it is nonzero); it does not evaluate `attnMomStar`: the calculus is validated by the Monte
   Carlo of the NETSOR⊤+ limit row map and by finite-width runs (tests/test_claims_attention_limit.py,
   experiments/attn_step2.py), not derived from `GenX.momStar` in Lean. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fin.VecNotation
import Mathlib.Data.Finset.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FinCases

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Step2

/-- The causal weights of the uniform window (row p attends the keys q ≤ p). -/
def P : Fin 2 → Fin 2 → ℝ
  | 0, 0 => 1
  | 0, 1 => 0
  | 1, _ => 1 / 2

/-- M_(p p') = Σ_q P_(p q) P_(p' q): the Gram of the attention outputs of two positions (orthonormal values). -/
def M (p p' : Fin 2) : ℝ := ∑ q, P p q * P p' q

/-- The loss derivative at step 0 (the step-0 output tends to 0): c₀ = -y. -/
def c0 (y : Fin 2 → ℝ) (p : Fin 2) : ℝ := -y p

/-- The output at step 1: f₁ = -3 η Σ_p' c₀_p' M_(p' p) (the readout update, the W_O update and the change of V₁ through
    G = W_O^T v₀/√n, which W_O sees again, contribute η Σ c₀ M each). -/
def f1 (η : ℝ) (y : Fin 2 → ℝ) (p : Fin 2) : ℝ := -3 * η * ∑ p', c0 y p' * M p' p

/-- The loss derivative at step 1. -/
def c1 (η : ℝ) (y : Fin 2 → ℝ) (p : Fin 2) : ℝ := f1 η y p - y p

/-- g_q = Σ_p P_(p q) c₀_p: the backward signal of the values at step 0 is g_q G. -/
def g (y : Fin 2 → ℝ) (q : Fin 2) : ℝ := ∑ p, P p q * c0 y p

/-- dP₁(p, q) = ⟨gA₁_p, V₁_q⟩ = -3 η c₁_p g_q. -/
def dP1 (η : ℝ) (y : Fin 2 → ℝ) (p q : Fin 2) : ℝ := -3 * η * c1 η y p * g y q

/-- The softmax backward: dS₁(p, ·) = P_p (dP₁ - ⟨dP₁, P_p⟩). -/
def dS1 (η : ℝ) (y : Fin 2 → ℝ) (p q : Fin 2) : ℝ := P p q * (dP1 η y p q - ∑ q', dP1 η y p q' * P p q')

/-- The score at step 2: Q₂ = fq - η Σ dS₁ fk, K₂ = fk - η Σ dS₁ fq, so ⟨Q₂_p, K₂_q⟩ = -2 η dS₁(p, q). -/
def score2 (η : ℝ) (y : Fin 2 → ℝ) (p q : Fin 2) : ℝ := -2 * η * dS1 η y p q

theorem M_vals : M 0 0 = 1 ∧ M 0 1 = 1 / 2 ∧ M 1 0 = 1 / 2 ∧ M 1 1 = 1 / 2 := by
  simp [M, P, Fin.sum_univ_two]

/-- **The closed form**: score₂(1, 0) = (3 η²/2) y₀ [(1 - 3η/2) y₁ - (3η/2) y₀]. -/
theorem score2_closed (η : ℝ) (y : Fin 2 → ℝ) :
    score2 η y 1 0 = (3 * η ^ 2 / 2) * y 0 * ((1 - 3 * η / 2) * y 1 - (3 * η / 2) * y 0) := by
  simp [score2, dS1, dP1, c1, f1, c0, g, M, P, Fin.sum_univ_two]
  ring

/-- The score of the other key is the negative: the softmax backward has zero sum over a row. -/
theorem score2_antisymm (η : ℝ) (y : Fin 2 → ℝ) : score2 η y 1 1 = - score2 η y 1 0 := by
  simp [score2, dS1, dP1, c1, f1, c0, g, M, P, Fin.sum_univ_two]
  ring

/-- The first position attends only itself: its softmax backward and score vanish. -/
theorem score2_row0 (η : ℝ) (y : Fin 2 → ℝ) (q : Fin 2) : score2 η y 0 q = 0 := by
  fin_cases q <;> simp [score2, dS1, P, Fin.sum_univ_two]

/-- **The step-2 score is nonzero** unless η = 0, y₀ = 0 or (1 - 3η/2) y₁ = (3η/2) y₀. -/
theorem score2_ne_zero (η : ℝ) (y : Fin 2 → ℝ) (hη : η ≠ 0) (hy : y 0 ≠ 0)
    (hc : (1 - 3 * η / 2) * y 1 ≠ (3 * η / 2) * y 0) : score2 η y 1 0 ≠ 0 := by
  rw [score2_closed]
  have h1 : 3 * η ^ 2 / 2 ≠ 0 := by positivity
  exact mul_ne_zero (mul_ne_zero h1 hy) (sub_ne_zero.2 hc)

/-- The leading order in η: score₂(1, 0) = (3/2) η² y₀ y₁ + O(η³). -/
theorem score2_leading (η : ℝ) (y : Fin 2 → ℝ) :
    score2 η y 1 0 = (3 / 2) * η ^ 2 * y 0 * y 1 - (9 / 4) * η ^ 3 * y 0 * (y 0 + y 1) := by
  rw [score2_closed]; ring

/-- A concrete instance (η = 1/2, y = (1, 1)): score₂(1, 0) = -3/16 ≠ 0. -/
theorem score2_example : score2 (1 / 2) ![1, 1] 1 0 = -3 / 16 := by
  rw [score2_closed]; norm_num

end TensorEngine.Programs.AttnNet.Step2

end
