/- The closed form of the second SGD step of multi-head attention with a trained one-hot embedding (H heads, S positions,
   d = S tokens, squared loss, any target y), derived by the limit calculus and checked against the exact limit row map
   (tests/tp_helpers.py `_limit_exact`) and finite-width runs (tests/test_claims_attention_heads.py).
   With the causal uniform window P, M = P Pᵀ, c₀ = -y, g = Pᵀ c₀ (`AttnNet.Step2G`):
     f₁ = -4 H η M c₀: per head the readout update, the W_O update and the change of V₁ seen by W_O through
       G^h = W_Oᵀ v₀ / √n twice (the W_V update and the embedding update), c₁ = f₁ - y;
     dP₁(p, q) = -4 η c₁_p g_q in every head (the V₁ change through G^h counts twice), dS₁ = P (dP₁ - Σ dP₁ P);
     Γ(p, r) = ⟨H_2p, H_1r⟩ = δ + η² H w_p g_r, w = g + 4 Pᵀ c₁: the trained embedding moves after step 1;
     score₂ = -η (Γ dS₁ + dS₁ Γᵀ + 2 Γ dS₁ Γᵀ): the W_Q, W_K updates read the step-1 inputs through Γ, and the
       embedding update reaches W_Q, W_K through W Wᵀ / n (`Gm.zdot_recon`). -/
import Mathlib.Tactic.Linarith
import TensorEngine.Proofs.AttentionLimit.Step2G

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads.Step2H

open AttnNet.Step2G (P M c0 g)

def f1 {S : ℕ} (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p : Fin S) : ℝ :=
  -4 * H * η * ∑ p', c0 y p' * M p' p

def c1 {S : ℕ} (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p : Fin S) : ℝ := f1 H η y p - y p

def dP1 {S : ℕ} (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : ℝ := -4 * η * c1 H η y p * g y q

def dS1 {S : ℕ} (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : ℝ :=
  P p q * (dP1 H η y p q - ∑ q', dP1 H η y p q' * P p q')

/-- The step-1 loss derivatives averaged by the attention: (Pᵀ c₁)_p. -/
def pc1 {S : ℕ} (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p : Fin S) : ℝ := ∑ p', P p' p * c1 H η y p'

/-- The weight of the step-1 embedding change: g plus four times the step-1 backward signal averaged by P. -/
def w {S : ℕ} (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p : Fin S) : ℝ := g y p + 4 * pc1 H η y p

/-- The Gram ⟨H_2p, H_1r⟩ of the trained embedding outputs of steps 2 and 1. -/
def Gam {S : ℕ} (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p r : Fin S) : ℝ :=
  (if p = r then 1 else 0) + η ^ 2 * H * w H η y p * g y r

/-- The step-2 score of every head. -/
def score2 {S : ℕ} (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : ℝ :=
  -η * (∑ r, Gam H η y p r * dS1 H η y r q + ∑ r, dS1 H η y p r * Gam H η y q r
    + 2 * ∑ r, ∑ s, Gam H η y p r * dS1 H η y r s * Gam H η y q s)

/-- The target supported at the first of two positions. -/
abbrev e0 : Fin 2 → ℝ := fun p => if p.val = 0 then 1 else 0

/-- **The step-2 score for two positions and the target e₀**, for every number of heads: it is a polynomial in η with
    a nonzero root, so the score can vanish at particular learning rates. -/
theorem score2_e0 (H : ℕ) (η : ℝ) :
    score2 H η e0 1 0 = 2 * H * η ^ 3 * (60 * H ^ 2 * η ^ 3 - 15 * H * η ^ 2 - 4) := by
  simp only [score2, Gam, w, pc1, dS1, dP1, c1, f1, M, g, c0, P, e0, Fin.sum_univ_two]
  norm_num
  ring

/-- **A nonzero witness for every number of heads**: at η = 1/2, score₂(1, 0) = H (30 H² - 15 H - 16) / 16 ≠ 0. -/
theorem score2_witness (H : ℕ) (hH : 1 ≤ H) :
    score2 H (1 / 2) e0 1 0 = H * (30 * H ^ 2 - 15 * H - 16) / 16 ∧ score2 H (1 / 2) e0 1 0 ≠ 0 := by
  rw [score2_e0]
  refine ⟨by ring, ?_⟩
  have h1 : (1 : ℝ) ≤ H := by exact_mod_cast hH
  rcases Nat.lt_or_ge H 2 with h | h
  · obtain rfl : H = 1 := by omega
    norm_num
  · have h2 : (2 : ℝ) ≤ H := by exact_mod_cast h
    have : (0 : ℝ) < 60 * H ^ 2 * (1 / 2) ^ 3 - 15 * H * (1 / 2) ^ 2 - 4 := by nlinarith
    exact (mul_pos (by positivity) this).ne'

end TensorEngine.Programs.Heads.Step2H

end
