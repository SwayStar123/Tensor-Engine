/- The closed form of the second SGD step of multi-head attention with a trained embedding (H heads, S positions, any
   token matrix x with token Gram G = x xᵀ, squared loss, any target y), derived by the limit calculus and checked
   against the exact limit row map (tests/tp_helpers.py `_limit_exact`) and finite-width runs
   (tests/test_claims_attention_heads.py). With the causal uniform window P, c₀ = -y, g = Pᵀ c₀ (`AttnNet.Step2G`) and
   M_G = P G Pᵀ:
     f₁ = -4 H η M_G c₀: per head the readout update, the W_O update and the change of V₁ seen by W_O through
       G^h = W_Oᵀ v₀ / √n twice (the W_V update and the embedding update), c₁ = f₁ - y;
     dP₁(p, q) = -4 η c₁_p (G g)_q in every head, dS₁ = P (dP₁ - Σ dP₁ P);
     Γ(p, r) = ⟨H_2p, H_1r⟩ = G + η² H (G w)_p (G g)_r, w = g + 4 Pᵀ c₁: the trained embedding moves after step 1;
     score₂ = -η (Γ dS₁ G + G dS₁ Γᵀ + 2 Γ dS₁ Γᵀ): the W_Q, W_K updates read the step-1 inputs through Γ, and the
       embedding update reaches W_Q, W_K through W Wᵀ / n (`Gm.Z_gauss`).
   Orthonormal tokens are G = `δ`. -/
import Mathlib.Tactic.Linarith
import TensorEngine.Proofs.AttentionLimit.Step2G

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads.Step2H

open AttnNet.Step2G (P c0 g)

variable {S : ℕ} (G : Fin S → Fin S → ℝ)

/-- The token Gram of orthonormal tokens. -/
def δ (p q : Fin S) : ℝ := if p = q then 1 else 0

/-- P G Pᵀ, the Gram of the uniformly averaged values. -/
def MG (p p' : Fin S) : ℝ := ∑ q, ∑ q', P p q * G q q' * P p' q'

lemma MG_comm (hG : ∀ p q, G p q = G q p) (p p' : Fin S) : MG G p p' = MG G p' p := by
  unfold MG
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun q' _ => by rw [hG q' q]; ring

def f1 (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p : Fin S) : ℝ := -4 * H * η * ∑ p', c0 y p' * MG G p' p

def c1 (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p : Fin S) : ℝ := f1 G H η y p - y p

/-- G g. -/
def gG (y : Fin S → ℝ) (q : Fin S) : ℝ := ∑ q', G q q' * g y q'

def dP1 (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : ℝ := -4 * η * c1 G H η y p * gG G y q

def dS1 (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : ℝ :=
  P p q * (dP1 G H η y p q - ∑ q', dP1 G H η y p q' * P p q')

/-- The step-1 loss derivatives averaged by the attention: (Pᵀ c₁)_p. -/
def pc1 (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p : Fin S) : ℝ := ∑ p', P p' p * c1 G H η y p'

/-- The weight of the step-1 embedding change: g plus four times the step-1 backward signal averaged by P. -/
def w (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p : Fin S) : ℝ := g y p + 4 * pc1 G H η y p

/-- The Gram ⟨H_2p, H_1r⟩ of the trained embedding outputs of steps 2 and 1. -/
def Gam (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p r : Fin S) : ℝ :=
  G p r + η ^ 2 * H * (∑ q, G p q * w G H η y q) * gG G y r

/-- The step-2 score of every head. -/
def score2 (H : ℕ) (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : ℝ :=
  -η * (∑ r, ∑ s, Gam G H η y p r * dS1 G H η y r s * G s q + ∑ r, ∑ s, G p r * dS1 G H η y r s * Gam G H η y q s
    + 2 * ∑ r, ∑ s, Gam G H η y p r * dS1 G H η y r s * Gam G H η y q s)

/-- The target supported at the first of two positions. -/
abbrev e0 : Fin 2 → ℝ := fun p => if p.val = 0 then 1 else 0

/-- **The step-2 score for two positions and the target e₀**, for every number of heads: it is a polynomial in η with
    a nonzero root, so the score can vanish at particular learning rates. -/
theorem score2_e0 (H : ℕ) (η : ℝ) :
    score2 δ H η e0 1 0 = 2 * H * η ^ 3 * (60 * H ^ 2 * η ^ 3 - 15 * H * η ^ 2 - 4) := by
  simp only [score2, Gam, w, pc1, dS1, dP1, c1, f1, MG, gG, g, c0, P, δ, e0, Fin.sum_univ_two]
  norm_num
  ring

/-- **A nonzero witness for every number of heads**: at η = 1/2, score₂(1, 0) = H (30 H² - 15 H - 16) / 16 ≠ 0. -/
theorem score2_witness (H : ℕ) (hH : 1 ≤ H) :
    score2 δ H (1 / 2) e0 1 0 = H * (30 * H ^ 2 - 15 * H - 16) / 16 ∧ score2 δ H (1 / 2) e0 1 0 ≠ 0 := by
  rw [score2_e0]
  refine ⟨by ring, ?_⟩
  have h1 : (1 : ℝ) ≤ H := by exact_mod_cast hH
  rcases Nat.lt_or_ge H 2 with h | h
  · obtain rfl : H = 1 := by omega
    norm_num
  · have h2 : (2 : ℝ) ≤ H := by exact_mod_cast h
    have : (0 : ℝ) < 60 * H ^ 2 * (1 / 2) ^ 3 - 15 * H * (1 / 2) ^ 2 - 4 := by nlinarith
    exact (mul_pos (by positivity) this).ne'

/-- Three positions whose first two carry the same token: x_p = e_0 for p < 2, x_2 = e_1. -/
abbrev xRep : Fin 3 → Fin 2 → ℝ := fun p c => if c.val = (if p.val = 2 then 1 else 0) then 1 else 0

/-- The token Gram of `xRep`. -/
abbrev GRep : Fin 3 → Fin 3 → ℝ := fun p q => if (p.val = 2 ↔ q.val = 2) then 1 else 0

/-- The target supported at the first of three positions. -/
abbrev e03 : Fin 3 → ℝ := fun p => if p.val = 0 then 1 else 0

/-- **A nonzero witness with a repeated token**, for every number of heads: at η = 1/2 the last position's score on
    itself is 32 H (H² + 3) / 81 > 0, while its scores on the two positions of the repeated token are equal. -/
theorem score2_rep (H : ℕ) (hH : 1 ≤ H) :
    score2 GRep H (1 / 2) e03 2 2 = 32 * H * (H ^ 2 + 3) / 81 ∧ score2 GRep H (1 / 2) e03 2 2 ≠ 0 ∧
    score2 GRep H (1 / 2) e03 2 0 = score2 GRep H (1 / 2) e03 2 1 := by
  have hv : score2 GRep H (1 / 2) e03 2 2 = 32 * H * (H ^ 2 + 3) / 81 := by
    simp only [score2, Gam, w, pc1, dS1, dP1, c1, f1, MG, gG, g, c0, P, GRep, e03, Fin.sum_univ_three]
    norm_num
    ring
  refine ⟨hv, ?_, ?_⟩
  · rw [hv]
    have : (1 : ℝ) ≤ H := by exact_mod_cast hH
    positivity
  · simp only [score2, Gam, w, pc1, dS1, dP1, c1, f1, MG, gG, g, c0, P, GRep, e03, Fin.sum_univ_three]
    norm_num

end TensorEngine.Programs.Heads.Step2H

end
