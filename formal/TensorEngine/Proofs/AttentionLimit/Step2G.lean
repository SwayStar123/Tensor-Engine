/- The closed-form second-step attention calculus for any fixed sequence length and any token Gram G (the frozen
   inputs' Gram ⟨H_p, H_q⟩ = G_pq; orthonormal tokens are G = `δ`): f₁ = -3 η P G Pᵀ c₀, dP₁ = -3 η c₁ (G g)ᵀ,
   score₂ = -2 η G dS₁ G. -/
import TensorEngine.Proofs.AttentionLimit.Step2

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Step2G

variable {S : ℕ} (G : Fin S → Fin S → ℝ)

/-- Uniform causal attention at steps zero and one. -/
def P (p q : Fin S) : ℝ := if q ≤ p then 1 / (p.val + 1 : ℝ) else 0

/-- The token Gram of orthonormal tokens. -/
def δ (p q : Fin S) : ℝ := if p = q then 1 else 0

/-- P G Pᵀ, the Gram of the uniformly averaged values. -/
def MG (p p' : Fin S) : ℝ := ∑ q, ∑ q', P p q * G q q' * P p' q'

lemma MG_comm (hG : ∀ p q, G p q = G q p) (p p' : Fin S) : MG G p p' = MG G p' p := by
  unfold MG
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun q' _ => by rw [hG q' q]; ring

/-- Σ_q P_pq Σ_q' G_q'q Σ_i P_iq' f_i = Σ_i (M_G)_ip f_i. -/
lemma sum_PGP (p : Fin S) (f : Fin S → ℝ) :
    ∑ q, P p q * ∑ q', G q' q * ∑ i, P i q' * f i = ∑ i, MG G i p * f i := by
  simp only [MG, Finset.mul_sum, Finset.sum_mul]
  conv_rhs => rw [Finset.sum_comm]
  conv_rhs => arg 2; ext a; rw [Finset.sum_comm]
  conv_rhs => rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

def c0 (y : Fin S → ℝ) (p : Fin S) : ℝ := -y p

def g (y : Fin S → ℝ) (q : Fin S) : ℝ := ∑ p, P p q * c0 y p

/-- G g. -/
def gG (y : Fin S → ℝ) (q : Fin S) : ℝ := ∑ q', G q q' * g y q'

def f1 (η : ℝ) (y : Fin S → ℝ) (p : Fin S) : ℝ := -3 * η * ∑ p', c0 y p' * MG G p' p

def c1 (η : ℝ) (y : Fin S → ℝ) (p : Fin S) : ℝ := f1 G η y p - y p

def dP1 (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : ℝ := -3 * η * c1 G η y p * gG G y q

def dS1 (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : ℝ :=
  P p q * (dP1 G η y p q - ∑ q', dP1 G η y p q' * P p q')

/-- The step-2 score: -2 η G dS₁ G. -/
def score2 (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : ℝ :=
  -2 * η * ∑ r, ∑ s, G p r * dS1 G η y r s * G s q

/-- Three positions whose first two carry the same token: x_p = e_0 for p < 2, x_2 = e_1. -/
abbrev xRep : Fin 3 → Fin 2 → ℝ := fun p c => if c.val = (if p.val = 2 then 1 else 0) then 1 else 0

/-- The token Gram of `xRep`. -/
abbrev GRep : Fin 3 → Fin 3 → ℝ := fun p q => if (p.val = 2 ↔ q.val = 2) then 1 else 0

/-- The target supported at the first of three positions. -/
abbrev e03 : Fin 3 → ℝ := fun p => if p.val = 0 then 1 else 0

/-- **A repeated-token witness** (tokens (0, 0, 1), η = 1/2, target e₀): the last position scores itself 1/3 and both
    positions of the repeated token -1/3, so step 2 moves its attention. -/
theorem score2_rep : score2 GRep (1 / 2) e03 2 2 = 1 / 3 ∧ score2 GRep (1 / 2) e03 2 0 = -1 / 3 ∧
    score2 GRep (1 / 2) e03 2 1 = -1 / 3 := by
  simp only [score2, dS1, dP1, c1, f1, MG, gG, g, c0, P, GRep, e03, Fin.sum_univ_three]
  norm_num

/-! ### Orthonormal tokens -/

lemma MG_δ (p p' : Fin S) : MG δ p p' = ∑ q, P p q * P p' q := by
  simp [MG, δ]

lemma gG_δ (y : Fin S → ℝ) (q : Fin S) : gG δ y q = g y q := by
  simp [gG, δ]

lemma score2_δ (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : score2 δ η y p q = -2 * η * dS1 δ η y p q := by
  simp [score2, δ]

/-- A factorisation giving an explicit polynomial non-vanishing condition. -/
theorem score2_eq (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) :
    score2 δ η y p q = 6 * η ^ 2 * c1 δ η y p * P p q *
      (g y q - ∑ q', g y q' * P p q') := by
  simp only [score2_δ, dS1, dP1, gG_δ]
  have h : (∑ q', -3 * η * c1 δ η y p * g y q' * P p q') =
      -3 * η * c1 δ η y p * ∑ q', g y q' * P p q' := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [h]
  ring

theorem score2_ne_zero (η : ℝ) (y : Fin S → ℝ) (p q : Fin S)
    (hη : η ≠ 0) (hc : c1 δ η y p ≠ 0) (hP : P p q ≠ 0)
    (hg : g y q ≠ ∑ q', g y q' * P p q') : score2 δ η y p q ≠ 0 := by
  rw [score2_eq]
  exact mul_ne_zero (mul_ne_zero (mul_ne_zero (by positivity) hc) hP) (sub_ne_zero.2 hg)

lemma P_two : (@P 2) = Step2.P := by
  funext i j
  fin_cases i <;> fin_cases j <;> norm_num [P, Step2.P]

/-- The general formulas specialise to the two-token ones. -/
theorem score2_two (η : ℝ) (y : Fin 2 → ℝ) (p q : Fin 2) :
    score2 δ η y p q = Step2.score2 η y p q := by
  simp only [score2_δ, dS1, dP1, c1, f1, c0, gG_δ, g, MG_δ, Step2.score2, Step2.dS1,
    Step2.dP1, Step2.c1, Step2.f1, Step2.c0, Step2.g, Step2.M, P_two]

theorem f1_two (η : ℝ) (y : Fin 2 → ℝ) (p : Fin 2) : f1 δ η y p = Step2.f1 η y p := by
  simp only [f1, c0, MG_δ, Step2.f1, Step2.c0, Step2.M, P_two]

theorem dP1_two (η : ℝ) (y : Fin 2 → ℝ) (p q : Fin 2) : dP1 δ η y p q = Step2.dP1 η y p q := by
  simp only [dP1, c1, f1, c0, gG_δ, g, MG_δ, Step2.dP1, Step2.c1, Step2.f1, Step2.c0, Step2.g, Step2.M, P_two]

/-! ### The target supported at the first position -/

section E0

variable (hS : 0 < S)

/-- The target 1 at position 0 and 0 elsewhere. -/
def e0 (p : Fin S) : ℝ := if p.val = 0 then 1 else 0

include hS

lemma sum_e0 (f : Fin S → ℝ) : ∑ i, e0 i * f i = f ⟨0, hS⟩ := by
  rw [Finset.sum_eq_single (⟨0, hS⟩ : Fin S)]
  · simp [e0]
  · intro b _ hb
    have h : b.val ≠ 0 := fun hv => hb (Fin.ext hv)
    simp [e0, h]
  · simp

lemma P_zero (q : Fin S) : P ⟨0, hS⟩ q = e0 q := by
  simp only [P, e0, Fin.le_def]
  split_ifs <;> first | omega | norm_num

lemma g_e0 (q : Fin S) : g e0 q = -e0 q := by
  simp only [g, c0, mul_neg, Finset.sum_neg_distrib]
  rw [show ∑ x, P x q * e0 x = ∑ x, e0 x * P x q from Finset.sum_congr rfl fun _ _ => mul_comm _ _, sum_e0 hS,
    P_zero hS]

lemma c1_e0 (η : ℝ) (p : Fin S) : c1 δ η e0 p = 3 * η * P p ⟨0, hS⟩ - e0 p := by
  simp only [c1, f1, c0, neg_mul, Finset.sum_neg_distrib, mul_neg, MG_δ]
  rw [sum_e0 hS]
  simp only [P_zero hS]
  rw [show ∑ q, e0 q * P p q = P p ⟨0, hS⟩ from by
    rw [sum_e0 hS]]
  ring

/-- The step-2 score for the target e0. -/
lemma score2_e0 (η : ℝ) (p q : Fin S) :
    score2 δ η e0 p q = 6 * η ^ 2 * (3 * η * P p ⟨0, hS⟩ - e0 p) * P p q * (P p ⟨0, hS⟩ - e0 q) := by
  rw [score2_eq, c1_e0 hS]
  simp only [g_e0 hS, neg_mul, Finset.sum_neg_distrib, sub_neg_eq_add]
  rw [sum_e0 hS]
  ring

end E0

/-- A nondegenerate target and score entry witnessing the polynomial for every sequence length. -/
theorem score2_witness (hS : 2 ≤ S) :
    score2 δ (1 / 2) (fun p : Fin S => if p.val = 0 then 1 else 0) ⟨1, hS⟩ ⟨0, by omega⟩ ≠ 0 := by
  change score2 δ (1 / 2) e0 _ _ ≠ 0
  rw [score2_e0 (by omega)]
  simp [P, e0]
  norm_num

/-- A witness at a position ≥ 2 for every S ≥ 3: score₂(2, 1) = 1/12 for η = 1/2 and the target e0. -/
theorem score2_witness3 (hS : 3 ≤ S) :
    score2 δ (1 / 2) (fun p : Fin S => if p.val = 0 then 1 else 0) ⟨2, hS⟩ ⟨1, by omega⟩ = 1 / 12 := by
  change score2 δ (1 / 2) e0 _ _ = _
  rw [score2_e0 (by omega)]
  simp [P, e0]
  norm_num

end TensorEngine.Programs.AttnNet.Step2G

end
