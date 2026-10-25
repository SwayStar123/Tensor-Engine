/- The closed-form second-step attention calculus for any fixed sequence length. -/
import TensorEngine.Proofs.AttentionLimit.Step2

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Step2G

/-- Uniform causal attention at steps zero and one. -/
def P {S : ℕ} (p q : Fin S) : ℝ := if q ≤ p then 1 / (p.val + 1 : ℝ) else 0

/-- Gram matrix of the uniformly averaged value rows. -/
def M {S : ℕ} (p p' : Fin S) : ℝ := ∑ q, P p q * P p' q

def c0 {S : ℕ} (y : Fin S → ℝ) (p : Fin S) : ℝ := -y p

def f1 {S : ℕ} (η : ℝ) (y : Fin S → ℝ) (p : Fin S) : ℝ :=
  -3 * η * ∑ p', c0 y p' * M p' p

def c1 {S : ℕ} (η : ℝ) (y : Fin S → ℝ) (p : Fin S) : ℝ := f1 η y p - y p

def g {S : ℕ} (y : Fin S → ℝ) (q : Fin S) : ℝ := ∑ p, P p q * c0 y p

def dP1 {S : ℕ} (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : ℝ :=
  -3 * η * c1 η y p * g y q

def dS1 {S : ℕ} (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : ℝ :=
  P p q * (dP1 η y p q - ∑ q', dP1 η y p q' * P p q')

/-- Factorised hand-derived candidate score. -/
def score2 {S : ℕ} (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) : ℝ :=
  -2 * η * dS1 η y p q

/-- A factorisation giving an explicit polynomial non-vanishing condition. -/
theorem score2_eq {S : ℕ} (η : ℝ) (y : Fin S → ℝ) (p q : Fin S) :
    score2 η y p q = 6 * η ^ 2 * c1 η y p * P p q *
      (g y q - ∑ q', g y q' * P p q') := by
  simp only [score2, dS1, dP1]
  have h : (∑ q', -3 * η * c1 η y p * g y q' * P p q') =
      -3 * η * c1 η y p * ∑ q', g y q' * P p q' := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [h]
  ring

theorem score2_ne_zero {S : ℕ} (η : ℝ) (y : Fin S → ℝ) (p q : Fin S)
    (hη : η ≠ 0) (hc : c1 η y p ≠ 0) (hP : P p q ≠ 0)
    (hg : g y q ≠ ∑ q', g y q' * P p q') : score2 η y p q ≠ 0 := by
  rw [score2_eq]
  exact mul_ne_zero (mul_ne_zero (mul_ne_zero (by positivity) hc) hP) (sub_ne_zero.2 hg)

lemma P_two : (@P 2) = Step2.P := by
  funext i j
  fin_cases i <;> fin_cases j <;> norm_num [P, Step2.P]

/-- The general formulas specialise to the two-token ones. -/
theorem score2_two (η : ℝ) (y : Fin 2 → ℝ) (p q : Fin 2) :
    score2 η y p q = Step2.score2 η y p q := by
  simp only [score2, dS1, dP1, c1, f1, c0, g, M, Step2.score2, Step2.dS1,
    Step2.dP1, Step2.c1, Step2.f1, Step2.c0, Step2.g, Step2.M, P_two]

theorem f1_two (η : ℝ) (y : Fin 2 → ℝ) (p : Fin 2) : f1 η y p = Step2.f1 η y p := by
  simp only [f1, c0, M, Step2.f1, Step2.c0, Step2.M, P_two]

theorem dP1_two (η : ℝ) (y : Fin 2 → ℝ) (p q : Fin 2) : dP1 η y p q = Step2.dP1 η y p q := by
  simp only [dP1, c1, f1, c0, g, M, Step2.dP1, Step2.c1, Step2.f1, Step2.c0, Step2.g, Step2.M, P_two]

/-! ### The target supported at the first position -/

section E0

variable {S : ℕ} (hS : 0 < S)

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

lemma c1_e0 (η : ℝ) (p : Fin S) : c1 η e0 p = 3 * η * P p ⟨0, hS⟩ - e0 p := by
  simp only [c1, f1, c0, neg_mul, Finset.sum_neg_distrib, mul_neg, M]
  rw [sum_e0 hS]
  simp only [P_zero hS]
  rw [show ∑ q, e0 q * P p q = P p ⟨0, hS⟩ from by
    rw [sum_e0 hS]]
  ring

/-- The step-2 score for the target e0. -/
lemma score2_e0 (η : ℝ) (p q : Fin S) :
    score2 η e0 p q = 6 * η ^ 2 * (3 * η * P p ⟨0, hS⟩ - e0 p) * P p q * (P p ⟨0, hS⟩ - e0 q) := by
  rw [score2_eq, c1_e0 hS]
  simp only [g_e0 hS, neg_mul, Finset.sum_neg_distrib, sub_neg_eq_add]
  rw [sum_e0 hS]
  ring

end E0

/-- A nondegenerate target and score entry witnessing the polynomial for every sequence length. -/
theorem score2_witness {S : ℕ} (hS : 2 ≤ S) :
    score2 (1 / 2) (fun p : Fin S => if p.val = 0 then 1 else 0) ⟨1, hS⟩ ⟨0, by omega⟩ ≠ 0 := by
  change score2 (1 / 2) e0 _ _ ≠ 0
  rw [score2_e0 (by omega)]
  simp [P, e0]
  norm_num

/-- A witness at a position ≥ 2 for every S ≥ 3: score₂(2, 1) = 1/12 for η = 1/2 and the target e0. -/
theorem score2_witness3 {S : ℕ} (hS : 3 ≤ S) :
    score2 (1 / 2) (fun p : Fin S => if p.val = 0 then 1 else 0) ⟨2, hS⟩ ⟨1, by omega⟩ = 1 / 12 := by
  change score2 (1 / 2) e0 _ _ = _
  rw [score2_e0 (by omega)]
  simp [P, e0]
  norm_num

end TensorEngine.Programs.AttnNet.Step2G

end
