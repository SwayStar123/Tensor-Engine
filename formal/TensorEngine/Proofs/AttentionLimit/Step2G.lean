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

/-- The explicit general-S second-step score predicted by the row-map Gram table. -/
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

/-- The general formula is definitionally the existing two-token formula. -/
theorem score2_two (η : ℝ) (y : Fin 2 → ℝ) (p q : Fin 2) :
    score2 η y p q = Step2.score2 η y p q := by
  have hP : (@P 2) = Step2.P := by
    funext i j
    fin_cases i <;> fin_cases j <;> norm_num [P, Step2.P]
  simp only [score2, dS1, dP1, c1, f1, c0, g, M, Step2.score2, Step2.dS1,
    Step2.dP1, Step2.c1, Step2.f1, Step2.c0, Step2.g, Step2.M, hP]

end TensorEngine.Programs.AttnNet.Step2G

end
