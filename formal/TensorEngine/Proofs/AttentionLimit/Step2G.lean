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

/-- A nondegenerate target and score entry witnessing the polynomial for every sequence length. -/
theorem score2_witness {S : ℕ} (hS : 2 ≤ S) :
    score2 (1 / 2) (fun p : Fin S => if p.val = 0 then 1 else 0) ⟨1, hS⟩ ⟨0, by omega⟩ ≠ 0 := by
  let z : Fin S := ⟨0, by omega⟩
  let o : Fin S := ⟨1, hS⟩
  have hsum0 (f : Fin S → ℝ) : ∑ i, (if i.val = 0 then f i else 0) = f z := by
    rw [Finset.sum_eq_single z]
    · simp [z]
    · intro b _ hb
      have h : b.val ≠ 0 := by
        intro hv
        apply hb
        exact Fin.ext (by simp [z, hv])
      simp [h]
    · simp
  have hsumC (c : ℝ) (f : Fin S → ℝ) :
      ∑ i, (if i.val = 0 then c else 0) * f i = c * f z := by
    simp only [ite_mul, zero_mul]
    rw [hsum0]
  have hp0 (q : Fin S) : P ⟨0, by omega⟩ q = if q.val = 0 then 1 else 0 := by
    simp only [P, Fin.le_iff_val_le_val]
    split_ifs <;> norm_num <;> omega
  have hp1 (q : Fin S) : P ⟨1, hS⟩ q = if q.val ≤ 1 then 1 / 2 else 0 := by
    simp [P, Fin.le_iff_val_le_val, show (1 + 1 : ℝ) = 2 by norm_num]
  have hm : M z o = 1 / 2 := by
    simp only [M, z, o]
    simp only [hp0]
    rw [hsumC, hp1]
    norm_num
  let y : Fin S → ℝ := fun p => if p.val = 0 then 1 else 0
  have hg (q : Fin S) : g y q = if q.val = 0 then -1 else 0 := by
    unfold g c0 y
    simp only [neg_ite, neg_zero]
    rw [show (∑ x, P x q * (if x.val = 0 then (-1 : ℝ) else 0)) =
        ∑ x, (if x.val = 0 then (-1 : ℝ) else 0) * P x q by
      apply Finset.sum_congr rfl
      intro i _
      ring]
    rw [hsumC, hp0]
    split_ifs <;> norm_num
  have hc : c1 (1 / 2) y o = 3 / 4 := by
    unfold c1 f1 c0
    simp only [y, neg_ite, neg_zero]
    rw [hsumC, hm]
    norm_num [o]
  change score2 (1 / 2) y o z ≠ 0
  rw [score2_eq, hc, hp1, hg]
  simp only [z, if_pos, hg]
  rw [hsumC, hp1]
  norm_num

end TensorEngine.Programs.AttnNet.Step2G

end
