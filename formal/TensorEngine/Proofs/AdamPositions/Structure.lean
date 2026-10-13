/- The effective number of positions P_eff = S_qq w / γ² as a functional of the positions' covariance and the
   backward signals: Cauchy-Schwarz (P_eff ≥ 1), independent positions, equally correlated positions, and the size
   certificate of the gain. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Sign
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import TensorEngine.Proofs.AdamPositions.Model

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace AdamPositions

set_option linter.unusedSectionVars false

section Structure

variable {K R : ℕ}

/-- Cauchy-Schwarz: γ² ≤ S_qq w, i.e. 1/P_eff = γ²/(S_qq w) ≤ 1 (P_eff ≥ 1; equality iff the summed gradient is
    perfectly correlated with the test position's input). -/
theorem posGamma_sq_le (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K) :
    posGamma A g q ^ 2 ≤ gram A q q * posVar A g := by
  rw [← dot_gradVec_row, ← dot_gradVec_self]
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (gradVec A g) (A q)
  simpa [sq, gram] using (by simpa [sq, mul_comm] using h : _) 

/-- The covariance Gram of a positive semidefinite model is nonnegative on the diagonal and w is nonnegative. -/
theorem posVar_nonneg (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) : 0 ≤ posVar A g := by
  rw [← dot_gradVec_self]
  exact Finset.sum_nonneg fun l _ => mul_self_nonneg _

theorem gram_self_nonneg (A : Fin K → Fin R → ℝ) (q : Fin K) : 0 ≤ gram A q q :=
  Finset.sum_nonneg fun _ _ => mul_self_nonneg _

/-! ### Independent positions (A = identity) -/

/-- The identity mixing: position k's input is Z_k, so the positions' inputs are independent. -/
def idMat (K : ℕ) : Fin K → Fin K → ℝ := fun k l => if k = l then 1 else 0

lemma gram_idMat (K : ℕ) (k k' : Fin K) : gram (idMat K) k k' = if k = k' then 1 else 0 := by
  unfold gram idMat
  by_cases h : k = k'
  · subst h; simp
  · simp only [h, ite_false]
    refine Finset.sum_eq_zero fun l _ => ?_
    by_cases h1 : k = l
    · have : ¬ k' = l := fun h2 => h (h1.trans h2.symm)
      simp [h1, this]
    · simp [h1]

theorem posGamma_idMat (K : ℕ) (g : Fin K → ℝ) (q : Fin K) : posGamma (idMat K) g q = g q := by
  simp [posGamma, gram_idMat]

theorem posVar_idMat (K : ℕ) (g : Fin K → ℝ) : posVar (idMat K) g = ∑ k, g k ^ 2 := by
  simp [posVar, gram_idMat, sq]


/-! ### Equally correlated positions -/

/-- Positions with pairwise input correlation ρ ∈ [0, 1] and unit variance: x_k = sqrt(ρ) Z_last + sqrt(1 − ρ) Z_k. -/
noncomputable def equiMat (K : ℕ) (ρ : ℝ) : Fin K → Fin (K + 1) → ℝ := fun k l =>
  if l = Fin.last K then Real.sqrt ρ else if (l : ℕ) = (k : ℕ) then Real.sqrt (1 - ρ) else 0

lemma gram_equiMat (K : ℕ) {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ ≤ 1) (k k' : Fin K) :
    gram (equiMat K ρ) k k' = ρ + if k = k' then 1 - ρ else 0 := by
  unfold gram equiMat
  rw [Fin.sum_univ_castSucc]
  have hlast : ∀ l : Fin K, (Fin.castSucc l : Fin (K + 1)) ≠ Fin.last K := fun l => (Fin.castSucc_lt_last l).ne
  simp only [hlast, ite_false, Fin.val_castSucc, ite_true, Fin.val_inj]
  rw [Finset.sum_eq_single_of_mem (a := k) (Finset.mem_univ k)]
  · by_cases h : k = k'
    · subst h
      simp [Real.mul_self_sqrt h0, Real.mul_self_sqrt (sub_nonneg.2 h1)]
    · simp [h, Real.mul_self_sqrt h0]
  · intro l _ hl
    simp [hl]

theorem posGamma_equiMat (K : ℕ) {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ ≤ 1) (q : Fin K) :
    posGamma (equiMat K ρ) (fun _ => 1) q = 1 + (K - 1) * ρ := by
  simp only [posGamma, gram_equiMat K h0 h1, one_mul, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  ring

theorem posVar_equiMat (K : ℕ) {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ ≤ 1) :
    posVar (equiMat K ρ) (fun _ => 1) = K * (1 + (K - 1) * ρ) := by
  simp only [posVar, gram_equiMat K h0 h1, one_mul, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  ring

theorem gram_equiMat_diag (K : ℕ) {ρ : ℝ} (h0 : 0 ≤ ρ) (h1 : ρ ≤ 1) (q : Fin K) :
    gram (equiMat K ρ) q q = 1 := by
  rw [gram_equiMat K h0 h1]; simp


/-- Equal backward signals on independent positions: γ² K = S_qq w, i.e. P_eff = K. -/
theorem idMat_equal_signals (K : ℕ) (c : ℝ) (q : Fin K) :
    posGamma (idMat K) (fun _ => c) q ^ 2 * K = gram (idMat K) q q * posVar (idMat K) (fun _ => c) := by
  rw [posGamma_idMat, posVar_idMat, gram_idMat]
  simp [sq]
  ring

/-- P_eff = K / (1 + (K − 1) ρ) of equally correlated positions lies in [1, K] and below 1/ρ (saturation). -/
theorem equicorr_peff_bounds (K : ℕ) (ρ : ℝ) (hK : 1 ≤ K) (hρ : 0 < ρ) (hρ1 : ρ ≤ 1) :
    1 ≤ (K : ℝ) / (1 + (K - 1) * ρ) ∧ (K : ℝ) / (1 + (K - 1) * ρ) ≤ K ∧ (K : ℝ) / (1 + (K - 1) * ρ) ≤ 1 / ρ := by
  have hK1 : (1 : ℝ) ≤ K := by exact_mod_cast hK
  have hd : 0 < 1 + ((K : ℝ) - 1) * ρ := by nlinarith
  refine ⟨?_, ?_, ?_⟩
  · rw [le_div_iff₀ hd]; nlinarith
  · rw [div_le_iff₀ hd]
    nlinarith [mul_nonneg (mul_nonneg (by linarith : (0 : ℝ) ≤ K) (by linarith : (0 : ℝ) ≤ K - 1)) hρ.le]
  · rw [div_le_div_iff₀ hd hρ]; nlinarith

/-! ### The size certificate of the gain -/

/-- The sign gain n (n − 1) (2/π) c + n S (c = γ²/w = S/P_eff the coherent energy, S = S_qq) is within the factor π of
    the engine's diluted gain n S + n² c = S (n + n²/P_eff), for every n ≥ 2: so its exponent reading is the engine's
    max(f − p/2, f/2) for n = N^f, P_eff = N^p. -/
theorem sign_gain_theta (n : ℕ) (hn : 2 ≤ n) (S c : ℝ) (hS : 0 ≤ S) (hc : 0 ≤ c) :
    (1 / Real.pi) * (n * S + n ^ 2 * c) ≤ n * (n - 1) * ((2 / Real.pi) * c) + n * S ∧
    n * (n - 1) * ((2 / Real.pi) * c) + n * S ≤ n * S + n ^ 2 * c := by
  have hn2 : (2 : ℝ) ≤ n := by exact_mod_cast hn
  have hpi : 3 < Real.pi := Real.pi_gt_three
  have hpi0 : 0 < Real.pi := by linarith
  have h2pi : 2 / Real.pi ≤ 1 := by rw [div_le_one hpi0]; linarith
  have hinv : 1 / Real.pi ≤ 1 := by rw [div_le_one hpi0]; linarith
  have hnn : (0 : ℝ) ≤ n := by positivity
  constructor
  · have h1 : (n : ℝ) ^ 2 / 2 ≤ n * (n - 1) := by nlinarith
    calc (1 / Real.pi) * (n * S + n ^ 2 * c)
        = (1 / Real.pi) * (n ^ 2 * c) + (1 / Real.pi) * (n * S) := by ring
      _ ≤ n * (n - 1) * ((2 / Real.pi) * c) + n * S := by
          have a : (1 / Real.pi) * (n ^ 2 * c) = ((n : ℝ) ^ 2 / 2) * ((2 / Real.pi) * c) := by
            field_simp
          have b : (1 / Real.pi) * (n * S) ≤ n * S := by nlinarith [mul_nonneg hnn hS]
          have c' : ((n : ℝ) ^ 2 / 2) * ((2 / Real.pi) * c) ≤ n * (n - 1) * ((2 / Real.pi) * c) :=
            mul_le_mul_of_nonneg_right h1 (by positivity)
          linarith
  · have h1 : (n : ℝ) * (n - 1) ≤ n ^ 2 := by nlinarith
    have : n * (n - 1) * ((2 / Real.pi) * c) ≤ n ^ 2 * c := by
      calc (n : ℝ) * (n - 1) * ((2 / Real.pi) * c) ≤ n ^ 2 * ((2 / Real.pi) * c) :=
            mul_le_mul_of_nonneg_right h1 (by positivity)
        _ ≤ n ^ 2 * c := by
            apply mul_le_mul_of_nonneg_left _ (by positivity)
            nlinarith [mul_nonneg hc (sub_nonneg.2 h2pi)]
    linarith

end Structure

end AdamPositions
end TensorEngine
