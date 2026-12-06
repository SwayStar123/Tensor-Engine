import TensorEngine.Ops.Sinkhorn
import TensorEngine.OpsReal

/-! Softmax-plus-floor estimates shared by the executed mixer and its sensitivity proof. -/

namespace TensorEngine

open Ops

/-- Adding the same nonnegative floor preserves every multiplicative comparison whose factor is at least one. -/
lemma add_floor_ratio {a b ε ρ : ℝ} (hε : 0 ≤ ε) (hρ : 1 ≤ ρ) (hab : a ≤ ρ * b) :
    a + ε ≤ ρ * (b + ε) := by
  nlinarith [mul_nonneg hε (sub_nonneg.mpr hρ)]

/-- Softmax-plus-ε entries are positive. -/
lemma sinkhornSoftmax_pos {n : ℕ} (ε : ℝ) (hε : 0 ≤ ε) (Z : Fin n → Fin n → ℝ) (i j : Fin n) :
    0 < sinkhornSoftmax ε Z i j := by
  simp only [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
  exact add_pos_of_pos_of_nonneg (div_pos (Real.exp_pos _) <|
    Finset.sum_pos (fun k _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩) hε

/-- Bounded logits give the within-row ratio used by the executed Sinkhorn invariant. -/
lemma sinkhornSoftmax_row_ratio {n : ℕ} (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε : 0 ≤ ε) (hZ : ∀ i j, |Z i j| ≤ H) :
    ∀ i j l, sinkhornSoftmax ε Z i l ≤ Real.exp (2 * H) * sinkhornSoftmax ε Z i j := by
  intro i j l
  have hH : 0 ≤ H := (abs_nonneg (Z i j)).trans (hZ i j)
  have hden : 0 < ∑ k, Real.exp (Z i k - maxFin n (Z i)) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩
  have hdiff : Z i l - maxFin n (Z i) ≤ 2 * H + (Z i j - maxFin n (Z i)) := by
    have hzl := (le_abs_self (Z i l)).trans (hZ i l)
    have hzj := (neg_le_of_abs_le (hZ i j))
    linarith
  have hexp : Real.exp (Z i l - maxFin n (Z i)) ≤
      Real.exp (2 * H) * Real.exp (Z i j - maxFin n (Z i)) := by
    rw [← Real.exp_add]
    exact Real.exp_le_exp.mpr hdiff
  have hraw : Real.exp (Z i l - maxFin n (Z i)) /
        (∑ k, Real.exp (Z i k - maxFin n (Z i))) ≤
      Real.exp (2 * H) * (Real.exp (Z i j - maxFin n (Z i)) /
        (∑ k, Real.exp (Z i k - maxFin n (Z i)))) := by
    calc
      _ ≤ (Real.exp (2 * H) * Real.exp (Z i j - maxFin n (Z i))) /
          (∑ k, Real.exp (Z i k - maxFin n (Z i))) :=
        div_le_div_of_nonneg_right hexp hden.le
      _ = _ := by ring
  have hfactor : 1 ≤ Real.exp (2 * H) := by
    rw [← Real.exp_zero]
    exact Real.exp_le_exp.mpr (by linarith)
  simp only [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
  exact add_floor_ratio hε hfactor hraw

/-- Softmax plus its additive floor has row mass `1 + n ε`. -/
lemma sinkhornSoftmax_row_sum {n : ℕ} (ε : ℝ) (Z : Fin n → Fin n → ℝ) (i : Fin n) :
    ∑ j, sinkhornSoftmax ε Z i j = 1 + n * ε := by
  have hden : 0 < ∑ k, Real.exp (Z i k - maxFin n (Z i)) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) ⟨i, Finset.mem_univ i⟩
  have happly : ∀ j, sinkhornSoftmax ε Z i j =
      Real.exp (Z i j - maxFin n (Z i)) / ∑ k, Real.exp (Z i k - maxFin n (Z i)) + ε := by
    intro j
    simp [sinkhornSoftmax, softmaxRow, sumFin_eq_sum]
  simp_rw [happly]
  rw [Finset.sum_add_distrib, ← Finset.sum_div, div_self hden.ne']
  simp

end TensorEngine
