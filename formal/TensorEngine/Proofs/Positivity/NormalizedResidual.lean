/- The nGPT residual at init for the Positivity area (`Proofs/Positivity.lean`): with a uniform step and orthogonal
   stream / branch coordinates the pre-normalisation mix does not cancel in mean square, and its renormalisation keeps
   a mean square bounded below (per draw above eps, or in expectation for bounded inputs). Built on the exact identity
   `normalized_residual_forward_identity_holds` (`Proofs/Elementwise.lean`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.Positivity.NonCancel

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Positivity

open Ops

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

set_option linter.unusedSectionVars false

/-- A uniform step makes the mix an interpolation with c = factor * s. -/
lemma normResidualMix_uniform {n : ℕ} (factor s : ℝ) (x b : Fin n → ℝ) (i : Fin n) :
    normResidualMix factor (fun _ => s) x b i = (1 - factor * s) * x i + (factor * s) * b i := by
  simp only [normResidualMix]; ring

/-- E[ms(Y)] = (∑_j E[Y_j²]) / n. -/
lemma integral_meanSquare {n : ℕ} (Y : Ω → Fin n → ℝ) (hY : ∀ j, MemLp (fun ω => Y ω j) 2) :
    ∫ ω, meanSquare n (Y ω) = (∑ j, ∫ ω, Y ω j ^ 2) / n := by
  simp only [meanSquare_eq]
  rw [integral_div, integral_finsetSum _ fun j _ => (hY j).integrable_sq]

lemma integrable_meanSquare {n : ℕ} (Y : Ω → Fin n → ℝ) (hY : ∀ j, MemLp (fun ω => Y ω j) 2) :
    Integrable (fun ω => meanSquare n (Y ω)) := by
  simp only [meanSquare_eq]
  exact (integrable_finsetSum _ fun j _ => (hY j).integrable_sq).div_const _

/-- The mix's coordinates are in L². -/
lemma memLp_mix {n : ℕ} (factor s : ℝ) (X B : Ω → Fin n → ℝ) (hX : ∀ i, MemLp (fun ω => X ω i) 2)
    (hB : ∀ i, MemLp (fun ω => B ω i) 2) (i : Fin n) :
    MemLp (fun ω => normResidualMix factor (fun _ => s) (X ω) (B ω) i) 2 := by
  simp only [normResidualMix_uniform]
  exact ((hX i).const_mul _).add ((hB i).const_mul _)

/-- Orthogonal stream and branch: E[ms(h)] = (1 - c)² E[ms(x)] + c² E[ms(b)]. -/
theorem integral_meanSquare_mix {n : ℕ} (factor s : ℝ) (X B : Ω → Fin n → ℝ)
    (hX : ∀ i, MemLp (fun ω => X ω i) 2) (hB : ∀ i, MemLp (fun ω => B ω i) 2)
    (horth : ∀ i, ∫ ω, X ω i * B ω i = 0) :
    ∫ ω, meanSquare n (normResidualMix factor (fun _ => s) (X ω) (B ω))
      = (1 - factor * s) ^ 2 * (∫ ω, meanSquare n (X ω)) + (factor * s) ^ 2 * ∫ ω, meanSquare n (B ω) := by
  set c := factor * s
  have key : ∀ j, ∫ ω, normResidualMix factor (fun _ => s) (X ω) (B ω) j ^ 2
      = (1 - c) ^ 2 * (∫ ω, X ω j ^ 2) + c ^ 2 * ∫ ω, B ω j ^ 2 := by
    intro j
    simp only [normResidualMix_uniform]
    have h := integral_add_sq (fun ω => (1 - c) * X ω j) (fun ω => c * B ω j) ((hX j).const_mul _)
      ((hB j).const_mul _)
    have e1 : ∫ ω, ((1 - c) * X ω j) ^ 2 = (1 - c) ^ 2 * ∫ ω, X ω j ^ 2 := by
      rw [← integral_const_mul]; congr 1; funext ω; ring
    have e2 : ∫ ω, (c * B ω j) ^ 2 = c ^ 2 * ∫ ω, B ω j ^ 2 := by
      rw [← integral_const_mul]; congr 1; funext ω; ring
    have e3 : ∫ ω, (1 - c) * X ω j * (c * B ω j) = (1 - c) * c * ∫ ω, X ω j * B ω j := by
      rw [← integral_const_mul]; congr 1; funext ω; ring
    rw [h, e1, e2, e3, horth j]
    ring
  rw [integral_meanSquare _ (memLp_mix factor s X B hX hB), integral_meanSquare X hX, integral_meanSquare B hB,
    Finset.sum_congr rfl fun j _ => key j, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
  ring

/-- ms(h) ≤ 2 (1 - c)² ms(x) + 2 c² ms(b), for every draw. -/
lemma meanSquare_mix_le {n : ℕ} (factor s : ℝ) (x b : Fin n → ℝ) :
    meanSquare n (normResidualMix factor (fun _ => s) x b)
      ≤ 2 * (1 - factor * s) ^ 2 * meanSquare n x + 2 * (factor * s) ^ 2 * meanSquare n b := by
  simp only [meanSquare_eq, normResidualMix_uniform]
  rw [mul_div_assoc', mul_div_assoc', ← add_div]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun j _ => ?_
  nlinarith [sq_nonneg ((1 - factor * s) * x j - factor * s * b j)]

/-- The renormalised output's mean square as a function of the mix's: ms(out) = T / (T + eps). -/
lemma meanSquare_normResidual {n : ℕ} (eps factor : ℝ) (step x b : Fin n → ℝ) (heps : 0 ≤ eps) :
    meanSquare n (normResidual eps factor step x b)
      = meanSquare n (normResidualMix factor step x b) / (meanSquare n (normResidualMix factor step x b) + eps) :=
  (normalized_residual_forward_identity_holds n eps factor step x b heps).2.1

/-- Bounded inputs: E[ms(out)] ≥ E[ms(h)] / (2 ((1 - c)² bx + c² bb) + eps), with no eps dominance. -/
theorem normResidual_lower_bounded {n : ℕ} (eps factor s bx bb : ℝ) (X B : Ω → Fin n → ℝ) (heps : 0 ≤ eps)
    (hX : ∀ i, MemLp (fun ω => X ω i) 2) (hB : ∀ i, MemLp (fun ω => B ω i) 2)
    (hbx : ∀ ω, meanSquare n (X ω) ≤ bx) (hbb : ∀ ω, meanSquare n (B ω) ≤ bb) :
    (∫ ω, meanSquare n (normResidualMix factor (fun _ => s) (X ω) (B ω)))
        / (2 * ((1 - factor * s) ^ 2 * bx + (factor * s) ^ 2 * bb) + eps)
      ≤ ∫ ω, meanSquare n (normResidual eps factor (fun _ => s) (X ω) (B ω)) := by
  set c := factor * s
  set M := 2 * ((1 - c) ^ 2 * bx + c ^ 2 * bb)
  set T : Ω → ℝ := fun ω => meanSquare n (normResidualMix factor (fun _ => s) (X ω) (B ω))
  have hT : Integrable T := integrable_meanSquare _ (memLp_mix factor s X B hX hB)
  have hT0 : ∀ ω, 0 ≤ T ω := fun ω => meanSquare_nonneg _ _
  have hTM : ∀ ω, T ω ≤ M := fun ω => by
    have h := meanSquare_mix_le factor s (X ω) (B ω)
    have h1 := mul_le_mul_of_nonneg_left (hbx ω) (sq_nonneg (1 - c))
    have h2 := mul_le_mul_of_nonneg_left (hbb ω) (sq_nonneg c)
    simp only [T, M]
    linarith
  have hout : (fun ω => meanSquare n (normResidual eps factor (fun _ => s) (X ω) (B ω)))
      = fun ω => T ω / (T ω + eps) := funext fun ω => meanSquare_normResidual eps factor _ _ _ heps
  have hF : Integrable (fun ω => T ω / (T ω + eps)) := by
    refine Integrable.mono' (integrable_const (1 : ℝ))
      (hT.aemeasurable.div (hT.aemeasurable.add_const eps)).aestronglyMeasurable (ae_of_all _ fun ω => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (div_nonneg (hT0 ω) (by linarith [hT0 ω]))]
    exact div_le_one_of_le₀ (by linarith) (by linarith [hT0 ω])
  rw [hout, ← integral_div]
  refine integral_mono (hT.div_const _) hF fun ω => ?_
  rcases (hT0 ω).eq_or_lt with h0 | hpos
  · have h0' : meanSquare n (normResidualMix factor (fun _ => s) (X ω) (B ω)) = 0 := h0.symm
    simp only [h0', zero_div]
    exact div_nonneg (hT0 ω) (by linarith [hT0 ω])
  · exact div_le_div_of_nonneg_left (hT0 ω) (by linarith) (by linarith [hTM ω])

/-- (1 - c)² a + c² b over 2 ((1 - c)² + c²) + eps is at least min(a, b) / (2 (1 + eps)), for every real c. -/
lemma min_le_mix_ratio (a b c eps : ℝ) (ha : 0 ≤ a) (hb : 0 ≤ b) (heps : 0 ≤ eps) :
    min a b / (2 * (1 + eps)) ≤ ((1 - c) ^ 2 * a + c ^ 2 * b) / (2 * ((1 - c) ^ 2 * 1 + c ^ 2 * 1) + eps) := by
  set q := (1 - c) ^ 2 + c ^ 2
  have hq : 1 / 2 ≤ q := by nlinarith [sq_nonneg (2 * c - 1)]
  have hm : 0 ≤ min a b := le_min ha hb
  have hnum : q * min a b ≤ (1 - c) ^ 2 * a + c ^ 2 * b := by
    nlinarith [mul_le_mul_of_nonneg_left (min_le_left a b) (sq_nonneg (1 - c)),
      mul_le_mul_of_nonneg_left (min_le_right a b) (sq_nonneg c)]
  have hD : 2 * ((1 - c) ^ 2 * 1 + c ^ 2 * 1) + eps = 2 * q + eps := by ring
  rw [hD]
  calc min a b / (2 * (1 + eps)) ≤ q * min a b / (2 * q + eps) := by
        rw [div_le_div_iff₀ (by linarith) (by linarith)]
        nlinarith [mul_nonneg hm heps]
    _ ≤ ((1 - c) ^ 2 * a + c ^ 2 * b) / (2 * q + eps) := div_le_div_of_nonneg_right hnum (by linarith)

end TensorEngine.Positivity
