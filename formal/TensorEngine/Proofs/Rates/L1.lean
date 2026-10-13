/- The L¹ form of the rates: E|X| ≤ √(E X²) for lower integrals under a probability measure (Jensen, proved by
   the pointwise inequality |X| ≤ (X²/t + t)/2 at t = √(E X²), so no measurability of X is needed), applied to
   the mean square and the Lipschitz test-function averages of `Rates/MLP.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Rates.MLP

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Rates

open Limits

/-- **Jensen for lower integrals.** If E X² ≤ B (as a lower integral, μ a probability measure), then E|X| ≤ √B. -/
lemma lintegral_abs_le_sqrt {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (X : Ω → ℝ) {B : ℝ} (hB : 0 ≤ B) (h : ∫⁻ ω, ENNReal.ofReal (X ω ^ 2) ∂μ ≤ ENNReal.ofReal B) :
    ∫⁻ ω, ENNReal.ofReal |X ω| ∂μ ≤ ENNReal.ofReal (Real.sqrt B) := by
  -- for every t > 0: E|X| ≤ t/2 + B/(2t)
  have key : ∀ t : ℝ, 0 < t → ∫⁻ ω, ENNReal.ofReal |X ω| ∂μ ≤ ENNReal.ofReal (t / 2 + 1 / (2 * t) * B) := by
    intro t ht
    refine lintegral_affine_le μ (fun ω => |X ω|) (fun ω => X ω ^ 2) (by positivity) (by positivity) hB
      (fun ω => sq_nonneg _) (fun ω => ?_) h
    have h1 : 2 * t * |X ω| ≤ X ω ^ 2 + t ^ 2 := by nlinarith [sq_nonneg (|X ω| - t), sq_abs (X ω)]
    rw [show t / 2 + 1 / (2 * t) * X ω ^ 2 = (X ω ^ 2 + t ^ 2) / (2 * t) by field_simp; ring,
      le_div_iff₀ (by positivity)]
    linarith
  rcases hB.lt_or_eq with hpos | hzero
  · have hs : 0 < Real.sqrt B := Real.sqrt_pos.mpr hpos
    refine (key _ hs).trans_eq ?_
    congr 1
    have hsq : Real.sqrt B ^ 2 = B := Real.sq_sqrt hB
    field_simp
    nlinarith [hsq]
  · subst hzero
    rw [Real.sqrt_zero, ENNReal.ofReal_zero]
    refine ENNReal.le_of_forall_pos_le_add fun ε hε _ => ?_
    refine (key (2 * ε) (by positivity)).trans ?_
    rw [zero_add, mul_zero, add_zero, show (2 * (ε : ℝ)) / 2 = ε by ring, ENNReal.ofReal_coe_nnreal]

/-- **L¹ rate of the mean square of the pre-activations:** E|ms(h^(l+1)) − q_l| ≤ √(msConst_l(n) / n). -/
theorem pre_ms_l1 (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) {n : ℕ} (hn : 0 < n) (l : ℕ) :
    ∫⁻ z, ENNReal.ofReal |Ops.meanSquare n (pre d0 n σ φ x l z) - kernel σ φ (Ops.meanSquare d0 x) l|
        ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (Real.sqrt (msConst σ φ L (Ops.meanSquare d0 x) n l / n)) := by
  have hL := lip_nonneg hφ
  have hC := postConst_nonneg σ φ hL (Ops.meanSquare d0 x) n l
  have hk := kernel_nonneg σ φ (Ops.meanSquare_nonneg d0 x) l
  have hB : 0 ≤ msConst σ φ L (Ops.meanSquare d0 x) n l / n := by
    unfold msConst
    positivity
  exact lintegral_abs_le_sqrt _ _ hB (pre_ms_mse d0 x σ hφ hn l)

/-- **L¹ rate of Lipschitz test functions:** E|(1/n) Σ ψ(h_i) − E ψ(√q_l Z)| ≤ √(testConst_l(n) / n). -/
theorem pre_test_l1 (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) {φ : ℝ → ℝ} {L : ℝ}
    (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) {n : ℕ} (hn : 0 < n) (l : ℕ) {ψ : ℝ → ℝ} {Lψ : ℝ}
    (hψ : ∀ y y', |ψ y - ψ y'| ≤ Lψ * |y - y'|) :
    ∫⁻ z, ENNReal.ofReal |(∑ i, ψ (pre d0 n σ φ x l z i)) / n
        - gaussAvg ψ (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal| ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (Real.sqrt (testConst σ φ L Lψ (Ops.meanSquare d0 x) n l / n)) := by
  have hL := lip_nonneg hφ
  have hC := postConst_nonneg σ φ hL (Ops.meanSquare d0 x) n l
  have hk := kernel_nonneg σ φ (Ops.meanSquare_nonneg d0 x) l
  have hB : 0 ≤ testConst σ φ L Lψ (Ops.meanSquare d0 x) n l / n := by
    unfold testConst
    positivity
  exact lintegral_abs_le_sqrt _ _ hB (pre_test_mse d0 x σ hφ hn l hψ)

end TensorEngine.Rates
