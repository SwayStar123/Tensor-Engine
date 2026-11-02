/- Smooth Euclidean-Lipschitz approximation by mollification. -/
import Mathlib.Analysis.Calculus.BumpFunction.Convolution
import Mathlib.Analysis.Calculus.BumpFunction.FiniteDimension
import TensorEngine.Proofs.Poincare.Gradient

open MeasureTheory Metric Filter Topology
open scoped ContDiff Convolution

noncomputable section

namespace TensorEngine.Poincare

variable {n : ℕ} {F : (Fin n → ℝ) → ℝ} {K : ℝ}

/-- Mollifying `F` with a normed bump of radius `δ` is smooth, `K`-Lipschitz and `K√n δ`-close. -/
theorem exists_smooth_euclLip (hF : EuclLip K F) {ε : ℝ} (hε : 0 < ε) :
    ∃ G : (Fin n → ℝ) → ℝ, ContDiff ℝ ∞ G ∧ EuclLip K G ∧ ∀ x, |G x - F x| ≤ ε := by
  have hc := hF.continuous
  set c : ℝ := |K| * Real.sqrt n + 1 with hc0
  have hcpos : 0 < c := by positivity
  set δ : ℝ := ε / c with hδ
  have hδpos : 0 < δ := div_pos hε hcpos
  set φ : ContDiffBump (0 : Fin n → ℝ) := ⟨δ / 2, δ, half_pos hδpos, half_lt_self hδpos⟩ with hφ
  set ρ := φ.normed volume with hρ
  have hcs : HasCompactSupport ρ := φ.hasCompactSupport_normed
  have hli : LocallyIntegrable F volume := hc.locallyIntegrable
  have hex : ConvolutionExists ρ F (ContinuousLinearMap.lsmul ℝ ℝ) volume :=
    hcs.convolutionExists_left_of_continuous_right _
    (φ.contDiff_normed (n := 0)).continuous.locallyIntegrable hc
  refine ⟨ρ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] F, hcs.contDiff_convolution_left _
    φ.contDiff_normed hli, ?_, fun x => ?_⟩
  · intro x y
    have hsub : (ρ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] F) x -
        (ρ ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] F) y =
        ∫ t, ρ t * (F (x - t) - F (y - t)) := by
      simp only [convolution_def, ContinuousLinearMap.lsmul_apply, smul_eq_mul, mul_sub]
      exact (integral_sub (hex x) (hex y)).symm
    have hint : Integrable ρ := φ.integrable_normed
    rw [hsub, ← Real.norm_eq_abs]
    refine (norm_integral_le_of_norm_le (hint.mul_const (K * Real.sqrt (∑ i, (x i - y i) ^ 2)))
      (Eventually.of_forall fun t => ?_)).trans ?_
    · have h1 := hF (x - t) (y - t)
      simp only [Pi.sub_apply, sub_sub_sub_cancel_right] at h1
      rw [norm_mul, Real.norm_of_nonneg (φ.nonneg_normed t)]
      exact mul_le_mul_of_nonneg_left h1 (φ.nonneg_normed t)
    · rw [integral_mul_const, φ.integral_normed, one_mul]
  · have hd := φ.dist_normed_convolution_le (μ := volume) (g := F) (x₀ := x) hc.aestronglyMeasurable
      (ε := ε) (fun y hy => by
        rw [Real.dist_eq]
        refine (hF y x).trans ?_
        have hb : ∀ i, (y i - x i) ^ 2 ≤ δ ^ 2 := fun i => by
          have : |y i - x i| < δ := by
            have := (norm_le_pi_norm (y - x) i).trans_lt (mem_ball_iff_norm.1 hy)
            simpa using this
          exact sq_le_sq' (by linarith [abs_lt.1 this]) (by linarith [abs_lt.1 this])
        have hsum : ∑ i, (y i - x i) ^ 2 ≤ n * δ ^ 2 := by
          simpa using Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hb i
        have hsq : Real.sqrt (∑ i, (y i - x i) ^ 2) ≤ Real.sqrt n * δ := by
          rw [← Real.sqrt_sq hδpos.le, ← Real.sqrt_mul (Nat.cast_nonneg n)]
          exact Real.sqrt_le_sqrt hsum
        calc K * Real.sqrt (∑ i, (y i - x i) ^ 2) ≤ |K| * (Real.sqrt n * δ) :=
              mul_le_mul (le_abs_self K) hsq (Real.sqrt_nonneg _) (abs_nonneg K)
          _ ≤ c * δ := by nlinarith [mul_nonneg (abs_nonneg K) (Real.sqrt_nonneg (n : ℝ)), hδpos]
          _ = ε := by rw [hδ]; field_simp)
    simpa [Real.dist_eq] using hd

end TensorEngine.Poincare
