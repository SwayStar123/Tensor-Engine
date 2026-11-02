/- Smooth Euclidean-Lipschitz approximation by mollification, and the gradient bound
   `|∇F|₂ ≤ K` at differentiability points. -/
import Mathlib.Analysis.Calculus.BumpFunction.Convolution
import Mathlib.Analysis.Calculus.BumpFunction.FiniteDimension
import Mathlib.Analysis.Calculus.Deriv.Comp
import TensorEngine.Proofs.Poincare.Defs

open MeasureTheory Metric Filter Topology
open scoped ContDiff Convolution

noncomputable section

namespace TensorEngine.Poincare

variable {n : ℕ} {F : (Fin n → ℝ) → ℝ} {K : ℝ}

theorem EuclLip.continuous (hF : EuclLip K F) : Continuous F := by
  rw [continuous_iff_continuousAt]
  intro x
  have hc : Continuous fun y : Fin n → ℝ => K * Real.sqrt (∑ i, (y i - x i) ^ 2) := by
    fun_prop
  have h := hc.tendsto x
  simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, Finset.sum_const_zero,
    Real.sqrt_zero, mul_zero] at h
  exact tendsto_iff_norm_sub_tendsto_zero.2
    (squeeze_zero (fun _ => norm_nonneg _) (fun y => hF y x) h)

/-- A Euclidean `K`-Lipschitz function has gradient of ℓ² norm at most `K` where differentiable. -/
theorem euclLip_gradient_bound {x : Fin n → ℝ} (hF : EuclLip K F) (hd : DifferentiableAt ℝ F x) :
    ∑ i, (coordPartial F i x) ^ 2 ≤ K ^ 2 := by
  set v : Fin n → ℝ := fun i => coordPartial F i x with hv
  set S := ∑ i, v i ^ 2 with hS
  have hS0 : 0 ≤ S := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hfd : fderiv ℝ F x v = S := by
    have : v = ∑ i, v i • (Pi.single i 1 : Fin n → ℝ) := by
      ext j
      simp [Finset.sum_apply, Pi.single_apply]
    conv_lhs => rw [this]
    simp [map_sum, hS, hv, coordPartial, sq]
  rcases hS0.eq_or_lt with h0 | hpos
  · rw [← h0]
    exact sq_nonneg K
  have hs : 0 < Real.sqrt S := Real.sqrt_pos.2 hpos
  have hss : Real.sqrt S * Real.sqrt S = S := Real.mul_self_sqrt hS0
  have hK : 0 ≤ K := by
    have h1 := hF (x + v) x
    have h2 : ∑ i, ((x + v) i - x i) ^ 2 = S := by simp [hS]
    rw [h2] at h1
    exact nonneg_of_mul_nonneg_left ((abs_nonneg _).trans h1) hs
  have hl : HasDerivAt (fun t : ℝ => x + t • v) v 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const v).const_add x
  have hcomp : HasDerivAt (fun t : ℝ => F (x + t • v)) (fderiv ℝ F x v) 0 :=
    hd.hasFDerivAt.comp_hasDerivAt_of_eq 0 hl (by simp)
  have hle := hcomp.le_of_lip' (C := K * Real.sqrt S) (mul_nonneg hK hs.le)
    (Eventually.of_forall fun t => by
      have h1 := hF (x + t • v) (x + (0 : ℝ) • v)
      have h2 : ∑ i, ((x + t • v) i - (x + (0 : ℝ) • v) i) ^ 2 = t ^ 2 * S := by
        simp [hS, Finset.mul_sum, mul_pow]
      rw [h2, Real.sqrt_mul (sq_nonneg t), Real.sqrt_sq_eq_abs] at h1
      rw [sub_zero, Real.norm_eq_abs, Real.norm_eq_abs]
      calc _ ≤ _ := h1
        _ = _ := by ring)
  rw [hfd, Real.norm_of_nonneg hS0] at hle
  have : Real.sqrt S ≤ K := by nlinarith
  nlinarith

/-- Each squared partial of a `K`-Lipschitz function is at most `K²` where it is differentiable. -/
theorem coordPartial_sq_le {x : Fin n → ℝ} (hF : EuclLip K F) (hd : DifferentiableAt ℝ F x) (i : Fin n) :
    coordPartial F i x ^ 2 ≤ K ^ 2 :=
  (Finset.single_le_sum (f := fun j => coordPartial F j x ^ 2) (fun j _ => sq_nonneg _)
    (Finset.mem_univ i)).trans (euclLip_gradient_bound hF hd)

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
