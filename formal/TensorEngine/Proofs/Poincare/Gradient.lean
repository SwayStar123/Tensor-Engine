/- Lipschitz basics for the Euclidean norm: continuity and the gradient bound `|∇F|₂ ≤ K` at differentiability
   points. -/
import Mathlib.Analysis.Calculus.Deriv.Comp
import TensorEngine.Proofs.Poincare.Defs

open Filter

noncomputable section

namespace TensorEngine.Poincare

variable {n : ℕ} {F : (Fin n → ℝ) → ℝ} {K : ℝ}

/-- A Euclidean-Lipschitz function is continuous. -/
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
  (Finset.single_le_sum (f := fun j => coordPartial F j x ^ 2) (fun _ _ => sq_nonneg _)
    (Finset.mem_univ i)).trans (euclLip_gradient_bound hF hd)

end TensorEngine.Poincare
