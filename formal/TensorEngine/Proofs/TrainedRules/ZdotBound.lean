/- Bessel's inequality for the standard Gaussian coordinates (`bessel_coords`): the coefficients E[ξ_t f] of a
   pseudo-Lipschitz f along any set of coordinates satisfy Σ_t E[ξ_t f]² <= E f². The rectangular Ż coefficients'
   Bessel bound (`Blocks/RectZdot/Coef.lean`, `propagation_zdot`) is this inequality for the class-filtered
   Gaussians. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MStein

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

/-- Bessel's inequality for the standard Gaussian coordinates: for f in L² (pseudo-Lipschitz), the coefficients
    E[ξ_t f] of any set of coordinates satisfy Σ_t E[ξ_t f]² <= E f². -/
theorem bessel_coords {k : ℕ} (T : Finset (Fin k)) {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz f L p) :
    ∑ t ∈ T, (∫ ξ, ξ t * f ξ ∂(stdPi k)) ^ 2 ≤ ∫ ξ, f ξ * f ξ ∂(stdPi k) := by
  set c : Fin k → ℝ := fun t => ∫ ξ, ξ t * f ξ ∂(stdPi k) with hc
  have hff : Integrable (fun ξ => f ξ * f ξ) (stdPi k) := by
    have h := PseudoLipschitz.mul' hf hf
    exact integrable_stdPi_of_growth h.continuous.aestronglyMeasurable fun ξ => h.growth ξ
  have htf : ∀ t, Integrable (fun ξ => ξ t * f ξ) (stdPi k) := fun t => integrable_coord_mul_pl t hf
  have htt : ∀ s t : Fin k, Integrable (fun ξ : Fin k → ℝ => ξ s * ξ t) (stdPi k) := by
    intro s t
    rw [← stdG_fin]
    exact (memLp_coord s).integrable_mul (memLp_coord t)
  -- the squared distance to the projection
  have hsq : ∀ ξ, (f ξ - ∑ t ∈ T, c t * ξ t) * (f ξ - ∑ t ∈ T, c t * ξ t)
      = f ξ * f ξ - 2 * ∑ t ∈ T, c t * (ξ t * f ξ) + ∑ s ∈ T, ∑ t ∈ T, (c s * c t) * (ξ s * ξ t) := by
    intro ξ
    have hg : (∑ t ∈ T, c t * ξ t) * (∑ t ∈ T, c t * ξ t) = ∑ s ∈ T, ∑ t ∈ T, (c s * c t) * (ξ s * ξ t) := by
      rw [Finset.sum_mul_sum]
      exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => by ring
    have hfg : f ξ * ∑ t ∈ T, c t * ξ t = ∑ t ∈ T, c t * (ξ t * f ξ) := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun t _ => by ring
    calc (f ξ - ∑ t ∈ T, c t * ξ t) * (f ξ - ∑ t ∈ T, c t * ξ t)
        = f ξ * f ξ - 2 * (f ξ * ∑ t ∈ T, c t * ξ t) + (∑ t ∈ T, c t * ξ t) * (∑ t ∈ T, c t * ξ t) := by ring
      _ = _ := by rw [hfg, hg]
  have hint1 : Integrable (fun ξ => ∑ t ∈ T, c t * (ξ t * f ξ)) (stdPi k) :=
    integrable_finset_sum _ fun t _ => (htf t).const_mul (c t)
  have hint1' : Integrable (fun ξ => 2 * ∑ t ∈ T, c t * (ξ t * f ξ)) (stdPi k) := hint1.const_mul 2
  have hint2 : Integrable (fun ξ => ∑ s ∈ T, ∑ t ∈ T, (c s * c t) * (ξ s * ξ t)) (stdPi k) :=
    integrable_finset_sum _ fun s _ => integrable_finset_sum _ fun t _ => (htt s t).const_mul _
  have hi12 : Integrable (fun ξ => f ξ * f ξ - 2 * ∑ t ∈ T, c t * (ξ t * f ξ)) (stdPi k) := hff.sub hint1'
  have hnn : 0 ≤ ∫ ξ, (f ξ - ∑ t ∈ T, c t * ξ t) * (f ξ - ∑ t ∈ T, c t * ξ t) ∂(stdPi k) :=
    integral_nonneg fun ξ => mul_self_nonneg _
  simp only [hsq] at hnn
  rw [integral_add hi12 hint2, integral_sub hff hint1', integral_const_mul,
    integral_finset_sum _ fun t _ => (htf t).const_mul (c t),
    integral_finset_sum _ fun s _ => integrable_finset_sum _ fun t _ => (htt s t).const_mul _] at hnn
  have e1 : ∑ t ∈ T, ∫ ξ, c t * (ξ t * f ξ) ∂(stdPi k) = ∑ t ∈ T, c t ^ 2 := by
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [integral_const_mul]; simp only [hc]; ring
  have e2 : ∑ s ∈ T, ∫ ξ, ∑ t ∈ T, (c s * c t) * (ξ s * ξ t) ∂(stdPi k) = ∑ t ∈ T, c t ^ 2 := by
    have : ∀ s ∈ T, ∫ ξ, ∑ t ∈ T, (c s * c t) * (ξ s * ξ t) ∂(stdPi k) = c s ^ 2 := by
      intro s hs
      rw [integral_finset_sum _ fun t _ => (htt s t).const_mul _]
      simp only [integral_const_mul, integral_coord_mul]
      rw [Finset.sum_eq_single s]
      · simp [sq]
      · intro t _ hts; simp [Ne.symm hts]
      · intro h; exact absurd hs h
    exact Finset.sum_congr rfl this
  rw [e1, e2] at hnn
  simp only [hc] at *
  linarith

end TensorEngine.Programs.GenX
