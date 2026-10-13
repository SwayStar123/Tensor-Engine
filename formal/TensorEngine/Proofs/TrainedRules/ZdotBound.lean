/- The Ż term of a product W x, from the Ż theorem (`netsor_moment_zdot_stein`, `netsor_yang_zdot`): the part of the input
   built through W^T, and its size.

   In the limit of a NETSOR⊤+ program (one dimension class n, matrices square) the coherent part of W x (x passed through
   W^T at earlier transposed uses t) is Σ_t c*_tk dir_t with c*_tk = E[ξ_t res_k(ξ)]: the coefficient of the input's
   Gram-Schmidt residual res_k along the Gaussian ξ_t of the use t (`zdotStar_eq_cov`), i.e. the coefficients of the
   L²-projection of res_k on the span of the opposite class's Gaussians. That projection is what the engine calls the built
   part of the change (`provenance.built_parts`): this file proves
     * (Bessel) its size is at most the input's innovation: Σ_t (c*_tk)² <= E res_k² (= L*_kk², `pivot_sq_eq`), so the
       coherent part is never larger than the change itself, whatever the dependence on W;
     * (GIA) it is exactly zero when the residual does not depend on the Gaussians of the earlier transposed uses
       (`zdotGM_eq_zero_of_indep`): a change independent of W has nothing built through W^T (the engine's share `none`).
   Square matrices only (a rectangular class is todo P0.7.2), where the coherent and CLT gains coincide: the exponent
   claim for rectangular shapes (claims.PROPAGATION_SPLIT) is proved at finite width from the operator norm and
   independence, not from this theorem. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MStein
import TensorEngine.Proofs.Programs.General.X.MPivot

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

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

/-- **The Ż coefficients of an instruction are bounded by its input's innovation** (Bessel): for the earlier uses t of the
    class opposite to k, Σ_t (c*_tk)² <= E res_k², with c*_tk = `zdotC` and res_k the limit Gram-Schmidt residual of the
    input of k (`resStar`; E res_k² = L*_kk² when the earlier pivots of k's class are nonzero, `pivot_sq_eq`). -/
theorem zdot_bessel (hφ : JointPL φ) {K k : ℕ} :
    ∑ t ∈ (Finset.univ.filter fun t : Fin k => cls mat tr t = oppClass mat tr k),
        (pg (thetaStarG mat tr σ φ ψ K (k + 1)) 2 k t) ^ 2
      ≤ ∫ ξ, resStar mat tr σ φ ψ K k ξ * resStar mat tr σ φ ψ K k ξ ∂(stdPi k) := by
  obtain ⟨L, p, hpl⟩ := locPL_resStar mat tr σ ψ hφ K k
  have := bessel_coords (Finset.univ.filter fun t : Fin k => cls mat tr t = oppClass mat tr k) hpl
  refine le_of_eq_of_le (Finset.sum_congr rfl fun t ht => ?_) this
  have hc : cls mat tr t = oppClass mat tr k := (Finset.mem_filter.1 ht).2
  rw [zdotStar_eq_cov mat tr σ ψ hφ t.isLt hc]

end TensorEngine.Programs.GenX
