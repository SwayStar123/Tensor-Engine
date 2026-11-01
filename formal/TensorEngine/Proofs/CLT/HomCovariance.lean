/- The independent layer-energy statistics have diagonal covariance, and their linearized product
   has an explicit scalar Gaussian variance. -/
import TensorEngine.Proofs.CLT.IidVector
import TensorEngine.Proofs.Rates.Hom
import TensorEngine.Proofs.Programs.Gauss

open MeasureTheory ProbabilityTheory Filter Matrix
open scoped Topology RealInnerProductSpace

noncomputable section

namespace TensorEngine.CLT

open Programs Limits Rates

variable {φ : ℝ → ℝ} (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y)
include hh

lemma hom_stat_measurable (l : ℕ) (i : Fin l) :
    Measurable (fun z : Fin l → ℝ => φ (z i) ^ 2) :=
  (((lip_continuous (hom_lip hh)).measurable).comp (measurable_pi_apply i)).pow_const 2

lemma hom_stat_memLp (l : ℕ) (i : Fin l) :
    MemLp (fun z : Fin l → ℝ => φ (z i) ^ 2) 2 (stdPi l) :=
  (memLp_two_of_growth ((lip_continuous (hom_lip hh)).measurable.pow_const 2)
    (growth_sq (lip_growth' (hom_lip hh))) 1).comp_measurePreserving
      (measurePreserving_eval (fun _ : Fin l => gaussianReal 0 1) i)

lemma hom_stat_mean (l : ℕ) (i : Fin l) :
    ∫ z, φ (z i) ^ 2 ∂(stdPi l) = homG φ := by
  have h := integral_map (μ := stdPi l) (φ := fun z : Fin l → ℝ => z i)
    (f := fun x => φ x ^ 2) (measurable_pi_apply i).aemeasurable
    ((lip_continuous (hom_lip hh)).measurable.pow_const 2).aestronglyMeasurable
  rw [← stdG_fin, map_coord] at h
  exact h.symm

/-- Distinct layer-energy statistics are independent; each has variance κ. -/
theorem hom_testCov (l : ℕ) (i j : Fin l) :
    testCov (stdPi l) (fun i z => φ (z i) ^ 2) i j = if i = j then homKappa φ else 0 := by
  by_cases hij : i = j
  · subst j
    rw [ite_eq_left rfl, testCov, covariance_self (hom_stat_measurable hh l i).aemeasurable]
    have hv := variance_map (μ := stdPi l) (X := fun x => φ x ^ 2)
      ((lip_continuous (hom_lip hh)).measurable.pow_const 2).aemeasurable
      (measurable_pi_apply i).aemeasurable
    rw [← stdG_fin, map_coord] at hv
    have hv' : Var[fun z : Fin l → ℝ => φ (z i) ^ 2; stdPi l] =
        Var[fun x => φ x ^ 2; gaussianReal 0 1] := by simpa only [stdG_fin, Function.comp_def] using hv.symm
    rw [hv', variance_hom hh]
    simp
  · rw [ite_eq_right hij, testCov]
    have hi := iIndepFun_pi (μ := fun _ : Fin l => gaussianReal 0 1)
      (X := fun _ x => φ x ^ 2)
      (fun _ => ((lip_continuous (hom_lip hh)).measurable.pow_const 2).aemeasurable)
    exact (hi.indepFun hij).covariance_eq_zero (hom_stat_memLp hh l i) (hom_stat_memLp hh l j)

set_option backward.isDefEq.respectTransparency false in
/-- The scalar linearization of a product of independent Gaussian layer energies is Gaussian. -/
theorem hom_sum_gaussian_law (l : ℕ) (c : ℝ) :
    (multivariateGaussian 0 (testCov (stdPi l) (fun i z => φ (z i) ^ 2))).map
      (fun z : EuclideanSpace ℝ (Fin l) => c * ∑ i, z i) =
      gaussianReal 0 (c ^ 2 * l * homKappa φ).toNNReal := by
  let K := testCov (stdPi l) (fun i z => φ (z i) ^ 2)
  let μ := multivariateGaussian (0 : EuclideanSpace ℝ (Fin l)) K
  let L : EuclideanSpace ℝ (Fin l) →L[ℝ] ℝ := ∑ i : Fin l, c • EuclideanSpace.proj i
  have hL : ∀ z, L z = c * ∑ i, z i := by
    intro z
    simp [L, Finset.mul_sum]
  have hmean : ∫ z, L z ∂μ = 0 := by
    rw [L.integral_comp_id_comm IsGaussian.integrable_id]
    simp [μ]
  have hmem : ∀ i : Fin l, MemLp (fun z : EuclideanSpace ℝ (Fin l) => z i) 2 μ := fun i =>
    IsGaussian.memLp_dual μ (EuclideanSpace.proj i) 2 (by norm_num)
  have hK : K.PosSemidef := testCov_posSemidef (stdPi l) (hom_stat_memLp hh l)
  have hvar : Var[L; μ] = c ^ 2 * l * homKappa φ := by
    have he : (L : EuclideanSpace ℝ (Fin l) → ℝ) = fun z => ∑ i : Fin l, c * z i := by
      funext z
      rw [hL, Finset.mul_sum]
    rw [he, variance_fun_sum (fun i => (hmem i).const_mul c)]
    simp only [μ] at hmem ⊢
    simp_rw [covariance_const_mul_left, covariance_const_mul_right,
      covariance_eval_multivariateGaussian hK]
    simp only [K]
    simp_rw [hom_testCov hh]
    simp [mul_ite, mul_comm, mul_left_comm, mul_assoc]
    ring
  have hmap := IsGaussian.map_eq_gaussianReal (μ := μ) L
  rw [hmean, hvar] at hmap
  have hLf : (L : EuclideanSpace ℝ (Fin l) → ℝ) = fun z => c * ∑ i, z i := funext hL
  rw [hLf] at hmap
  exact hmap

#print axioms hom_testCov
#print axioms hom_sum_gaussian_law

end TensorEngine.CLT
