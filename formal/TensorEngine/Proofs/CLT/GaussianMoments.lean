import Mathlib.Probability.Distributions.Gaussian.Multivariate

open MeasureTheory ProbabilityTheory

namespace TensorEngine.CLT

/-- The raw second moment retains the squared mean, including at singular covariance. -/
lemma gaussian_coord_second_moment {ι : Type*} [Fintype ι] [DecidableEq ι]
    (m : EuclideanSpace ℝ ι) {K : Matrix ι ι ℝ} (hK : K.PosSemidef) (i : ι) :
    (∫ z, z i ^ 2 ∂(multivariateGaussian m K)) = K i i + m i ^ 2 := by
  have hL : MemLp (fun z : EuclideanSpace ℝ ι => z i) 2 (multivariateGaussian m K) :=
    IsGaussian.memLp_dual _ (EuclideanSpace.proj i) 2 (by norm_num)
  have hm : (∫ z, z i ∂(multivariateGaussian m K)) = m i := by
    change (∫ z, (EuclideanSpace.proj (𝕜 := ℝ) i) z ∂(multivariateGaussian m K)) =
      (EuclideanSpace.proj (𝕜 := ℝ) i) m
    rw [(EuclideanSpace.proj (𝕜 := ℝ) i).integral_comp_id_comm
      (IsGaussian.integrable_id (μ := multivariateGaussian m K)), integral_id_multivariateGaussian]
  have hv := (variance_eq_sub hL).symm.trans (variance_eval_multivariateGaussian (μ := m) hK i)
  change (∫ z, z i ^ 2 ∂(multivariateGaussian m K)) -
    (∫ z, z i ∂(multivariateGaussian m K)) ^ 2 = K i i at hv
  rw [hm] at hv
  exact sub_eq_iff_eq_add.mp hv

end TensorEngine.CLT
