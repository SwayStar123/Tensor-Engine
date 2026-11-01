/- A Cramér–Wold lift for Gaussian limits on arbitrary width-dependent source spaces. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.MeasureTheory.Measure.LevyConvergence

open MeasureTheory ProbabilityTheory Filter Matrix
open scoped Topology RealInnerProductSpace

noncomputable section
namespace TensorEngine.CLT

lemma finite_test_growth {ι : Type*} [Fintype ι] {ψ : ι → ℝ → ℝ} {C : ℝ} {p : ℕ}
    (hψ : ∀ i z, |ψ i z| ≤ C * (1 + |z| ^ p)) (t : ι → ℝ) (z : ℝ) :
    |∑ i, t i * ψ i z| ≤ (∑ i, |t i| * C) * (1 + |z| ^ p) := by
  calc
    |∑ i, t i * ψ i z| ≤ ∑ i, |t i * ψ i z| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, |t i| * (C * (1 + |z| ^ p)) := by
      apply Finset.sum_le_sum
      intro i _
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hψ i z) (abs_nonneg _)
    _ = (∑ i, |t i| * C) * (1 + |z| ^ p) := by simp only [Finset.sum_mul, mul_assoc]

/-- Scalar projection CLTs determine a joint Gaussian limit, also for singular covariance. -/
theorem gaussian_vector_clt_of_projections {ι : Type*} [Fintype ι] [DecidableEq ι]
    {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
    {X : ∀ n, Ω n → EuclideanSpace ℝ ι} (hm : ∀ n, AEMeasurable (X n) (μ n))
    {K : Matrix ι ι ℝ} (hK : K.PosSemidef)
    (hproj : ∀ t : EuclideanSpace ℝ ι,
      TendstoInDistribution (fun n ω => inner ℝ (X n ω) t) atTop id μ
        (gaussianReal 0 (t.ofLp ⬝ᵥ (K *ᵥ t.ofLp)).toNNReal)) :
    TendstoInDistribution X atTop id μ (multivariateGaussian 0 K) := by
  apply TendstoInDistribution.of_tendsto_charFun hm aemeasurable_id
  intro t
  have hs := (hproj t).tendsto_charFun 1
  simp only [Measure.map_id] at hs ⊢
  simp_rw [charFun_map_eq_charFun_map_inner_one (hm _)]
  convert hs using 1
  have hv : 0 ≤ t.ofLp ⬝ᵥ (K *ᵥ t.ofLp) := by
    simpa only [star_trivial] using hK.dotProduct_mulVec_nonneg t.ofLp
  simp [charFun_multivariateGaussian hK, charFun_gaussianReal, Real.coe_toNNReal _ hv]

#print axioms gaussian_vector_clt_of_projections
end TensorEngine.CLT
