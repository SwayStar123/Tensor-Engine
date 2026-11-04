import TensorEngine.Proofs.CLT.Iid
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.MeasureTheory.Measure.LevyConvergence

open MeasureTheory ProbabilityTheory Filter Matrix
open scoped Topology RealInnerProductSpace

noncomputable section

namespace TensorEngine.CLT

/-- The covariance of a finite family of row statistics. -/
def testCov {A ι : Type*} [MeasurableSpace A] (ν : Measure A) (ψ : ι → A → ℝ) : Matrix ι ι ℝ :=
  fun i j => cov[ψ i, ψ j; ν]

lemma variance_test_sum {A ι : Type*} [MeasurableSpace A] [Fintype ι]
    (ν : Measure A) [IsProbabilityMeasure ν] {ψ : ι → A → ℝ} (h2 : ∀ i, MemLp (ψ i) 2 ν)
    (t : ι → ℝ) :
    Var[fun z => ∑ i, t i * ψ i z; ν] = t ⬝ᵥ (testCov ν ψ *ᵥ t) := by
  rw [variance_fun_sum (fun i => (h2 i).const_mul (t i))]
  simp only [testCov, Matrix.mulVec, dotProduct, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  rw [covariance_const_mul_left, covariance_const_mul_right]
  ring

lemma testCov_posSemidef {A ι : Type*} [MeasurableSpace A] [Fintype ι]
    (ν : Measure A) [IsProbabilityMeasure ν] {ψ : ι → A → ℝ} (h2 : ∀ i, MemLp (ψ i) 2 ν) :
    (testCov ν ψ).PosSemidef := by
  apply Matrix.posSemidef_iff_dotProduct_mulVec.mpr
  refine ⟨?_, fun t => ?_⟩
  · ext i j
    simpa [testCov, Matrix.conjTranspose_apply] using (covariance_comm (ψ j) (ψ i) (μ := ν))
  · simpa only [star_trivial, ← variance_test_sum ν h2 t] using
      variance_nonneg (fun z => ∑ i, t i * ψ i z) ν

/-- Simultaneous fluctuations, with the Euclidean topology on the finite family of tests. -/
def jointFluctuation {A ι : Type*} [MeasurableSpace A] [Fintype ι]
    (ν : Measure A) (ψ : ι → A → ℝ) (n : ℕ) (y : Fin n → A) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 (fun i => fluctuation ν (ψ i) n y)

lemma jointFluctuation_inner {A ι : Type*} [MeasurableSpace A] [Fintype ι]
    (ν : Measure A) [IsProbabilityMeasure ν] {ψ : ι → A → ℝ} (h2 : ∀ i, MemLp (ψ i) 2 ν)
    (n : ℕ) (y : Fin n → A) (t : EuclideanSpace ℝ ι) :
    inner ℝ (jointFluctuation ν ψ n y) t = fluctuation ν (fun z => ∑ i, t i * ψ i z) n y := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [jointFluctuation, WithLp.ofLp_toLp, star_trivial, dotProduct, fluctuation]
  rw [integral_finsetSum _ (fun i _ => ((h2 i).const_mul (t i)).integrable one_le_two)]
  simp_rw [integral_const_mul]
  trans (Real.sqrt n)⁻¹ * ∑ i, (t i * (∑ j, ψ i (y j)) - n * (t i * ∫ z, ψ i z ∂ν))
  · rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  · rw [Finset.sum_sub_distrib]
    congr 2
    · simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
    · rw [Finset.mul_sum]

/-- The joint finite-dimensional iid CLT, including singular covariance matrices. -/
theorem iid_joint_clt {A ι : Type*} [MeasurableSpace A] [Fintype ι] [DecidableEq ι]
    (ν : Measure A) [IsProbabilityMeasure ν] {ψ : ι → A → ℝ}
    (hm : ∀ i, Measurable (ψ i)) (h2 : ∀ i, MemLp (ψ i) 2 ν) :
    TendstoInDistribution (jointFluctuation ν ψ) atTop id
      (fun n => Measure.pi fun _ : Fin n => ν) (multivariateGaussian 0 (testCov ν ψ)) := by
  have hfl (n : ℕ) : Measurable (jointFluctuation ν ψ n) := by
    apply (show Measurable (WithLp.toLp 2 : (ι → ℝ) → EuclideanSpace ℝ ι) by fun_prop).comp
    apply measurable_pi_iff.mpr
    intro i
    exact (Finset.measurable_sum _ (fun j _ => (hm i).comp (measurable_pi_apply j))).sub_const _ |>.const_mul _
  apply TendstoInDistribution.of_tendsto_charFun (fun n => (hfl n).aemeasurable) aemeasurable_id
  intro t
  have hs := (iid_clt ν (Finset.measurable_sum Finset.univ (fun i _ => (hm i).const_mul (t i)))
    (memLp_finsetSum Finset.univ (fun i _ => (h2 i).const_mul (t i)))).tendsto_charFun 1
  simp only [Measure.map_id] at hs ⊢
  simp_rw [charFun_map_eq_charFun_map_inner_one (hfl _).aemeasurable,
    jointFluctuation_inner ν h2]
  convert hs using 1
  have hv : 0 ≤ t.ofLp ⬝ᵥ (testCov ν ψ *ᵥ t.ofLp) := by
    rw [← variance_test_sum ν h2]
    exact variance_nonneg _ _
  simp [charFun_multivariateGaussian (testCov_posSemidef ν h2), charFun_gaussianReal,
    variance_test_sum ν h2, Real.coe_toNNReal _ hv]

#print axioms iid_joint_clt

end TensorEngine.CLT
