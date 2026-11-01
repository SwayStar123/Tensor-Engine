import TensorEngine.Proofs.CLT.IidVector
import TensorEngine.Proofs.CLT.ScaledGaussianDerivative

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.CLT

/-- Fresh row covariance plus the shared fluctuation of the preceding feature energy. -/
def twoLayerTestCovariance {ι : Type*} (ν : Measure ℝ) (g : ι → ℝ → ℝ)
    (κ : ℝ) (d : ι → ℝ) : Matrix ι ι ℝ :=
  fun i j => testCov ν g i j + κ * d i * d j

lemma twoLayerTestCovariance_quadratic {ι : Type*} [Fintype ι]
    (ν : Measure ℝ) [IsProbabilityMeasure ν] {g : ι → ℝ → ℝ}
    (h2g : ∀ i, MemLp (g i) 2 ν) (κ : ℝ) (d t : ι → ℝ) :
    t ⬝ᵥ (twoLayerTestCovariance ν g κ d *ᵥ t) =
      Var[fun z => ∑ i, t i * g i z; ν] + κ * (∑ i, t i * d i) ^ 2 := by
  rw [variance_test_sum ν h2g]
  simp only [twoLayerTestCovariance, Matrix.mulVec, dotProduct, add_mul,
    Finset.sum_add_distrib, mul_add]
  congr 1
  simp only [sq, Finset.mul_sum, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring

lemma twoLayerTestCovariance_posSemidef {ι : Type*} [Fintype ι]
    (ν : Measure ℝ) [IsProbabilityMeasure ν] {g : ι → ℝ → ℝ}
    (h2g : ∀ i, MemLp (g i) 2 ν) {κ : ℝ} (hκ : 0 ≤ κ) (d : ι → ℝ) :
    (twoLayerTestCovariance ν g κ d).PosSemidef := by
  apply Matrix.posSemidef_iff_dotProduct_mulVec.mpr
  refine ⟨?_, fun t => ?_⟩
  · ext i j
    simp only [Matrix.conjTranspose_apply, twoLayerTestCovariance, testCov, star_trivial]
    rw [covariance_comm (g j) (g i)]
    ring
  · simp only [star_trivial, twoLayerTestCovariance_quadratic ν h2g]
    exact add_nonneg (variance_nonneg _ _) (mul_nonneg hκ (sq_nonneg _))

/-- Gaussian score integration commutes with finite linear combinations of tests. -/
lemma scaledGaussianSlope_sum {ι : Type*} [Fintype ι] {ψ : ι → ℝ → ℝ}
    (hm : ∀ i, Measurable (ψ i)) {C : ℝ} {p : ℕ}
    (hψ : ∀ i z, |ψ i z| ≤ C * (1 + |z| ^ p)) (t : ι → ℝ) (σ q : ℝ) :
    scaledGaussianSlope (fun z => ∑ i, t i * ψ i z) σ q =
      ∑ i, t i * scaledGaussianSlope (ψ i) σ q := by
  have hx : MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 q.toNNReal) := by
    apply Limits.memLp_two_of_growth (by fun_prop) (C := 1) (p := 2) _ q.toNNReal
    intro x
    rw [abs_pow, one_mul]
    linarith
  have h2 (i : ι) : MemLp (fun x => ψ i (σ * x)) 2 (gaussianReal 0 q.toNNReal) :=
    Limits.memLp_two_of_growth ((hm i).comp (measurable_const_mul σ))
      (gaussian_scaled_growth_bound (hψ i) (abs_nonneg σ) le_rfl) q.toNNReal
  have hi (i : ι) : Integrable
      (fun x => ψ i (σ * x) * (x ^ 2 - q) / (2 * q ^ 2))
      (gaussianReal 0 q.toNNReal) :=
    ((h2 i).integrable_mul (hx.sub (memLp_const q))).div_const _
  unfold scaledGaussianSlope
  have he : (fun x => (∑ i, t i * ψ i (σ * x)) * (x ^ 2 - q) / (2 * q ^ 2)) =
      fun x => ∑ i, t i * (ψ i (σ * x) * (x ^ 2 - q) / (2 * q ^ 2)) := by
    funext x
    rw [Finset.sum_mul, Finset.sum_div]
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [he, integral_finsetSum _ (fun i _ => (hi i).const_mul (t i))]
  simp_rw [integral_const_mul]

#print axioms twoLayerTestCovariance_posSemidef
#print axioms scaledGaussianSlope_sum

end TensorEngine.CLT
