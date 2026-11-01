/- Joint finite families of hidden statistics at arbitrary fixed Gaussian MLP depth. -/
import TensorEngine.Proofs.CLT.Layered
import TensorEngine.Proofs.CLT.TwoLayerVectorCovariance
import TensorEngine.Proofs.CLT.FiniteGaussian

open MeasureTheory ProbabilityTheory Filter Matrix
open scoped Topology RealInnerProductSpace

noncomputable section

namespace TensorEngine.CLT

open Limits

/-- Empirical test fluctuations centered at the existing deterministic kernel recursion. -/
def layeredStatistics {d0 : ℕ} {ι : Type*} [Fintype ι]
    (σ : ℝ) (φ : ℝ → ℝ) (ψ : ι → ℝ → ℝ) (x : Fin d0 → ℝ) (l n : ℕ)
    (ω : Space d0 n (l + 1)) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 (fun i => Real.sqrt n * ((∑ j, ψ i (pre d0 n σ φ x l ω j)) / n -
    gaussAvg (ψ i) (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal))

lemma measurable_layeredStatistics {d0 : ℕ} {ι : Type*} [Fintype ι]
    (σ : ℝ) {φ : ℝ → ℝ} {ψ : ι → ℝ → ℝ} (hφ : Measurable φ)
    (hψ : ∀ i, Measurable (ψ i)) (x : Fin d0 → ℝ) (l n : ℕ) :
    Measurable (layeredStatistics σ φ ψ x l n) := by
  have hpre : Measurable (pre d0 n σ φ x l) :=
    measurable_linear_step (measurable_post d0 n σ hφ x l) σ
  apply (show Measurable (WithLp.toLp 2 : (ι → ℝ) → EuclideanSpace ℝ ι) by fun_prop).comp
  refine measurable_pi_iff.2 fun i => ?_
  exact (((Finset.measurable_sum _ fun j _ => (hψ i).comp
    ((measurable_pi_apply j).comp hpre)).div_const _).sub_const _).const_mul _

lemma layeredStatistics_inner {d0 : ℕ} {ι : Type*} [Fintype ι]
    (σ : ℝ) (φ : ℝ → ℝ) {ψ : ι → ℝ → ℝ} (x : Fin d0 → ℝ) (l : ℕ)
    (h2 : ∀ i, MemLp (ψ i) 2 (gaussianReal 0 (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal))
    (n : ℕ) (ω : Space d0 n (l + 1)) (t : EuclideanSpace ℝ ι) :
    inner ℝ (layeredStatistics σ φ ψ x l n ω) t =
      Real.sqrt n * ((∑ j, ∑ i, t i * ψ i (pre d0 n σ φ x l ω j)) / n -
        gaussAvg (fun z => ∑ i, t i * ψ i z) (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal) := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [layeredStatistics, WithLp.ofLp_toLp, star_trivial, dotProduct, gaussAvg]
  rw [integral_finsetSum _ (fun i _ => ((h2 i).const_mul (t i)).integrable one_le_two)]
  simp_rw [integral_const_mul]
  trans Real.sqrt n * (∑ i, t i * ((∑ j, ψ i (pre d0 n σ φ x l ω j)) / n -
    ∫ z, ψ i z ∂gaussianReal 0 (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal))
  · rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  · congr 1
    simp only [mul_sub, Finset.sum_sub_distrib, ← mul_div_assoc, ← Finset.sum_div]
    congr 1
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]

/-- Finite families of hidden statistics converge jointly at every fixed depth. The covariance
    retains both fresh row fluctuations and the propagated preceding-layer energy fluctuation. -/
theorem layered_finite_statistic_clt {ι : Type*} [Fintype ι] [DecidableEq ι]
    {φ : ℝ → ℝ} {ψ : ι → ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    (hψc : ∀ i, Continuous (ψ i)) {Cψ : ℝ} {pψ : ℕ}
    (hψ : ∀ i z, |ψ i z| ≤ Cψ * (1 + |z| ^ pψ))
    (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (l : ℕ)
    (hpos : ∀ k ≤ l, 0 < postKernel σ φ (Ops.meanSquare d0 x) k) :
    TendstoInDistribution (layeredStatistics σ φ ψ x l) atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (twoLayerTestCovariance (gaussianReal 0 1)
        (fun i z => ψ i (σ * Real.sqrt (postKernel σ φ (Ops.meanSquare d0 x) l) * z))
        (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)
        (fun i => scaledGaussianSlope (ψ i) σ (postKernel σ φ (Ops.meanSquare d0 x) l)))) := by
  let q := postKernel σ φ (Ops.meanSquare d0 x) l
  let κ := layerEnergyVariance σ φ (Ops.meanSquare d0 x) l
  let g : ι → ℝ → ℝ := fun i z => ψ i (σ * Real.sqrt q * z)
  let d : ι → ℝ := fun i => scaledGaussianSlope (ψ i) σ q
  have h2g (i : ι) : MemLp (g i) 2 (gaussianReal 0 1) :=
    scaledGaussian_memLp (hψc i).measurable (hψ i) σ q
  have h2 (i : ι) : MemLp (ψ i) 2
      (gaussianReal 0 (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal) :=
    memLp_two_of_growth (hψc i).measurable (hψ i) _
  apply gaussian_vector_clt_of_projections (fun n => law d0 n (l + 1))
    (fun n => (measurable_layeredStatistics σ hφc.measurable
      (fun i => (hψc i).measurable) x l n).aemeasurable)
    (twoLayerTestCovariance_posSemidef (gaussianReal 0 1) h2g
      (layerEnergyVariance_nonneg σ φ (Ops.meanSquare d0 x) l) d)
  intro t
  have htc : Continuous (fun z => ∑ i, t i * ψ i z) :=
    continuous_finsetSum _ (fun i _ => (hψc i).const_mul (t i))
  have hs := layered_statistic_clt hφc hφ htc (finite_test_growth hψ t.ofLp) d0 σ x l hpos
  have he : layerStatisticVariance σ (fun z => ∑ i, t i * ψ i z) q κ =
      t.ofLp ⬝ᵥ (twoLayerTestCovariance (gaussianReal 0 1) g κ d *ᵥ t.ofLp) := by
    rw [layerStatisticVariance, twoLayerTestCovariance_quadratic (gaussianReal 0 1) h2g,
      scaledGaussianSlope_sum (fun i => (hψc i).measurable) hψ t.ofLp σ q]
    dsimp only [g, d]
    ring
  rw [← he]
  simpa only [layeredStatistics_inner σ φ x l h2] using hs

#print axioms layered_finite_statistic_clt

end TensorEngine.CLT
