/- Joint finite families of general statistics at the second executed Gaussian layer. -/
import TensorEngine.Proofs.CLT.TwoLayer
import TensorEngine.Proofs.CLT.FiniteGaussian
import TensorEngine.Proofs.CLT.TwoLayerVectorCovariance

open MeasureTheory ProbabilityTheory Filter Matrix
open scoped Topology RealInnerProductSpace

noncomputable section
namespace TensorEngine.CLT
open Limits Programs

/-- Simultaneous centered fluctuations of finitely many second-layer tests. -/
def twoLayerStatistics {d0 : ℕ} {ι : Type*} [Fintype ι]
    (σ : ℝ) (φ : ℝ → ℝ) (ψ : ι → ℝ → ℝ) (x : Fin d0 → ℝ) (q : ℝ)
    (n : ℕ) (ω : Space d0 n 2) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 (fun i => Real.sqrt n * ((∑ j, ψ i (pre d0 n σ φ x 1 ω j)) / n -
    ∫ z, ψ i (σ * Real.sqrt q * z) ∂gaussianReal 0 1))

lemma measurable_twoLayerStatistics {d0 : ℕ} {ι : Type*} [Fintype ι]
    (σ : ℝ) {φ : ℝ → ℝ} {ψ : ι → ℝ → ℝ} (hφ : Measurable φ)
    (hψ : ∀ i, Measurable (ψ i)) (x : Fin d0 → ℝ) (q : ℝ) (n : ℕ) :
    Measurable (twoLayerStatistics σ φ ψ x q n) := by
  have hpre : Measurable (pre d0 n σ φ x 1) := by
    apply measurable_pi_iff.2
    intro i
    simp only [pre, Ops.linear_apply]
    exact (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)).mul
        ((measurable_pi_apply j).comp ((measurable_post d0 n σ hφ x 1).comp measurable_fst))).mul_const _
  apply (show Measurable (WithLp.toLp 2 : (ι → ℝ) → EuclideanSpace ℝ ι) by fun_prop).comp
  refine measurable_pi_iff.2 fun i => ?_
  exact (((Finset.measurable_sum _ fun j _ => (hψ i).comp
    ((measurable_pi_apply j).comp hpre)).div_const _).sub_const _).const_mul _

lemma twoLayerStatistics_inner {d0 : ℕ} {ι : Type*} [Fintype ι]
    (σ : ℝ) (φ : ℝ → ℝ) {ψ : ι → ℝ → ℝ} (x : Fin d0 → ℝ) (q : ℝ)
    (h2 : ∀ i, MemLp (fun z => ψ i (σ * Real.sqrt q * z)) 2 (gaussianReal 0 1))
    (n : ℕ) (ω : Space d0 n 2) (t : EuclideanSpace ℝ ι) :
    inner ℝ (twoLayerStatistics σ φ ψ x q n ω) t =
      Real.sqrt n * ((∑ j, ∑ i, t i * ψ i (pre d0 n σ φ x 1 ω j)) / n -
        ∫ z, ∑ i, t i * ψ i (σ * Real.sqrt q * z) ∂gaussianReal 0 1) := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [twoLayerStatistics, WithLp.ofLp_toLp, star_trivial, dotProduct]
  rw [integral_finsetSum _ (fun i _ => ((h2 i).const_mul (t i)).integrable one_le_two)]
  simp_rw [integral_const_mul]
  trans Real.sqrt n * (∑ i, t i * ((∑ j, ψ i (pre d0 n σ φ x 1 ω j)) / n -
    ∫ z, ψ i (σ * Real.sqrt q * z) ∂gaussianReal 0 1))
  · rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  · congr 1
    simp only [mul_sub, Finset.sum_sub_distrib, ← mul_div_assoc, ← Finset.sum_div]
    congr 1
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]

/-- Any finite family of second-layer statistics has a joint Gaussian limit. Its covariance is
    the fresh row-test covariance plus the propagated first-layer kernel covariance. -/
theorem two_layer_finite_statistic_clt {ι : Type*} [Fintype ι] [DecidableEq ι]
    {φ : ℝ → ℝ} {ψ : ι → ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    (hψc : ∀ i, Continuous (ψ i)) {Cψ : ℝ} {pψ : ℕ}
    (hψ : ∀ i z, |ψ i z| ≤ Cψ * (1 + |z| ^ pψ))
    (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (q : ℝ)
    (hqmean : twoLayerEnergy φ σ x = q) (hq : 0 < q) :
    TendstoInDistribution (twoLayerStatistics σ φ ψ x q) atTop id (fun n => law d0 n 2)
      (multivariateGaussian 0 (twoLayerTestCovariance (gaussianReal 0 1)
        (fun i z => ψ i (σ * Real.sqrt q * z))
        Var[fun z => φ (σ * Real.sqrt (Ops.meanSquare d0 x) * z) ^ 2; gaussianReal 0 1]
        (fun i => scaledGaussianSlope (ψ i) σ q))) := by
  let κ := Var[fun z => φ (σ * Real.sqrt (Ops.meanSquare d0 x) * z) ^ 2; gaussianReal 0 1]
  let g : ι → ℝ → ℝ := fun i z => ψ i (σ * Real.sqrt q * z)
  let d : ι → ℝ := fun i => scaledGaussianSlope (ψ i) σ q
  have hκ : 0 ≤ κ := variance_nonneg _ _
  have h2g (i : ι) : MemLp (g i) 2 (gaussianReal 0 1) :=
    scaledGaussian_memLp (hψc i).measurable (hψ i) σ q
  have hm (n : ℕ) : Measurable (twoLayerStatistics σ φ ψ x q n) :=
    measurable_twoLayerStatistics σ hφc.measurable (fun i => (hψc i).measurable) x q n
  apply gaussian_vector_clt_of_projections (fun n => law d0 n 2)
    (fun n => (hm n).aemeasurable)
    (twoLayerTestCovariance_posSemidef (gaussianReal 0 1) h2g hκ d)
  intro t
  have htc : Continuous (fun z => ∑ i, t i * ψ i z) :=
    continuous_finsetSum _ (fun i _ => (hψc i).const_mul (t i))
  have hs := two_layer_statistic_clt hφc hφ htc (finite_test_growth hψ t.ofLp)
    d0 σ x q hqmean hq
  have he : Var[fun z => ∑ i, t i * ψ i (σ * Real.sqrt q * z); gaussianReal 0 1] +
      scaledGaussianSlope (fun z => ∑ i, t i * ψ i z) σ q ^ 2 * κ =
      t.ofLp ⬝ᵥ (twoLayerTestCovariance (gaussianReal 0 1) g κ d *ᵥ t.ofLp) := by
    rw [twoLayerTestCovariance_quadratic (gaussianReal 0 1) h2g,
      scaledGaussianSlope_sum (fun i => (hψc i).measurable) hψ t.ofLp σ q]
    dsimp only [g, d]
    ring
  dsimp only [κ] at he
  rw [he] at hs
  simpa only [twoLayerStatistics_inner σ φ x q h2g] using hs

#print axioms two_layer_finite_statistic_clt
end TensorEngine.CLT
