/- Joint finite families of hidden statistics at arbitrary fixed Gaussian MLP depth. -/
import TensorEngine.Proofs.CLT.Layered

open MeasureTheory ProbabilityTheory Filter Matrix
open scoped Topology

noncomputable section

namespace TensorEngine.CLT

open Limits

/-- Empirical test fluctuations centered at the existing deterministic kernel recursion. -/
def layeredStatistics {d0 : ℕ} {ι : Type*} [Fintype ι]
    (σ : ℝ) (φ : ℝ → ℝ) (ψ : ι → ℝ → ℝ) (x : Fin d0 → ℝ) (l n : ℕ)
    (ω : Space d0 n (l + 1)) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 (fun i => Real.sqrt n * ((∑ j, ψ i (pre d0 n σ φ x l ω j)) / n -
    gaussAvg (ψ i) (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal))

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
      (multivariateGaussian 0 (layerTestCovariance (gaussianReal 0 1)
        (fun i z => ψ i (σ * Real.sqrt (postKernel σ φ (Ops.meanSquare d0 x) l) * z))
        (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)
        (fun i => scaledGaussianSlope (ψ i) σ (postKernel σ φ (Ops.meanSquare d0 x) l)))) := by
  have h := single_joint_clt hφc hφ hψc hψ x l hpos
  have hc := tendstoInDistribution_select (singleLimit_posSemidef hφc hφ hψc hψ hpos) h
    (Sum.inr_injective (α := Fin 1 × Fin 1))
  have hseq : (fun n ω => (WithLp.toLp 2 fun i => layeredGramStatistic σ (mlpLayers φ)
      (fun i (u : Fin 1 → ℝ) => ψ i (u 0)) (fun _ : Fin 1 => x) l n ω (Sum.inr i) :
      EuclideanSpace ℝ ι)) = layeredStatistics σ φ ψ x l := by
    funext n ω
    simp only [layeredStatistics,
      layeredGramStatistic_inr hφc.measurable (fun i => (hψc i).measurable) x l n ω (hpos l le_rfl).le]
  have hM : (singleLimit σ φ ψ x l).submatrix Sum.inr Sum.inr = layerTestCovariance (gaussianReal 0 1)
      (fun i z => ψ i (σ * Real.sqrt (postKernel σ φ (Ops.meanSquare d0 x) l) * z))
      (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)
      (fun i => scaledGaussianSlope (ψ i) σ (postKernel σ φ (Ops.meanSquare d0 x) l)) := by
    ext i j
    simp [singleLimit]
  simpa only [hseq, hM] using hc

#print axioms layered_finite_statistic_clt

end TensorEngine.CLT
