/- The fixed-depth network CLT for the existing pseudo-Lipschitz test class. -/
import TensorEngine.Proofs.CLT.LayeredVector

open MeasureTheory ProbabilityTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.CLT

open Limits

lemma pseudoLipschitz_scalar_continuous {ψ : ℝ → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz (fun u : Fin 1 → ℝ => ψ (u 0)) L p) : Continuous ψ :=
  hψ.continuous.comp (continuous_pi fun _ => continuous_id)

lemma pseudoLipschitz_scalar_growth {ψ : ℝ → ℝ} {L : ℝ} {p : ℕ}
    (hψ : PseudoLipschitz (fun u : Fin 1 → ℝ => ψ (u 0)) L p) (z : ℝ) :
    |ψ z| ≤ ((|ψ 0| + |L|) * 2 ^ (p + 1)) * (1 + |z| ^ (p + 1)) := by
  have hg := hψ.growth (fun _ => z)
  have hn : ‖(fun _ : Fin 1 => z)‖ = |z| := by simp
  rw [hn] at hg
  simp only [Pi.zero_apply] at hg
  have hp := one_add_pow_le |z| (abs_nonneg z) (p + 1)
  rw [abs_abs] at hp
  exact hg.trans (by
    simpa only [mul_assoc] using mul_le_mul_of_nonneg_left hp
      (add_nonneg (abs_nonneg (ψ 0)) (abs_nonneg L)))

/-- A pseudo-Lipschitz test has the scalar CLT at every fixed executed hidden layer. -/
theorem layered_pseudoLipschitz_clt {φ ψ : ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz (fun u : Fin 1 → ℝ => ψ (u 0)) L p)
    (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (l : ℕ)
    (hpos : ∀ k ≤ l, 0 < postKernel σ φ (Ops.meanSquare d0 x) k) :
    TendstoInDistribution
      (fun n (ω : Space d0 n (l + 1)) => Real.sqrt n *
        ((∑ i, ψ (pre d0 n σ φ x l ω i)) / n -
          gaussAvg ψ (kernel σ φ (Ops.meanSquare d0 x) l).toNNReal))
      atTop id (fun n => law d0 n (l + 1))
      (gaussianReal 0 (layerStatisticVariance σ ψ (postKernel σ φ (Ops.meanSquare d0 x) l)
        (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)).toNNReal) :=
  layered_statistic_clt hφc hφ (pseudoLipschitz_scalar_continuous hψ)
    (pseudoLipschitz_scalar_growth hψ) d0 σ x l hpos

/-- Finite pseudo-Lipschitz test families retain their full propagated covariance. -/
theorem layered_finite_pseudoLipschitz_clt {ι : Type*} [Fintype ι] [DecidableEq ι]
    {φ : ℝ → ℝ} {ψ : ι → ℝ → ℝ}
    (hφc : Continuous φ) {Cφ : ℝ} {pφ : ℕ} (hφ : ∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ))
    {L : ι → ℝ} {p : ℕ}
    (hψ : ∀ i, PseudoLipschitz (fun u : Fin 1 → ℝ => ψ i (u 0)) (L i) p)
    (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (l : ℕ)
    (hpos : ∀ k ≤ l, 0 < postKernel σ φ (Ops.meanSquare d0 x) k) :
    TendstoInDistribution (layeredStatistics σ φ ψ x l) atTop id (fun n => law d0 n (l + 1))
      (multivariateGaussian 0 (twoLayerTestCovariance (gaussianReal 0 1)
        (fun i z => ψ i (σ * Real.sqrt (postKernel σ φ (Ops.meanSquare d0 x) l) * z))
        (layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)
        (fun i => scaledGaussianSlope (ψ i) σ (postKernel σ φ (Ops.meanSquare d0 x) l)))) := by
  let C : ι → ℝ := fun i => (|ψ i 0| + |L i|) * 2 ^ (p + 1)
  have hC (i : ι) : 0 ≤ C i := by positivity
  apply layered_finite_statistic_clt hφc hφ (fun i => pseudoLipschitz_scalar_continuous (hψ i))
    (Cψ := ∑ i, C i) (pψ := p + 1) ?_ d0 σ x l hpos
  intro i z
  exact (pseudoLipschitz_scalar_growth (hψ i) z).trans
    (mul_le_mul_of_nonneg_right
      (Finset.single_le_sum (fun j _ => hC j) (Finset.mem_univ i)) (by positivity))

#print axioms layered_pseudoLipschitz_clt
#print axioms layered_finite_pseudoLipschitz_clt

end TensorEngine.CLT
