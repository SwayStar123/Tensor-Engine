/- History statistics: the central limit theorem for NETSOR programs in which every matrix is used once and
   each instruction reads all previous G-vars (`Limits.gvars`; residual stacks are of this form). -/
import TensorEngine.Proofs.CLT.CondLyapunov
import TensorEngine.Proofs.CLT.ScaledGaussianDerivative
import TensorEngine.Proofs.Limits.Netsor
import Mathlib.Probability.Distributions.Gaussian.Multivariate

open MeasureTheory ProbabilityTheory Filter Topology Matrix

noncomputable section

namespace TensorEngine.CLT

open Limits

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The limit variance of the G-var produced by instruction k. -/
def netsorVar (k : ℕ) : ℝ := σ k ^ 2 * gaussIter k (progVar σ φ k) (fun u => φ k u ^ 2)

/-- A test of k + 1 G-vars read on the first k: its conditional mean plus the fluctuation of the new
    G-var's variance, σ_k² φ_k², times the mean's derivative in that variance. -/
def netsorLift (k : ℕ) (ψ : (Fin (k + 1) → ℝ) → ℝ) (u : Fin k → ℝ) : ℝ :=
  condAvg ψ (netsorVar σ φ k).toNNReal u +
    gaussIter k (progVar σ φ k)
      (fun w => scaledGaussianSlope (fun y => ψ (Fin.snoc (α := fun _ => ℝ) w y)) 1 (netsorVar σ φ k)) *
      (σ k ^ 2 * φ k u ^ 2)

/-- The fresh conditional covariance of two tests given the history, averaged over the history. -/
def netsorFreshCov (k : ℕ) (ψ χ : (Fin (k + 1) → ℝ) → ℝ) : ℝ :=
  gaussIter k (progVar σ φ k) fun u =>
    condAvg (fun y => ψ y * χ y) (netsorVar σ φ k).toNNReal u -
      condAvg ψ (netsorVar σ φ k).toNNReal u * condAvg χ (netsorVar σ φ k).toNNReal u

/-- The limiting covariance of two test averages after k instructions. -/
def netsorCov : (k : ℕ) → ((Fin k → ℝ) → ℝ) → ((Fin k → ℝ) → ℝ) → ℝ
  | 0 => fun _ _ => 0
  | k + 1 => fun ψ χ =>
      netsorFreshCov σ φ k ψ χ + netsorCov k (netsorLift σ φ k ψ) (netsorLift σ φ k χ)

/-- **History CLT.** For a used-once NETSOR program with pseudo-Lipschitz nonlinearities and positive
    limit variances, finitely many pseudo-Lipschitz test averages of the k G-vars converge jointly at
    rate √n to a centred Gaussian with covariance `netsorCov`. -/
theorem netsor_clt (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) (k : ℕ)
    (hv : ∀ m < k, 0 < netsorVar σ φ m)
    {T : Type*} [Fintype T] [DecidableEq T] {ψ : T → (Fin k → ℝ) → ℝ}
    (hψ : ∀ t, ∃ L p, PseudoLipschitz (ψ t) L p) :
    TendstoInDistribution
      (fun n (ω : PSpace n k) => (WithLp.toLp 2 fun t => Real.sqrt n *
        ((∑ i, ψ t (gvars σ φ n k ω i)) / n - gaussIter k (progVar σ φ k) (ψ t)) : EuclideanSpace ℝ T))
      atTop id (fun n => progLaw n k)
      (multivariateGaussian 0 (Matrix.of fun s t => netsorCov σ φ k (ψ s) (ψ t))) := by
  sorry

end TensorEngine.CLT
