/- One Gaussian layer over several inputs: the fluctuation of the input Gram matrix propagates into the
   next statistics through the covariance gradient, on top of independent fresh row noise. -/
import TensorEngine.Proofs.CLT.GramLaw
import TensorEngine.Proofs.CLT.VectorDelta
import TensorEngine.Proofs.CLT.IndependentLimit

open MeasureTheory ProbabilityTheory Matrix Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

/-- Joint covariance of an input fluctuation (covariance V) and statistics that add fresh noise
    (covariance C) to the input fluctuation propagated by J. -/
def gramStepCovariance {I T : Type*} [Fintype I] (V : Matrix I I ℝ) (C : Matrix T T ℝ)
    (J : Matrix T I ℝ) : Matrix (I ⊕ T) (I ⊕ T) ℝ :=
  Matrix.fromBlocks V (V * Jᵀ) (J * V) (C + J * V * Jᵀ)

lemma gramStepCovariance_posSemidef {I T : Type*} [Fintype I] [Fintype T]
    {V : Matrix I I ℝ} {C : Matrix T T ℝ} (hV : V.PosSemidef) (hC : C.PosSemidef) (J : Matrix T I ℝ) :
    (gramStepCovariance V C J).PosSemidef := by
  sorry

/-- Covariance of the tests under the limiting rows N(0, σ² K). -/
def gramTestCov {k : ℕ} {T : Type*} (σ : ℝ) (ψ : T → (Fin k → ℝ) → ℝ) (K : Matrix (Fin k) (Fin k) ℝ) :
    Matrix T T ℝ :=
  testCov (multivariateGaussian 0 (σ ^ 2 • K)) (fun t y => ψ t y.ofLp)

/-- J t (a, b) = ∂ E ψ_t(N(0, σ² K)) / ∂K_ab (symmetrised). -/
def gramSlope {k : ℕ} {T : Type*} (σ : ℝ) (ψ : T → (Fin k → ℝ) → ℝ) (K : Matrix (Fin k) (Fin k) ℝ) :
    Matrix T (Fin k × Fin k) ℝ :=
  Matrix.of fun t ab => σ ^ 2 * gaussCovGrad (ψ t) (σ ^ 2 • K) ab

/-- The √n-centred input Gram matrix of a layer and statistics of its preactivation rows, one vector. -/
def gramStepStatistic {k : ℕ} {T : Type*} (σ : ℝ) (ψ : T → (Fin k → ℝ) → ℝ)
    (K : Matrix (Fin k) (Fin k) ℝ) (d n : ℕ) (a : Fin k → Fin d → ℝ) (W : Fin n → Fin d → ℝ) :
    EuclideanSpace ℝ ((Fin k × Fin k) ⊕ T) :=
  WithLp.toLp 2 (Sum.elim (fun ab => Real.sqrt n * (gram d a ab.1 ab.2 - K ab.1 ab.2))
    (fun t => Real.sqrt n * ((∑ i, ψ t (fun b => Ops.linear (σ / Real.sqrt d) W (a b) i)) / n -
      gaussMean (ψ t) (σ ^ 2 • K))))

/-- **One layer, several inputs.** If the input Gram matrix has a √n CLT around a nondegenerate K,
    the Gram fluctuation and finitely many statistics of the next preactivations converge jointly. -/
theorem gaussian_gram_step_joint_clt {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)] {k : ℕ}
    (d : ℕ → ℕ) (a : ∀ n, Ω n → Fin k → Fin (d n) → ℝ) (ha : ∀ n, Measurable (a n))
    {K : Matrix (Fin k) (Fin k) ℝ} (hK : K.PosDef)
    {V : Matrix (Fin k × Fin k) (Fin k × Fin k) ℝ} (hV : V.PosSemidef)
    (hQclt : TendstoInDistribution
      (fun (n : ℕ) ω => (WithLp.toLp 2 fun ab => Real.sqrt n * (gram (d n) (a n ω) ab.1 ab.2 - K ab.1 ab.2) :
        EuclideanSpace ℝ (Fin k × Fin k)))
      atTop id μ (multivariateGaussian 0 V))
    {σ : ℝ} (hσ : σ ≠ 0) {T : Type*} [Fintype T] [DecidableEq T]
    {ψ : T → (Fin k → ℝ) → ℝ} (hψc : ∀ t, Continuous (ψ t)) {C : ℝ} {p : ℕ}
    (hψ : ∀ t u, |ψ t u| ≤ C * (1 + ‖u‖ ^ p)) :
    TendstoInDistribution
      (fun n (ω : Ω n × (Fin n → Fin (d n) → ℝ)) => gramStepStatistic σ ψ K (d n) n (a n ω.1) ω.2)
      atTop id (fun n => (μ n).prod (weightLaw n (d n)))
      (multivariateGaussian 0 (gramStepCovariance V (gramTestCov σ ψ K) (gramSlope σ ψ K))) := by
  sorry

end TensorEngine.CLT
