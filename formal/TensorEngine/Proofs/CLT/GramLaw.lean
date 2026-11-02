/- A Gaussian layer over several inputs: given its inputs, the rows of preactivations are iid N(0, σ² G),
   G the input Gram matrix, represented exactly as √(σ² G) times fresh standard rows. -/
import TensorEngine.Proofs.CLT.LayeredLaw
import TensorEngine.Proofs.CLT.GaussianCovDerivative
import TensorEngine.Proofs.CLT.IidVector

open MeasureTheory ProbabilityTheory Matrix Filter Topology
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.CLT

open Limits Programs

/-- The empirical Gram matrix (1/d) Σ_j a_aj a_bj of k vectors of length d. -/
def gram {k : ℕ} (d : ℕ) (a : Fin k → Fin d → ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  Matrix.of fun i j => (∑ m, a i m * a j m) / d

lemma gram_posSemidef {k : ℕ} (d : ℕ) (a : Fin k → Fin d → ℝ) : (gram d a).PosSemidef := by
  sorry

lemma measurable_gram_comp {Ω : Type*} [MeasurableSpace Ω] {k d : ℕ} {a : Ω → Fin k → Fin d → ℝ}
    (ha : Measurable a) : Measurable (fun ω => gram d (a ω)) := by
  sorry

/-- The actual layer over k inputs and the inputs' Gram matrix equal, jointly, fresh standard rows
    multiplied by √(σ² Gram). No width limit, rank, or positivity is assumed. -/
theorem gram_layer_joint_law {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {n d k : ℕ} (a : Ω → Fin k → Fin d → ℝ) (ha : Measurable a) (σ : ℝ) :
    (μ.prod (weightLaw n d)).map (fun p =>
      (gram d (a p.1), fun i b => Ops.linear (σ / Real.sqrt d) p.2 (a p.1 b) i)) =
      (μ.prod (Measure.pi fun _ : Fin n => stdPi k)).map (fun p =>
        (gram d (a p.1), fun i => CFC.sqrt (σ ^ 2 • gram d (a p.1)) *ᵥ p.2 i)) := by
  sorry

lemma measurable_sqrt_mulVec {k : ℕ} :
    Measurable (fun p : Matrix (Fin k) (Fin k) ℝ × (Fin k → ℝ) => CFC.sqrt p.1 *ᵥ p.2) := by
  sorry

/-- Standard rows through √S have law N(0, S). -/
lemma integral_sqrt_stdPi {k : ℕ} {S : Matrix (Fin k) (Fin k) ℝ} (hS : S.PosSemidef)
    (ψ : (Fin k → ℝ) → ℝ) (hψ : Measurable ψ) :
    ∫ z, ψ (CFC.sqrt S *ᵥ z) ∂stdPi k = gaussMean ψ S := by
  sorry

lemma testCov_sqrt_stdPi {k : ℕ} {T : Type*} {S : Matrix (Fin k) (Fin k) ℝ} (hS : S.PosSemidef)
    {ψ : T → (Fin k → ℝ) → ℝ} (hψ : ∀ t, Measurable (ψ t)) :
    testCov (stdPi k) (fun t z => ψ t (CFC.sqrt S *ᵥ z)) =
      testCov (multivariateGaussian 0 S) (fun t y => ψ t y.ofLp) := by
  sorry

lemma memLp_sqrt_stdPi {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} (hψm : Measurable ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ u, |ψ u| ≤ C * (1 + ‖u‖ ^ p)) (S : Matrix (Fin k) (Fin k) ℝ) :
    MemLp (fun z => ψ (CFC.sqrt S *ᵥ z)) 2 (stdPi k) := by
  sorry

/-- The square-root representation is L²-continuous in the covariance over positive semidefinite
    matrices (singular ones included). -/
theorem continuousWithinAt_sqrt_L2 {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} (hψc : Continuous ψ) {C : ℝ} {p : ℕ}
    (hψ : ∀ u, |ψ u| ≤ C * (1 + ‖u‖ ^ p)) (S₀ : Matrix (Fin k) (Fin k) ℝ) :
    ContinuousWithinAt (fun S => ∫ z, (ψ (CFC.sqrt S *ᵥ z) - ψ (CFC.sqrt S₀ *ᵥ z)) ^ 2 ∂stdPi k)
      {S | S.PosSemidef} S₀ := by
  sorry

end TensorEngine.CLT
