import Mathlib.Analysis.InnerProductSpace.Projection.Minimal
import TensorEngine.Proofs.VardimReal.UniformNet

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

variable {C : Type} (S : Spec C) (n : C → ℕ)

/-- Raw weights whose normalized blocks lie in the spectral ball, in the product Frobenius metric. -/
def spectralSeedBall (R : ℝ) : Set (EuclideanSpace ℝ (WIdx S n)) :=
  {x | WithLp.ofLp x ∈ operatorEvent S n (Kstar R ((S.M : ℝ) + 1))}

/-- Frobenius projection onto all the normalized block constraints of P72 Lemma 9. -/
def spectralProjection (R : ℝ) (x : EuclideanSpace ℝ (WIdx S n)) : EuclideanSpace ℝ (WIdx S n) :=
  Classical.epsilon fun y => y ∈ spectralSeedBall S n R ∧
    ‖x - y‖ = ⨅ z : spectralSeedBall S n R, ‖x - z.val‖

/-- Each block constraint is closed and convex and contains the zero matrix. -/
theorem spectralSeedBall_geometry (R : ℝ) :
    (spectralSeedBall S n R).Nonempty ∧ IsClosed (spectralSeedBall S n R) ∧
      Convex ℝ (spectralSeedBall S n R) := by
  sorry

/-- The nearest-point selector attains the Frobenius distance to the spectral ball. -/
theorem spectralProjection_minimizes (R : ℝ) (x : EuclideanSpace ℝ (WIdx S n)) :
    spectralProjection S n R x ∈ spectralSeedBall S n R ∧
      ‖x - spectralProjection S n R x‖ = ⨅ z : spectralSeedBall S n R, ‖x - z.val‖ := by
  obtain ⟨hne, hclosed, hconv⟩ := spectralSeedBall_geometry S n R
  exact Classical.epsilon_spec (exists_norm_eq_iInf_of_complete_convex hne hclosed.isComplete hconv x)

/-- P72 Lemma 9 uses the same nonexpansive projection for every use of a raw matrix. -/
theorem spectralProjection_retraction (R : ℝ) :
    LipschitzWith 1 (spectralProjection S n R) ∧
      Set.EqOn (spectralProjection S n R) id (spectralSeedBall S n R) := by
  sorry

end TensorEngine.VardimRate
