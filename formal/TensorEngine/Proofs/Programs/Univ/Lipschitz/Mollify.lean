/- Universality for Lipschitz nonlinearities (task 41, a2), step 1: mollification. `exists_polySmooth_close`: a Lipschitz
   function of k variables is within δ, uniformly on ℝ^k, of a PolySmooth function (convolution with a normalised smooth
   bump of radius δ / (|L| + 1)). Every iterated derivative of the convolution of a compactly supported C^∞ kernel with
   a function of polynomial growth is polynomially bounded (`convolution_iteratedFDeriv_le`, by induction on the order
   with the kernel `fderiv ρ`). -/
import Mathlib.Analysis.Calculus.BumpFunction.Convolution
import Mathlib.Analysis.Calculus.ContDiff.Convolution
import TensorEngine.Proofs.Programs.Univ.Apriori.PolyOps

open MeasureTheory Metric
open scoped ContDiff Convolution

noncomputable section

namespace TensorEngine.Programs.Univ

variable {k : ℕ}

/-- The convolution of a compactly supported kernel with a polynomially bounded continuous g is polynomially bounded. -/
private lemma convolution_norm_le {V W : Type} [NormedAddCommGroup V] [NormedSpace ℝ V] [NormedAddCommGroup W]
    [NormedSpace ℝ W] [CompleteSpace W] (L : V →L[ℝ] ℝ →L[ℝ] W) {ρ : (Fin k → ℝ) → V} (hρc : Continuous ρ)
    (hρ : HasCompactSupport ρ) {g : (Fin k → ℝ) → ℝ} {A : ℝ} {p : ℕ} (hA : 0 ≤ A)
    (hg : ∀ y, |g y| ≤ A * (1 + ‖y‖) ^ p) :
    ∃ C : ℝ, ∀ u, ‖(ρ ⋆[L, volume] g) u‖ ≤ C * (1 + ‖u‖) ^ p := by
  obtain ⟨R, hR⟩ := hρ.isCompact.isBounded.subset_closedBall 0
  have hR0 : 0 ≤ R := by
    sorry
  refine ⟨‖L‖ * A * (1 + R) ^ p * ∫ t, ‖ρ t‖, fun u => ?_⟩
  sorry

end TensorEngine.Programs.Univ
