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
  obtain ⟨R₀, hR⟩ := hρ.isCompact.isBounded.subset_closedBall (0 : Fin k → ℝ)
  set R := max R₀ 0 with hRdef
  have hR0 : 0 ≤ R := le_max_right _ _
  have hsub : ∀ t, ρ t ≠ 0 → ‖t‖ ≤ R := fun t ht => by
    have := hR (subset_tsupport _ (Function.mem_support.2 ht))
    rw [mem_closedBall, dist_zero_right] at this
    exact this.trans (le_max_left _ _)
  have hint : Integrable (fun t => ‖ρ t‖) volume := (hρc.integrable_of_hasCompactSupport hρ).norm
  refine ⟨‖L‖ * A * (1 + R) ^ p * ∫ t, ‖ρ t‖, fun u => ?_⟩
  rw [convolution_def]
  have hb : ∀ t, ‖L (ρ t) (g (u - t))‖ ≤ (‖L‖ * A * (1 + R) ^ p * (1 + ‖u‖) ^ p) * ‖ρ t‖ := fun t => by
    by_cases ht : ρ t = 0
    · simp [ht]
    have h1 : ‖L (ρ t) (g (u - t))‖ ≤ ‖L‖ * ‖ρ t‖ * |g (u - t)| := by
      calc ‖L (ρ t) (g (u - t))‖ ≤ ‖L (ρ t)‖ * ‖g (u - t)‖ := (L (ρ t)).le_opNorm _
        _ ≤ (‖L‖ * ‖ρ t‖) * |g (u - t)| := by
          rw [← Real.norm_eq_abs]
          gcongr
          exact L.le_opNorm _
    have h2 : |g (u - t)| ≤ A * (1 + R) ^ p * (1 + ‖u‖) ^ p := by
      refine (hg _).trans ?_
      rw [mul_assoc, ← mul_pow]
      gcongr
      have := norm_sub_le u t
      have := hsub t ht
      nlinarith [norm_nonneg u]
    calc ‖L (ρ t) (g (u - t))‖ ≤ ‖L‖ * ‖ρ t‖ * (A * (1 + R) ^ p * (1 + ‖u‖) ^ p) :=
          h1.trans (by gcongr)
      _ = _ := by ring
  refine (norm_integral_le_of_norm_le (hint.const_mul _) (Filter.Eventually.of_forall hb)).trans (le_of_eq ?_)
  rw [integral_const_mul]
  ring

end TensorEngine.Programs.Univ
