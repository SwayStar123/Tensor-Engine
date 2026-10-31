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

/-- Every iterated derivative of `ρ ⋆ g` is polynomially bounded: the derivative is the convolution with `fderiv ρ`. -/
private lemma convolution_iteratedFDeriv_le {g : (Fin k → ℝ) → ℝ} (hgc : Continuous g) {A : ℝ} {p : ℕ}
    (hA : 0 ≤ A) (hg : ∀ y, |g y| ≤ A * (1 + ‖y‖) ^ p) (m : ℕ) :
    ∀ {V W : Type} [NormedAddCommGroup V] [NormedSpace ℝ V] [NormedAddCommGroup W] [NormedSpace ℝ W]
      [CompleteSpace W] (L : V →L[ℝ] ℝ →L[ℝ] W) (ρ : (Fin k → ℝ) → V), ContDiff ℝ ∞ ρ → HasCompactSupport ρ →
      ∃ C : ℝ, ∀ u, ‖iteratedFDeriv ℝ m (ρ ⋆[L, volume] g) u‖ ≤ C * (1 + ‖u‖) ^ p := by
  induction m with
  | zero =>
    intro V W _ _ _ _ _ L ρ hρ hc
    obtain ⟨C, hC⟩ := convolution_norm_le L hρ.continuous hc hA hg
    exact ⟨C, fun u => by simpa using hC u⟩
  | succ m ih =>
    intro V W _ _ _ _ _ L ρ hρ hc
    have hderiv : fderiv ℝ (ρ ⋆[L, volume] g) = fderiv ℝ ρ ⋆[L.precompL (Fin k → ℝ), volume] g := by
      funext x
      exact (hc.hasFDerivAt_convolution_left L (hρ.of_le (by exact_mod_cast le_top)) hgc.locallyIntegrable x).fderiv
    obtain ⟨C, hC⟩ := ih (L.precompL (Fin k → ℝ)) (fderiv ℝ ρ) (hρ.fderiv_right le_rfl) (hc.fderiv (𝕜 := ℝ))
    refine ⟨C, fun u => ?_⟩
    rw [← norm_iteratedFDeriv_fderiv, hderiv]
    exact hC u

/-- **Mollification.** A Lipschitz function is uniformly within δ of a PolySmooth function. -/
theorem exists_polySmooth_close {f : (Fin k → ℝ) → ℝ} {L : ℝ} (hf : ∀ u v, |f u - f v| ≤ L * ‖u - v‖)
    {δ : ℝ} (hδ : 0 < δ) : ∃ g : (Fin k → ℝ) → ℝ, PolySmooth g ∧ ∀ u, |f u - g u| ≤ δ := by
  have hr : 0 < δ / (|L| + 1) := by positivity
  set χ : ContDiffBump (0 : Fin k → ℝ) := ⟨δ / (|L| + 1) / 2, δ / (|L| + 1), by positivity, by linarith⟩
  have hfc : Continuous f := by
    refine continuous_iff_continuousAt.2 fun u => Metric.continuousAt_iff.2 fun ε hε => ?_
    refine ⟨ε / (|L| + 1), by positivity, fun x hx => ?_⟩
    rw [dist_eq_norm] at hx
    rw [Real.dist_eq]
    calc |f x - f u| ≤ L * ‖x - u‖ := hf x u
      _ ≤ |L| * ‖x - u‖ := by gcongr; exact le_abs_self L
      _ < ε := by
        rw [lt_div_iff₀ (by positivity)] at hx
        nlinarith [abs_nonneg L, norm_nonneg (x - u)]
  have hgrow : ∀ y, |f y| ≤ (|f 0| + |L|) * (1 + ‖y‖) ^ 1 := fun y => by
    have h := hf y 0
    rw [sub_zero] at h
    have : |f y| ≤ |f 0| + |L| * ‖y‖ := by
      calc |f y| = |f 0 + (f y - f 0)| := by ring_nf
        _ ≤ |f 0| + |f y - f 0| := abs_add_le _ _
        _ ≤ |f 0| + |L| * ‖y‖ := by
          gcongr
          exact h.trans (by gcongr; exact le_abs_self L)
    nlinarith [norm_nonneg y, abs_nonneg (f 0), abs_nonneg L]
  have hρ : ContDiff ℝ ∞ (χ.normed volume) := χ.contDiff_normed
  have hρc : HasCompactSupport (χ.normed volume) := χ.hasCompactSupport_normed
  refine ⟨(χ.normed volume ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] f), ⟨hρc.contDiff_convolution_left _ hρ hfc.locallyIntegrable,
    fun r => ?_⟩, fun u => ?_⟩
  · obtain ⟨C, hC⟩ := convolution_iteratedFDeriv_le hfc (A := |f 0| + |L|) (by positivity) hgrow r
      (ContinuousLinearMap.lsmul ℝ ℝ) _ hρ hρc
    exact ⟨C, 1, hC⟩
  · have h := χ.dist_normed_convolution_le (μ := volume) (x₀ := u) (ε := |L| * (δ / (|L| + 1)))
      hfc.aestronglyMeasurable fun x hx => by
        rw [mem_ball, dist_eq_norm] at hx
        rw [Real.dist_eq]
        refine (hf x u).trans ?_
        calc L * ‖x - u‖ ≤ |L| * ‖x - u‖ := by gcongr; exact le_abs_self L
          _ ≤ |L| * (δ / (|L| + 1)) := by gcongr
    rw [dist_comm, Real.dist_eq] at h
    refine h.trans ?_
    rw [← mul_div_assoc, div_le_iff₀ (by positivity)]
    nlinarith [abs_nonneg L]

end TensorEngine.Programs.Univ
