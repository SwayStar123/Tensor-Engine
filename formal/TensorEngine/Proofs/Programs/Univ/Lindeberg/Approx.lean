/- Lindeberg replacement (task 41), step 7: smooth compactly supported approximation of a pseudo-Lipschitz function.
   `exists_smooth_cutoff`: for ψ pseudo-Lipschitz (L, p) and δ ∈ (0, 1], R > 0 there is a C^∞ compactly supported g with
   |ψ u - g u| ≤ δ |L| 2^p (1 + ‖u‖)^p + (|ψ 0| + |L| + |L| 2^p) R⁻¹ (1 + ‖u‖)^(p+2). Mollification (Mathlib's
   `Continuous.exists_contDiff_dist_le_of_forall_mem_ball_dist_le`) followed by a smooth cutoff. -/
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Taylor
import TensorEngine.Proofs.Limits.Defs
import Mathlib.Analysis.Calculus.BumpFunction.SmoothApprox

open Metric

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {B : ℕ} {ψ : (Fin B → ℝ) → ℝ} {L : ℝ} {p : ℕ}

/-- Pseudo-Lipschitz bound for nearby points: ‖x - u‖ ≤ 1 gives |ψ x - ψ u| ≤ ‖x - u‖ |L| (2 + 2‖u‖)^p. -/
lemma pl_local_bound (hψ : PseudoLipschitz ψ L p) {x u : Fin B → ℝ} (h : ‖x - u‖ ≤ 1) :
    |ψ x - ψ u| ≤ ‖x - u‖ * (|L| * (2 + 2 * ‖u‖) ^ p) := by
  refine (hψ x u).trans ?_
  have hx : ‖x‖ ≤ ‖u‖ + 1 := by
    have := norm_le_norm_add_norm_sub' x u
    linarith
  have hb : (1 + ‖x‖ + ‖u‖) ^ p ≤ (2 + 2 * ‖u‖) ^ p :=
    pow_le_pow_left₀ (by positivity) (by linarith [norm_nonneg u]) p
  calc L * (1 + ‖x‖ + ‖u‖) ^ p * ‖x - u‖ ≤ |L| * (2 + 2 * ‖u‖) ^ p * ‖x - u‖ :=
        mul_le_mul_of_nonneg_right (mul_le_mul (le_abs_self L) hb (by positivity) (abs_nonneg L)) (norm_nonneg _)
    _ = ‖x - u‖ * (|L| * (2 + 2 * ‖u‖) ^ p) := by ring

lemma pl_continuous (hψ : PseudoLipschitz ψ L p) : Continuous ψ := by
  refine continuous_iff_continuousAt.2 fun u => Metric.continuousAt_iff.2 fun ε hε => ?_
  set M := |L| * (2 + 2 * ‖u‖) ^ p
  have hM : 0 ≤ M := by positivity
  refine ⟨min 1 (ε / (M + 1)), by positivity, fun x hx => ?_⟩
  rw [dist_eq_norm] at hx
  rw [Real.dist_eq]
  have h1 : ‖x - u‖ ≤ 1 := (hx.trans_le (min_le_left _ _)).le
  refine (pl_local_bound hψ h1).trans_lt ?_
  have h2 : ‖x - u‖ < ε / (M + 1) := hx.trans_le (min_le_right _ _)
  rw [lt_div_iff₀ (by positivity)] at h2
  nlinarith [norm_nonneg (x - u)]

/-- Growth of a pseudo-Lipschitz function: |ψ u| ≤ (|ψ 0| + |L|) (1 + ‖u‖)^(p+1). -/
lemma pl_growth (hψ : PseudoLipschitz ψ L p) (u : Fin B → ℝ) :
    |ψ u| ≤ (|ψ 0| + |L|) * (1 + ‖u‖) ^ (p + 1) := by
  have h := hψ u 0
  simp only [norm_zero, add_zero, sub_zero] at h
  have hu := norm_nonneg u
  have hb : 1 ≤ 1 + ‖u‖ := by linarith
  have h1 : L * (1 + ‖u‖) ^ p * ‖u‖ ≤ |L| * (1 + ‖u‖) ^ (p + 1) := by
    calc L * (1 + ‖u‖) ^ p * ‖u‖ ≤ |L| * (1 + ‖u‖) ^ p * (1 + ‖u‖) := by
          gcongr
          · exact le_abs_self L
          · linarith
      _ = |L| * (1 + ‖u‖) ^ (p + 1) := by ring
  have h2 : |ψ 0| ≤ |ψ 0| * (1 + ‖u‖) ^ (p + 1) := le_mul_of_one_le_right (abs_nonneg _) (one_le_pow₀ hb)
  have := abs_sub_abs_le_abs_sub (ψ u) (ψ 0)
  nlinarith

lemma exists_smooth_cutoff (hψ : PseudoLipschitz ψ L p) {δ R : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) (hR : 0 < R) :
    ∃ g : (Fin B → ℝ) → ℝ, ContDiff ℝ 3 g ∧ HasCompactSupport g ∧ ∀ u,
      |ψ u - g u| ≤ δ * (|L| * 2 ^ p) * (1 + ‖u‖) ^ p
        + (|ψ 0| + |L| + |L| * 2 ^ p) / R * (1 + ‖u‖) ^ (p + 2) := by
  obtain ⟨f, hf, hdist⟩ := (pl_continuous hψ).exists_contDiff_dist_le_of_forall_mem_ball_dist_le hδ
  have hfψ : ∀ u, |f u - ψ u| ≤ δ * (|L| * (2 + 2 * ‖u‖) ^ p) := fun u => by
    have := hdist u (δ * (|L| * (2 + 2 * ‖u‖) ^ p)) fun x hx => by
      rw [Real.dist_eq]
      rw [mem_ball, dist_eq_norm] at hx
      exact (pl_local_bound hψ (hx.le.trans hδ1)).trans (mul_le_mul_of_nonneg_right hx.le (by positivity))
    simpa [Real.dist_eq] using this
  set χ : ContDiffBump (0 : Fin B → ℝ) := ⟨R, 2 * R, hR, by linarith⟩
  refine ⟨fun u => χ u * f u, (χ.contDiff).mul (hf.of_le (by exact_mod_cast le_top)),
    χ.hasCompactSupport.mul_right, fun u => ?_⟩
  have hχ : 1 - χ u ≤ ‖u‖ / R := by
    by_cases h : ‖u‖ ≤ R
    · rw [χ.one_of_mem_closedBall (by simpa using h)]
      simp only [sub_self]
      positivity
    · calc 1 - χ u ≤ 1 := by linarith [χ.nonneg' u]
        _ ≤ ‖u‖ / R := (one_le_div hR).2 (not_le.1 h).le
  have hχ0 : 0 ≤ 1 - χ u := by linarith [χ.le_one (x := u)]
  set t := ‖u‖ with ht
  have ht0 : 0 ≤ t := norm_nonneg u
  have hp2 : (2 + 2 * t) ^ p = 2 ^ p * (1 + t) ^ p := by
    rw [← mul_pow]
    ring_nf
  have hW : (1 + t) ^ p ≤ (1 + t) ^ (p + 1) := pow_le_pow_right₀ (by linarith) (by omega)
  have he1 : |f u - ψ u| ≤ δ * (|L| * 2 ^ p) * (1 + t) ^ p := by
    refine (hfψ u).trans (le_of_eq ?_)
    rw [hp2]
    ring
  have hf1 : |f u| ≤ (|ψ 0| + |L| + |L| * 2 ^ p) * (1 + t) ^ (p + 1) := by
    have h1 : |f u - ψ u| ≤ |L| * 2 ^ p * (1 + t) ^ p := by
      refine (he1.trans ?_)
      have : 0 ≤ |L| * 2 ^ p * (1 + t) ^ p := by positivity
      nlinarith
    have h2 := pl_growth hψ u
    have h3 : |L| * 2 ^ p * (1 + t) ^ p ≤ |L| * 2 ^ p * (1 + t) ^ (p + 1) := by gcongr
    have := abs_sub_abs_le_abs_sub (f u) (ψ u)
    nlinarith [abs_nonneg (ψ 0), abs_nonneg L]
  have hsplit : ψ u - χ u * f u = (ψ u - f u) + (1 - χ u) * f u := by ring
  rw [hsplit]
  refine (abs_add_le _ _).trans ?_
  rw [abs_sub_comm, abs_mul, abs_of_nonneg hχ0]
  have hA : 0 ≤ |ψ 0| + |L| + |L| * 2 ^ p := by positivity
  calc |f u - ψ u| + (1 - χ u) * |f u|
      ≤ δ * (|L| * 2 ^ p) * (1 + t) ^ p
        + (t / R) * ((|ψ 0| + |L| + |L| * 2 ^ p) * (1 + t) ^ (p + 1)) := by
        gcongr
    _ ≤ _ := by
        refine add_le_add le_rfl ?_
        have : t * (1 + t) ^ (p + 1) ≤ (1 + t) ^ (p + 2) := by
          calc t * (1 + t) ^ (p + 1) ≤ (1 + t) * (1 + t) ^ (p + 1) := by
                gcongr
                linarith
            _ = (1 + t) ^ (p + 2) := by ring
        calc t / R * ((|ψ 0| + |L| + |L| * 2 ^ p) * (1 + t) ^ (p + 1))
            = (|ψ 0| + |L| + |L| * 2 ^ p) / R * (t * (1 + t) ^ (p + 1)) := by ring
          _ ≤ (|ψ 0| + |L| + |L| * 2 ^ p) / R * (1 + t) ^ (p + 2) := by gcongr

end TensorEngine.Programs.Univ
