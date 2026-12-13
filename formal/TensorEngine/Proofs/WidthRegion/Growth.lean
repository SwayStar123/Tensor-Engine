import TensorEngine.Proofs.WidthRegion.Continuity
import TensorEngine.Proofs.Limits.GaussianRows

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.WidthRegion

/-- κ_q = E (1 + |G|)^q for a standard normal G. -/
def kap (q : ℕ) : ℝ := ∫ t, (1 + |t|) ^ q ∂gaussianReal 0 1

lemma kap_nonneg (q : ℕ) : 0 ≤ kap q := integral_nonneg fun t => by positivity

/-- N(m, σ2) is the image of N(0, 1) under t ↦ m + √σ2 t. -/
lemma gaussianReal_eq_map_affine (m : ℝ) (σ2 : ℝ≥0) :
    gaussianReal m σ2 = (gaussianReal 0 1).map (fun t => m + (NNReal.sqrt σ2 : ℝ) * t) := by
  have h := Limits.gaussianReal_eq_map_sqrt σ2
  have h2 : (gaussianReal 0 σ2).map (fun x => m + x) = gaussianReal m σ2 := by
    rw [gaussianReal_map_const_add, zero_add]
  rw [← h2, h, Measure.map_map (by fun_prop) (by fun_prop)]
  rfl

lemma psi_eq (v : ℝ → ℝ) (m : ℝ) (σ2 : ℝ≥0) (hv : Measurable v) :
    Psi v m σ2 = ∫ t, v (m + (NNReal.sqrt σ2 : ℝ) * t) ∂gaussianReal 0 1 := by
  unfold Psi
  rw [gaussianReal_eq_map_affine, integral_map (by fun_prop) hv.aestronglyMeasurable]

lemma poly_pointwise {v : ℝ → ℝ} {C : ℝ} {p : ℕ} (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) (hC : 0 ≤ C)
    (m σ t : ℝ) (hσ : 0 ≤ σ) :
    |v (m + σ * t)| ≤ 2 * C * (1 + |m| + σ) ^ p * (1 + |t|) ^ p := by
  have h1 : 1 + |m + σ * t| ^ p ≤ 2 * (1 + |m + σ * t|) ^ p := by
    have h1' : 1 ≤ (1 + |m + σ * t|) ^ p := one_le_pow₀ (by linarith [abs_nonneg (m + σ * t)])
    have h2' : |m + σ * t| ^ p ≤ (1 + |m + σ * t|) ^ p :=
      pow_le_pow_left₀ (abs_nonneg _) (by linarith) p
    linarith
  have h2 : 1 + |m + σ * t| ≤ (1 + |m| + σ) * (1 + |t|) := by
    have : |m + σ * t| ≤ |m| + σ * |t| := by
      calc |m + σ * t| ≤ |m| + |σ * t| := abs_add_le _ _
        _ = |m| + σ * |t| := by rw [abs_mul, abs_of_nonneg hσ]
    nlinarith [abs_nonneg t, abs_nonneg m]
  calc |v (m + σ * t)| ≤ C * (1 + |m + σ * t| ^ p) := hv _
    _ ≤ C * (2 * (1 + |m + σ * t|) ^ p) := mul_le_mul_of_nonneg_left h1 hC
    _ ≤ C * (2 * ((1 + |m| + σ) * (1 + |t|)) ^ p) := by
        gcongr
    _ = 2 * C * (1 + |m| + σ) ^ p * (1 + |t|) ^ p := by
        rw [mul_pow]
        ring

/-- The q-th absolute moment of v under N(m, σ²) is polynomially bounded in 1 + |m| + σ. -/
lemma poly_moment_bound {v : ℝ → ℝ} (hvm : Measurable v) {C : ℝ} {p : ℕ}
    (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) (hC : 0 ≤ C) (q : ℕ) (m σ : ℝ) (hσ : 0 ≤ σ) :
    Integrable (fun t => |v (m + σ * t)| ^ q) (gaussianReal 0 1) ∧
    ∫ t, |v (m + σ * t)| ^ q ∂gaussianReal 0 1 ≤ (2 * C) ^ q * (1 + |m| + σ) ^ (p * q) * kap (p * q) := by
  have hpt (t : ℝ) : |v (m + σ * t)| ^ q ≤ (2 * C) ^ q * (1 + |m| + σ) ^ (p * q) * (1 + |t|) ^ (p * q) := by
    calc |v (m + σ * t)| ^ q ≤ (2 * C * (1 + |m| + σ) ^ p * (1 + |t|) ^ p) ^ q :=
          pow_le_pow_left₀ (abs_nonneg _) (poly_pointwise hv hC m σ t hσ) q
      _ = _ := by
          rw [mul_pow, mul_pow, mul_pow, ← pow_mul, ← pow_mul]
  have hint : Integrable (fun t : ℝ => (2 * C) ^ q * (1 + |m| + σ) ^ (p * q) * (1 + |t|) ^ (p * q))
      (gaussianReal 0 1) := (Limits.integrable_one_add_abs_pow (p * q) 1).const_mul _
  have hmeas : Measurable (fun t : ℝ => |v (m + σ * t)| ^ q) := by
    have : Measurable fun t : ℝ => v (m + σ * t) :=
      hvm.comp (measurable_const.add (measurable_const.mul measurable_id))
    exact (continuous_abs.measurable.comp this).pow_const q
  refine ⟨Integrable.mono' hint hmeas.aestronglyMeasurable (Filter.Eventually.of_forall fun t => ?_), ?_⟩
  · rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    exact hpt t
  · calc ∫ t, |v (m + σ * t)| ^ q ∂gaussianReal 0 1
        ≤ ∫ t, (2 * C) ^ q * (1 + |m| + σ) ^ (p * q) * (1 + |t|) ^ (p * q) ∂gaussianReal 0 1 :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun t => by positivity) hint
            (Filter.Eventually.of_forall hpt)
      _ = _ := by
          rw [integral_const_mul]
          rfl

end TensorEngine.WidthRegion
