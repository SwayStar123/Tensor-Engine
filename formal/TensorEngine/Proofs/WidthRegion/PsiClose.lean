import TensorEngine.Proofs.WidthRegion.Growth

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.WidthRegion

section
variable {v : ℝ → ℝ} {C : ℝ} {p : ℕ}

lemma memLp_two_poly (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) (hC : 0 ≤ C)
    (m : ℝ) (σ2 : ℝ≥0) : MemLp v 2 (gaussianReal m σ2) := by
  rw [gaussianReal_eq_map_affine m σ2]
  have hf : Measurable fun t : ℝ => m + (NNReal.sqrt σ2 : ℝ) * t := by fun_prop
  rw [memLp_map_measure_iff hvm.aestronglyMeasurable hf.aemeasurable]
  have hmeas : Measurable (v ∘ fun t : ℝ => m + (NNReal.sqrt σ2 : ℝ) * t) := hvm.comp hf
  refine (memLp_two_iff_integrable_sq hmeas.aestronglyMeasurable).2 ?_
  have := (poly_moment_bound hvm hv hC 2 m (NNReal.sqrt σ2) (NNReal.coe_nonneg _)).1
  simpa [Function.comp_def, sq_abs] using this

lemma integral_sq_le (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) (hC : 0 ≤ C)
    (m : ℝ) (σ2 : ℝ≥0) :
    ∫ x, v x ^ 2 ∂gaussianReal m σ2 ≤
      (2 * C) ^ 2 * (1 + |m| + (NNReal.sqrt σ2 : ℝ)) ^ (p * 2) * kap (p * 2) := by
  rw [gaussianReal_eq_map_affine m σ2, integral_map (by fun_prop) (hvm.pow_const 2).aestronglyMeasurable]
  have := (poly_moment_bound hvm hv hC 2 m (NNReal.sqrt σ2) (NNReal.coe_nonneg _)).2
  simpa [sq_abs] using this


/-- The envelope of the second moment, increasing in the variance. -/
def secEnv (C : ℝ) (p : ℕ) (m : ℝ) (σ2 : ℝ≥0) : ℝ :=
  (2 * C) ^ 2 * (1 + |m| + (NNReal.sqrt σ2 : ℝ)) ^ (p * 2) * kap (p * 2)

lemma secEnv_nonneg (C : ℝ) (p : ℕ) (m : ℝ) (σ2 : ℝ≥0) : 0 ≤ secEnv C p m σ2 := by
  unfold secEnv
  have := kap_nonneg (p * 2)
  positivity

lemma secEnv_mono (C : ℝ) (p : ℕ) (m : ℝ) {σ2 σ2' : ℝ≥0} (h : σ2 ≤ σ2') :
    secEnv C p m σ2 ≤ secEnv C p m σ2' := by
  unfold secEnv
  have hs : (NNReal.sqrt σ2 : ℝ) ≤ NNReal.sqrt σ2' := NNReal.coe_le_coe.2 (NNReal.sqrt_le_sqrt.2 h)
  have := kap_nonneg (p * 2)
  gcongr

/-- Gaussian averages of a polynomially bounded Borel function are close when the mean and
    variance are close (relative to the variance). -/
lemma psi_close (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) (hC : 0 ≤ C)
    (M M' : ℝ) {V V' : ℝ≥0} (hV : V ≠ 0) (hV' : V' ≠ 0) :
    |Psi v M V - Psi v M' V'| ≤
      √(secEnv C p M' (max V V')) *
        (√(Real.exp ((M - M') ^ 2 / V) - 1) + √(3 / 2) * (((max V V' : ℝ≥0) : ℝ) / (min V V' : ℝ≥0) - 1)) := by
  have hmax : max V V' ≠ 0 := fun h0 => hV (le_antisymm (h0 ▸ le_max_left _ _) bot_le)
  have hmin : min V V' ≠ 0 := by
    intro h0
    rcases min_choice V V' with h | h <;> rw [h] at h0
    · exact hV h0
    · exact hV' h0
  have h1 := psi_mean_shift (m := M') (δ := M - M') hV (memLp_two_poly hvm hv hC M' V)
  rw [add_sub_cancel] at h1
  have hs1 : ∫ x, v x ^ 2 ∂gaussianReal M' V ≤ secEnv C p M' (max V V') :=
    (integral_sq_le hvm hv hC M' V).trans (secEnv_mono C p M' (le_max_left _ _))
  have hs2 : ∫ x, v x ^ 2 ∂gaussianReal M' (max V V') ≤ secEnv C p M' (max V V') :=
    integral_sq_le hvm hv hC M' (max V V')
  have h2 : |Psi v M' V - Psi v M' V'| ≤
      √(∫ x, v x ^ 2 ∂gaussianReal M' (max V V')) *
        (√(3 / 2) * (((max V V' : ℝ≥0) : ℝ) / (min V V' : ℝ≥0) - 1)) := by
    rcases le_total V V' with h | h
    · rw [max_eq_right h, min_eq_left h] at *
      have := psi_scale (v := v) (m := M') hV h (memLp_two_poly hvm hv hC M' V')
      rwa [abs_sub_comm] at this
    · rw [max_eq_left h, min_eq_right h] at *
      exact psi_scale (v := v) (m := M') hV' h (memLp_two_poly hvm hv hC M' V)
  calc |Psi v M V - Psi v M' V'| = |(Psi v M V - Psi v M' V) + (Psi v M' V - Psi v M' V')| := by ring_nf
    _ ≤ |Psi v M V - Psi v M' V| + |Psi v M' V - Psi v M' V'| := abs_add_le _ _
    _ ≤ √(secEnv C p M' (max V V')) * √(Real.exp ((M - M') ^ 2 / V) - 1) +
        √(secEnv C p M' (max V V')) * (√(3 / 2) * (((max V V' : ℝ≥0) : ℝ) / (min V V' : ℝ≥0) - 1)) :=
        add_le_add (h1.trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hs1) (Real.sqrt_nonneg _)))
          (h2.trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hs2) (by
            have : 0 ≤ (((max V V' : ℝ≥0) : ℝ) / (min V V' : ℝ≥0) - 1) := by
              have hpos : (0 : ℝ) < (min V V' : ℝ≥0) := NNReal.coe_pos.2 (pos_iff_ne_zero.2 hmin)
              rw [sub_nonneg, le_div_iff₀ hpos, one_mul]
              exact NNReal.coe_le_coe.2 (min_le_max)
            positivity)))
    _ = _ := by ring

end

end TensorEngine.WidthRegion
