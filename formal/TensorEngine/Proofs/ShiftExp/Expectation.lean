/- Expectation of the pointwise SGD shift inequality under the product Gaussian law. -/
import Mathlib.Analysis.Calculus.MeanValue
import TensorEngine.Proofs.Coefficients.SmoothShift
import TensorEngine.Proofs.ShiftExp.Gaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ShiftExp

variable {F F' : ℝ → ℝ} {S2 B c : ℝ}

private lemma derivative_nonneg (hL : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|) : 0 ≤ S2 := by
  have h := hL 0 1
  simpa only [sub_zero, zero_sub, abs_neg, abs_one, mul_one] using (abs_nonneg (F' 0 - F' 1)).trans h

private lemma shift_abs_le (hF : ∀ x, HasDerivAt F (F' x) x) (hB : ∀ x, |F' x| ≤ B)
    (hc : 0 ≤ c) (s u : ℝ) : |F (s - c * F' s * u) - F s| ≤ c * B ^ 2 * |u| := by
  have h := Convex.norm_image_sub_le_of_norm_deriv_le (f := F) (C := B) (s := Set.univ)
    (x := s) (y := s - c * F' s * u) (fun y _ => (hF y).differentiableAt)
    (fun y _ => by rw [(hF y).deriv]; simpa [Real.norm_eq_abs] using hB y) convex_univ
    (Set.mem_univ _) (Set.mem_univ _)
  rw [Real.norm_eq_abs, Real.norm_eq_abs] at h
  calc
    |F (s - c * F' s * u) - F s| ≤ B * |s - c * F' s * u - s| := h
    _ = c * B * |F' s| * |u| := by
      rw [show s - c * F' s * u - s = -(c * F' s * u) by ring, abs_neg,
        abs_mul, abs_mul, abs_of_nonneg hc]
      ring
    _ ≤ c * B ^ 2 * |u| := by
      have : 0 ≤ c * B := mul_nonneg hc (abs_nonneg (F' 0) |>.trans (hB 0))
      nlinarith [mul_le_mul_of_nonneg_left (hB s) this, abs_nonneg u]

/-- The shifted correlation and both Taylor terms are integrable on the product Gaussian law. -/
theorem integrable_sgd_shift_terms (hF : ∀ x, HasDerivAt F (F' x) x)
    (hF'm : Measurable F') (hB : ∀ x, |F' x| ≤ B)
    (hc : 0 ≤ c) (v τ : NNReal) :
    Integrable (fun z : ℝ × ℝ => -z.2 * (F (z.1 - c * F' z.1 * z.2) - F z.1))
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) ∧
    Integrable (fun z : ℝ × ℝ => c * F' z.1 ^ 2 * z.2 ^ 2)
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) ∧
    Integrable (fun z : ℝ × ℝ => S2 / 2 * c ^ 2 * F' z.1 ^ 2 * |z.2| ^ 3)
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
  have hB0 : 0 ≤ B := (abs_nonneg (F' 0)).trans (hB 0)
  have hFm : Measurable F := (continuous_iff_continuousAt.2 fun x => (hF x).continuousAt).measurable
  have hsq : Integrable (fun s => F' s ^ 2) (gaussianReal 0 v) :=
    (integrable_const (B ^ 2)).mono' (hF'm.pow_const 2).aestronglyMeasurable
      (ae_of_all _ fun s => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        have hp := mul_nonneg (sub_nonneg.mpr (hB s)) (add_nonneg hB0 (abs_nonneg (F' s)))
        nlinarith [sq_abs (F' s)])
  have hu2 := integrable_abs_pow_gaussianReal 2 (τ ^ 2)
  have hu3 := integrable_abs_pow_gaussianReal 3 (τ ^ 2)
  have hprod2 := hsq.mul_prod hu2
  have hprod3 := hsq.mul_prod hu3
  constructor
  · refine (integrable_const (c * B ^ 2)).mul_prod hu2 |>.mono' ?_ ?_
    · have harg : Measurable (fun z : ℝ × ℝ => z.1 - c * F' z.1 * z.2) :=
        measurable_fst.sub ((measurable_const.mul (hF'm.comp measurable_fst)).mul measurable_snd)
      have hm : AEStronglyMeasurable
          ((fun _ : ℝ × ℝ => (-1 : ℝ)) * Prod.snd *
            ((F ∘ fun z => z.1 - c * F' z.1 * z.2) - F ∘ Prod.fst))
          ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) :=
        (((measurable_const : Measurable (fun _ : ℝ × ℝ => (-1 : ℝ))).mul measurable_snd).mul
          ((hFm.comp harg).sub (hFm.comp measurable_fst))).aestronglyMeasurable
      exact hm.congr (ae_of_all _ fun z => by simp)
    · exact ae_of_all _ fun z => by
        rw [Real.norm_eq_abs, abs_mul, abs_neg]
        have := shift_abs_le hF hB hc z.1 z.2
        calc |z.2| * |F (z.1 - c * F' z.1 * z.2) - F z.1| ≤ |z.2| * (c * B ^ 2 * |z.2|) := mul_le_mul_of_nonneg_left this (abs_nonneg _)
          _ = |c * B ^ 2| * |z.2| ^ 2 := by rw [abs_of_nonneg (mul_nonneg hc (sq_nonneg B))]; ring
          _ = c * B ^ 2 * |z.2| ^ 2 := by rw [abs_of_nonneg (mul_nonneg hc (sq_nonneg B))]
  constructor
  · convert hprod2.const_mul c using 1 <;> ext z <;> simp only [sq_abs] <;> ring
  · convert hprod3.const_mul (S2 / 2 * c ^ 2) using 1 <;> ext <;> ring

/-- **E2.** The SGD Taylor lower bound integrated over independent centred Gaussians. -/
theorem sgd_shift_expectation (hF : ∀ x, HasDerivAt F (F' x) x)
    (hL : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|) (hF'm : Measurable F')
    (hB : ∀ x, |F' x| ≤ B)
    (hc : 0 ≤ c) (v τ : NNReal) (hτ : τ ≠ 0) :
    c * (τ : ℝ) ^ 2 * (∫ s, F' s ^ 2 ∂(gaussianReal 0 v)) *
        (1 - S2 * Real.sqrt (2 / Real.pi) * c * τ) ≤
      -(∫ z : ℝ × ℝ, z.2 * (F (z.1 - c * F' z.1 * z.2) - F z.1)
        ∂((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2)))) := by
  obtain ⟨hshift, hfirst, hrem⟩ := integrable_sgd_shift_terms (S2 := S2) hF hF'm hB hc v τ
  have hmono := integral_mono (hfirst.sub hrem) hshift fun z =>
    Coefficients.sgd_shift_lower hF hL z.1 z.2 c
  change (∫ z, c * F' z.1 ^ 2 * z.2 ^ 2 - S2 / 2 * c ^ 2 * F' z.1 ^ 2 * |z.2| ^ 3
      ∂((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2)))) ≤ _ at hmono
  rw [integral_sub hfirst hrem] at hmono
  rw [show (fun z : ℝ × ℝ => c * F' z.1 ^ 2 * z.2 ^ 2) =
        fun z => c * (F' z.1 ^ 2 * z.2 ^ 2) by funext z; ring,
    show (fun z : ℝ × ℝ => S2 / 2 * c ^ 2 * F' z.1 ^ 2 * |z.2| ^ 3) =
        fun z => (S2 / 2 * c ^ 2) * (F' z.1 ^ 2 * |z.2| ^ 3) by funext z; ring,
    integral_const_mul, integral_const_mul,
    integral_prod_mul (f := fun s => F' s ^ 2) (g := fun u => u ^ 2),
    integral_prod_mul (f := fun s => F' s ^ 2) (g := fun u => |u| ^ 3),
    integral_sq_gaussianReal_scale τ, integral_abs_cube_gaussianReal τ hτ] at hmono
  rw [← integral_neg]
  have hrhs : (∫ z : ℝ × ℝ, -(z.2 * (F (z.1 - c * F' z.1 * z.2) - F z.1))
      ∂((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2)))) =
      ∫ z : ℝ × ℝ, -z.2 * (F (z.1 - c * F' z.1 * z.2) - F z.1)
      ∂((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
    apply integral_congr_ae
    exact ae_of_all _ fun z => by ring
  rw [hrhs]
  convert hmono using 1 <;> ring

/-- The moment comparison used by the Adam expectation: a random variable bounded in
absolute value by `B` satisfies `E|X| ≥ E[X²] / B`. -/
theorem integral_abs_ge_sq_div (hF'm : Measurable F') (hB : ∀ x, |F' x| ≤ B)
    (hBpos : 0 < B) (v : NNReal) :
    (∫ s, F' s ^ 2 ∂(gaussianReal 0 v)) / B ≤
      ∫ s, |F' s| ∂(gaussianReal 0 v) := by
  have habs : Integrable (fun s => |F' s|) (gaussianReal 0 v) :=
    (integrable_const B).mono' hF'm.norm.aestronglyMeasurable
      (ae_of_all _ fun s => by
        rw [Real.norm_eq_abs, abs_abs]
        exact hB s)
  have hsq : Integrable (fun s => F' s ^ 2) (gaussianReal 0 v) :=
    (integrable_const (B ^ 2)).mono' (hF'm.pow_const 2).aestronglyMeasurable
      (ae_of_all _ fun s => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        nlinarith [sq_abs (F' s), abs_nonneg (F' s), hB s])
  rw [div_le_iff₀ hBpos, mul_comm, ← integral_const_mul]
  exact integral_mono hsq (habs.const_mul B) fun s => by
    nlinarith [sq_abs (F' s), abs_nonneg (F' s), hB s]

end TensorEngine.ShiftExp
