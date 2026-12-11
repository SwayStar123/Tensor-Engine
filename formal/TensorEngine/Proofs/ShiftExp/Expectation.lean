/- Expectation of the pointwise SGD shift inequality under the product Gaussian law. -/
import TensorEngine.Proofs.GaussMoments
import Mathlib.Analysis.Calculus.MeanValue
import TensorEngine.Proofs.Coefficients.SmoothShift
import TensorEngine.Proofs.ShiftExp.Gaussian
import TensorEngine.Proofs.UpdatesBasic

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
    (by rw [integral_sq_gaussianReal_zero, NNReal.coe_pow] : ∫ u, u ^ 2 ∂(gaussianReal 0 (τ ^ 2)) = (τ : ℝ) ^ 2), integral_abs_cube_gaussianReal τ hτ] at hmono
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

/-- **E3.** The Adam Taylor lower bound integrated over independent centred Gaussians. -/
theorem adam_shift_expectation (hF : ∀ x, HasDerivAt F (F' x) x)
    (hL : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|) (hF'm : Measurable F')
    (hB : ∀ x, |F' x| ≤ B) (hBpos : 0 < B)
    (k η ε : ℝ) (hk : 0 ≤ k) (hη : 0 ≤ η) (hε : 0 ≤ ε)
    (v τ : NNReal) (hτ : τ ≠ 0) :
    η * (k * (Real.sqrt (2 / Real.pi) * τ) *
        ((∫ s, F' s ^ 2 ∂(gaussianReal 0 v)) / B - S2 * k * η / 2) - ε) ≤
      -(∫ z : ℝ × ℝ, z.2 *
        (F (z.1 - k * η * ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) - F z.1)
        ∂((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2)))) := by
  have hB0 : 0 ≤ B := hBpos.le
  have hS2 : 0 ≤ S2 := derivative_nonneg hL
  have hFm : Measurable F := (continuous_iff_continuousAt.2 fun x => (hF x).continuousAt).measurable
  have habsF : Integrable (fun s => |F' s|) (gaussianReal 0 v) :=
    (integrable_const B).mono' hF'm.norm.aestronglyMeasurable
      (ae_of_all _ fun s => by simpa [Real.norm_eq_abs] using hB s)
  have habsU := integrable_abs_pow_gaussianReal 1 (τ ^ 2)
  have hprod := habsF.mul_prod habsU
  have hstep : ∀ s u, |F (s - k * η * ((k * F' s * u) / (|k * F' s * u| + ε))) - F s| ≤
      B * (k * η) := by
    intro s u
    have hψ : |(k * F' s * u) / (|k * F' s * u| + ε)| ≤ 1 := by
      rcases eq_or_lt_of_le (add_nonneg (abs_nonneg _) hε) with hz | hz
      · rw [← hz, div_zero, abs_zero]
        norm_num
      · rw [abs_div, abs_of_pos hz, div_le_one hz]
        linarith [abs_nonneg (k * F' s * u)]
    have h := Convex.norm_image_sub_le_of_norm_deriv_le (f := F) (C := B) (s := Set.univ)
      (x := s) (y := s - k * η * ((k * F' s * u) / (|k * F' s * u| + ε)))
      (fun y _ => (hF y).differentiableAt)
      (fun y _ => by rw [(hF y).deriv]; simpa [Real.norm_eq_abs] using hB y) convex_univ
      (Set.mem_univ _) (Set.mem_univ _)
    rw [Real.norm_eq_abs, Real.norm_eq_abs] at h
    calc
      _ ≤ B * |s - k * η * ((k * F' s * u) / (|k * F' s * u| + ε)) - s| := h
      _ = B * (k * η) * |(k * F' s * u) / (|k * F' s * u| + ε)| := by
        rw [show s - k * η * ((k * F' s * u) / (|k * F' s * u| + ε)) - s =
          -(k * η * ((k * F' s * u) / (|k * F' s * u| + ε))) by ring,
          abs_neg, abs_mul, abs_of_nonneg (mul_nonneg hk hη)]
        ring
      _ ≤ B * (k * η) := mul_le_of_le_one_right (mul_nonneg hB0 (mul_nonneg hk hη)) hψ
  have hshift : Integrable (fun z : ℝ × ℝ => -z.2 *
      (F (z.1 - k * η * ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) - F z.1))
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
    refine (integrable_const (B * (k * η))).mul_prod habsU |>.mono' ?_ ?_
    · have harg : Measurable (fun z : ℝ × ℝ => z.1 - k * η *
          ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) := by fun_prop
      have hm : Measurable (fun z : ℝ × ℝ => -z.2 * (F (z.1 - k * η *
          ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) - F z.1)) := by
        exact measurable_snd.neg.mul ((hFm.comp harg).sub (hFm.comp measurable_fst))
      exact hm.aestronglyMeasurable
    · exact ae_of_all _ fun z => by
        rw [Real.norm_eq_abs, abs_mul, abs_neg]
        have := mul_le_mul_of_nonneg_left (hstep z.1 z.2) (abs_nonneg z.2)
        simpa [pow_one, mul_assoc, mul_left_comm, mul_comm] using this
  have hku : Integrable (fun z : ℝ × ℝ => |k * F' z.1 * z.2|)
        ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
    convert hprod.const_mul k using 1 <;> ext z
    rw [abs_mul, abs_mul, abs_of_nonneg hk, pow_one]
    ring
  have hu : Integrable (fun z : ℝ × ℝ => |z.2|)
        ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
    convert (integrable_const (μ := gaussianReal 0 v) (1 : ℝ)).mul_prod habsU using 1 <;>
      ext z <;> simp
  have hfirst : Integrable (fun z : ℝ × ℝ => η * (|k * F' z.1 * z.2| - ε))
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) :=
    (hku.sub (integrable_const ε)).const_mul η
  have hrem : Integrable (fun z : ℝ × ℝ => |z.2| * (S2 * (k * η) ^ 2 / 2))
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
    convert hu.const_mul (S2 * (k * η) ^ 2 / 2) using 1 <;> ext z <;> ring
  have hlower := hfirst.sub hrem
  have hmono := integral_mono hlower hshift fun z =>
    Coefficients.adam_shift_lower hF hL z.1 z.2 k η ε hη hε
  change (∫ z, η * (|k * F' z.1 * z.2| - ε) -
    |z.2| * (S2 * (k * η) ^ 2 / 2)
    ∂((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2)))) ≤ _ at hmono
  rw [integral_sub hfirst hrem] at hmono
  have hkp : Integrable (fun z : ℝ × ℝ => k * (|F' z.1| * |z.2|))
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
    simpa [pow_one] using hprod.const_mul k
  rw [show (fun z : ℝ × ℝ => η * (|k * F' z.1 * z.2| - ε)) =
        fun z => η * (k * (|F' z.1| * |z.2|) - ε) from by
          funext z
          rw [abs_mul, abs_mul, abs_of_nonneg hk]
          ring,
    show (fun z : ℝ × ℝ => |z.2| * (S2 * (k * η) ^ 2 / 2)) =
        fun z => (S2 * (k * η) ^ 2 / 2) * (1 * |z.2|) from by funext z; ring,
    integral_const_mul, integral_sub hkp (integrable_const ε), integral_const_mul,
    integral_const_mul, integral_prod_mul (f := fun s => |F' s|) (g := fun u => |u|),
    integral_prod_mul (f := fun _ : ℝ => (1 : ℝ)) (g := fun u => |u|),
    Updates.integral_abs_gaussianReal (pow_ne_zero 2 hτ)] at hmono
  have hsqrt : Real.sqrt ((τ : ℝ) ^ 2) = τ := Real.sqrt_sq (NNReal.coe_nonneg τ)
  simp [hsqrt] at hmono
  have hsqrt_ratio : Real.sqrt 2 / Real.sqrt Real.pi = Real.sqrt (2 / Real.pi) := by
    rw [Real.sqrt_div (by positivity)]
  rw [hsqrt_ratio] at hmono
  simp only [abs_of_nonneg hk] at hmono
  have hcompare := integral_abs_ge_sq_div hF'm hB hBpos v
  rw [← integral_neg]
  simp only [abs_mul, abs_of_nonneg hk]
  have hfac : 0 ≤ k * (Real.sqrt (2 / Real.pi) * (τ : ℝ)) :=
    mul_nonneg hk (mul_nonneg (Real.sqrt_nonneg (2 / Real.pi)) (NNReal.coe_nonneg τ))
  have hcompare' := mul_le_mul_of_nonneg_left hcompare hfac
  have hcompare'' := mul_le_mul_of_nonneg_left hcompare' hη
  nlinarith

end TensorEngine.ShiftExp
