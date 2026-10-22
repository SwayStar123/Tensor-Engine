/- Product-Gaussian expectation of the monotone Adam shift bound. -/
import TensorEngine.Proofs.ShiftExp.Expectation
import TensorEngine.Proofs.ShiftExp.Monotone

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ShiftExp

/-- **E4, expectation.** The exact product-law bound evaluated by the coefficient certificate. -/
theorem monotone_shift_expectation {F F' : ℝ → ℝ} {S2 B k η ε L : ℝ}
    (hF : ∀ x, HasDerivAt F (F' x) x)
    (hLip : ∀ x y, |F' x - F' y| ≤ S2 * |x - y|)
    (hF'm : Measurable F') (hF' : ∀ x, 0 ≤ F' x) (hB : ∀ x, F' x ≤ B) (hBpos : 0 < B)
    (hk : 0 < k) (hη : 0 ≤ η) (hε : 0 ≤ ε) (hL : 0 < L) (hLη : L ≤ k * η / 2)
    (v τ : NNReal) (hτ : τ ≠ 0) :
    L * (k * (Real.sqrt (2 / Real.pi) * τ) *
      ((∫ s, F' s ^ 2 ∂(gaussianReal 0 v)) / B - L * S2 / 2) - ε) / k ≤
      -(∫ z : ℝ × ℝ, z.2 *
        (F (z.1 - k * η * ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) - F z.1)
        ∂((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2)))) := by
  have hmono : Monotone F := monotone_of_deriv_nonneg (fun x => (hF x).differentiableAt) (fun x => by rw [(hF x).deriv]; exact hF' x)
  have hBabs : ∀ x, |F' x| ≤ B := fun x => by rw [abs_of_nonneg (hF' x)]; exact hB x
  have hFm : Measurable F := (continuous_iff_continuousAt.2 fun x => (hF x).continuousAt).measurable
  have hu := integrable_abs_pow_gaussianReal 1 (τ ^ 2)
  have hleft : Integrable (fun z : ℝ × ℝ =>
      L * (k * |z.2| * (F' z.1 - L * S2 / 2) - ε) / k)
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
    have hf : Integrable (fun s => F' s - L * S2 / 2) (gaussianReal 0 v) :=
      ((integrable_const B).mono' hF'm.aestronglyMeasurable
        (ae_of_all _ fun s => by simpa [Real.norm_eq_abs, abs_of_nonneg (hF' s)] using hB s)).sub
        (integrable_const (L * S2 / 2))
    have hp := hf.mul_prod hu
    have hc : Integrable (fun _ : ℝ × ℝ => ε) ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := integrable_const ε
    refine (((hp.const_mul k).sub hc).const_mul (L / k)).congr ?_
    exact ae_of_all _ fun z => by
      simp only [Pi.sub_apply, pow_one]
      ring
  have hright : Integrable (fun z : ℝ × ℝ => -z.2 *
      (F (z.1 - k * η * ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) - F z.1))
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
    have hstep : ∀ s u, |F (s - k * η * ((k * F' s * u) / (|k * F' s * u| + ε))) - F s| ≤ B * (k * η) := by
      intro s u
      have hψ : |(k * F' s * u) / (|k * F' s * u| + ε)| ≤ 1 := by
        rcases eq_or_lt_of_le (add_nonneg (abs_nonneg _) hε) with hz | hz
        · rw [← hz, div_zero, abs_zero]; norm_num
        · rw [abs_div, abs_of_pos hz, div_le_one hz]; linarith [abs_nonneg (k * F' s * u)]
      have h := Convex.norm_image_sub_le_of_norm_deriv_le (f := F) (C := B) (s := Set.univ)
        (x := s) (y := s - k * η * ((k * F' s * u) / (|k * F' s * u| + ε)))
        (fun y _ => (hF y).differentiableAt)
        (fun y _ => by rw [(hF y).deriv]; simpa [Real.norm_eq_abs] using hBabs y) convex_univ
        (Set.mem_univ _) (Set.mem_univ _)
      rw [Real.norm_eq_abs, Real.norm_eq_abs] at h
      calc
        _ ≤ B * |s - k * η * ((k * F' s * u) / (|k * F' s * u| + ε)) - s| := h
        _ = B * (k * η) * |(k * F' s * u) / (|k * F' s * u| + ε)| := by
          rw [show s - k * η * ((k * F' s * u) / (|k * F' s * u| + ε)) - s =
            -(k * η * ((k * F' s * u) / (|k * F' s * u| + ε))) by ring,
            abs_neg, abs_mul, abs_of_nonneg (mul_nonneg hk.le hη)]
          ring
        _ ≤ B * (k * η) := mul_le_of_le_one_right (mul_nonneg hBpos.le (mul_nonneg hk.le hη)) hψ
    refine (integrable_const (B * (k * η))).mul_prod hu |>.mono' ?_ ?_
    · have harg : Measurable (fun z : ℝ × ℝ => z.1 - k * η *
          ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) := by fun_prop
      exact (measurable_snd.neg.mul ((hFm.comp harg).sub (hFm.comp measurable_fst))).aestronglyMeasurable
    · exact ae_of_all _ fun z => by
        rw [Real.norm_eq_abs, abs_mul, abs_neg]
        exact (mul_le_mul_of_nonneg_left (hstep z.1 z.2) (abs_nonneg z.2)).trans_eq (by ring)
  have hmono_int := integral_mono hleft hright fun z =>
    monotone_adam_pointwise hF hLip hmono hF' z.1 z.2 k η ε L hk hη hε hL hLη
  have hiF : Integrable F' (gaussianReal 0 v) :=
    (integrable_const B).mono' hF'm.aestronglyMeasurable
      (ae_of_all _ fun s => by simpa [Real.norm_eq_abs, abs_of_nonneg (hF' s)] using hB s)
  have hiFu : Integrable (fun z : ℝ × ℝ => |z.2| * F' z.1)
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
    convert hiF.mul_prod hu using 1 <;> ext z <;> simp only [pow_one] <;> ring
  have hiCu : Integrable (fun z : ℝ × ℝ => |z.2| * (L * S2 / 2))
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
    convert (integrable_const (μ := gaussianReal 0 v) (L * S2 / 2)).mul_prod hu using 1 <;>
      ext z <;> simp only [pow_one] <;> ring
  have hiE : Integrable (fun _ : ℝ × ℝ => ε)
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := integrable_const ε
  have hiD : Integrable (fun z : ℝ × ℝ => |z.2| * F' z.1 - |z.2| * (L * S2 / 2))
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := hiFu.sub hiCu
  have hiK : Integrable (fun z : ℝ × ℝ => k * (|z.2| * F' z.1 - |z.2| * (L * S2 / 2)))
      ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := hiD.const_mul k
  have hFu : (∫ z : ℝ × ℝ, |z.2| * F' z.1
      ∂((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2)))) =
      (∫ s, F' s ∂(gaussianReal 0 v)) * (∫ u, |u| ∂(gaussianReal 0 (τ ^ 2))) := by
    rw [show (fun z : ℝ × ℝ => |z.2| * F' z.1) = fun z => F' z.1 * |z.2| by funext z; ring,
      integral_prod_mul]
  have hCu : (∫ z : ℝ × ℝ, |z.2| * (L * S2 / 2)
      ∂((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2)))) =
      (L * S2 / 2) * (∫ u, |u| ∂(gaussianReal 0 (τ ^ 2))) := by
    rw [show (fun z : ℝ × ℝ => |z.2| * (L * S2 / 2)) =
      fun z => (L * S2 / 2) * (1 * |z.2|) by funext z; ring, integral_const_mul]
    congr 1
    have hp := integral_prod_mul (μ := gaussianReal 0 v) (ν := gaussianReal 0 (τ ^ 2))
      (f := fun _ : ℝ => (1 : ℝ)) (g := fun u : ℝ => |u|)
    simpa using hp
  rw [show (fun z : ℝ × ℝ => L * (k * |z.2| * (F' z.1 - L * S2 / 2) - ε) / k) =
      fun z => (L / k) * (k * (|z.2| * F' z.1 - |z.2| * (L * S2 / 2)) - ε) by funext z; ring,
    integral_const_mul,
    integral_sub hiK hiE, integral_const_mul, integral_sub hiFu hiCu, hFu, hCu, integral_const] at hmono_int
  have hsqrt : Real.sqrt ((τ : ℝ) ^ 2) = τ := Real.sqrt_sq (NNReal.coe_nonneg τ)
  rw [Updates.integral_abs_gaussianReal (pow_ne_zero 2 hτ)] at hmono_int
  simp only [NNReal.coe_pow] at hmono_int
  rw [hsqrt] at hmono_int
  have hprob : ((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))).real Set.univ = 1 := by simp
  rw [hprob, one_smul] at hmono_int
  have hsqrt_ratio : Real.sqrt 2 / Real.sqrt Real.pi = Real.sqrt (2 / Real.pi) := by
    rw [Real.sqrt_div (by positivity)]
  have hcompare := integral_abs_ge_sq_div hF'm hBabs hBpos v
  simp only [abs_of_nonneg (hF' _)] at hcompare
  have hfac : 0 ≤ L * (Real.sqrt (2 / Real.pi) * (τ : ℝ)) := by positivity
  have hc := mul_le_mul_of_nonneg_left hcompare hfac
  rw [← integral_neg]
  have hmono_int' : L * (k * (Real.sqrt (2 / Real.pi) * (τ : ℝ)) *
      ((∫ s, F' s ∂(gaussianReal 0 v)) - L * S2 / 2) - ε) / k ≤
      ∫ z : ℝ × ℝ, -(z.2 *
        (F (z.1 - k * η * ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) - F z.1))
        ∂((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
    have heq : (∫ z : ℝ × ℝ, -z.2 *
        (F (z.1 - k * η * ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) - F z.1)
        ∂((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2)))) =
        ∫ z : ℝ × ℝ, -(z.2 *
        (F (z.1 - k * η * ((k * F' z.1 * z.2) / (|k * F' z.1 * z.2| + ε))) - F z.1))
        ∂((gaussianReal 0 v).prod (gaussianReal 0 (τ ^ 2))) := by
      apply integral_congr_ae
      exact ae_of_all _ fun z => by ring
    rw [← heq]
    convert hmono_int using 1 <;> ring
  apply le_trans ?_ hmono_int'
  apply (div_le_div_iff_of_pos_right hk).2
  nlinarith


end TensorEngine.ShiftExp
