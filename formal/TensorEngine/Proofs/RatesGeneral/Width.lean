/- From tail constants to a width: P(X ∉ [x*/F², F² x*]) ≤ δ (`rate_to_width`, from `CvR`), the same window from a
   mean-square bound (Chebyshev for lower integrals, X a.e. measurable), and Minkowski for the mean-square
   rates of finitely many inputs. -/
import Mathlib.MeasureTheory.Function.LpSeminorm.TriangleInequality
import Mathlib.MeasureTheory.Function.LpSeminorm.SMul
import TensorEngine.Proofs.RatesGeneral.Defs

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

/-- Outside [x*/F², F² x*] the deviation is at least the nearer edge's distance x*(1 − F⁻²). -/
lemma window_dev {xs F x : ℝ} (hxs : 0 < xs) (hF : 1 < F) (h : x < xs / F ^ 2 ∨ F ^ 2 * xs < x) :
    xs * (1 - 1 / F ^ 2) ≤ |x - xs| := by
  have hF2 : 1 < F ^ 2 := one_lt_pow₀ hF two_ne_zero
  have hpos : 0 < F ^ 2 := by linarith
  have hr : 0 ≤ 1 / F ^ 2 := by positivity
  have hr1 : 1 / F ^ 2 ≤ 1 := by rw [div_le_one hpos]; exact hF2.le
  rcases h with h | h
  · have : xs / F ^ 2 = xs * (1 / F ^ 2) := by ring
    rw [abs_sub_comm]
    refine le_trans ?_ (le_abs_self _)
    nlinarith
  · have e : 1 - 1 / F ^ 2 = (F ^ 2 - 1) * (1 / F ^ 2) := by field_simp
    refine le_trans ?_ (le_abs_self _)
    rw [e]
    nlinarith [mul_pos hxs (sub_pos.2 hF2), mul_nonneg hxs.le (mul_nonneg (sub_pos.2 hF2).le (sub_nonneg.2 hr1))]

/-- **Tail constants to width.** From P(|X_n − x*| ≥ t) ≤ A/(n t²) + B/n, every n ≥ `widthMin` has
    P(X_n < x*/F² ∨ X_n > F² x*) ≤ δ. -/
theorem rate_to_width {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ)
    (xs : ℝ) (r : RC) (F δ : ℝ) (h : CvR μ X xs r) (hxs : 0 < xs) (hF : 1 < F) (hδ : 0 < δ) :
    ∀ n : ℕ, 1 ≤ n → widthMin r xs F δ ≤ n →
      μ n {ω | X n ω < xs / F ^ 2 ∨ F ^ 2 * xs < X n ω} ≤ ENNReal.ofReal δ := by
  intro n hn hw
  have hF2 : 1 < F ^ 2 := one_lt_pow₀ hF two_ne_zero
  have ht : 0 < xs * (1 - 1 / F ^ 2) := by
    have : 1 / F ^ 2 < 1 := by rw [div_lt_one (by linarith)]; exact hF2
    exact mul_pos hxs (by linarith)
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  refine (measure_mono fun ω hω => window_dev hxs hF hω).trans ((h n hn _ ht).trans (ENNReal.ofReal_le_ofReal ?_))
  unfold widthMin at hw
  rw [div_le_iff₀ hδ] at hw
  have e : r.A / (n * (xs * (1 - 1 / F ^ 2)) ^ 2) + r.B / n = (r.A / (xs * (1 - 1 / F ^ 2)) ^ 2 + r.B) / n := by
    field_simp
  rw [e, div_le_iff₀ hn0]
  linarith

/-- **Mean square to width.** From E(X − x*)² ≤ M/n (lower integral; X a.e. measurable, for Chebyshev) the same
    window has probability at most M / (n (x*(1 − F⁻²))²). -/
theorem mse_to_width {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (X : Ω → ℝ) (hX : AEMeasurable X μ)
    (xs F M : ℝ) (n : ℕ) (hxs : 0 < xs) (hF : 1 < F)
    (h : ∫⁻ ω, ENNReal.ofReal ((X ω - xs) ^ 2) ∂μ ≤ ENNReal.ofReal (M / n)) :
    μ {ω | X ω < xs / F ^ 2 ∨ F ^ 2 * xs < X ω} ≤ ENNReal.ofReal (M / (n * (xs * (1 - 1 / F ^ 2)) ^ 2)) := by
  have hF2 : 1 < F ^ 2 := one_lt_pow₀ hF two_ne_zero
  have ht : 0 < xs * (1 - 1 / F ^ 2) := by
    have : 1 / F ^ 2 < 1 := by rw [div_lt_one (by linarith)]; exact hF2
    exact mul_pos hxs (by linarith)
  have ht2 : 0 < (xs * (1 - 1 / F ^ 2)) ^ 2 := by positivity
  have hm : AEMeasurable (fun ω => ENNReal.ofReal ((X ω - xs) ^ 2)) μ :=
    (((hX.sub_const xs).pow_const 2).ennreal_ofReal)
  refine (measure_mono (t := {ω | ENNReal.ofReal ((xs * (1 - 1 / F ^ 2)) ^ 2) ≤ ENNReal.ofReal ((X ω - xs) ^ 2)})
    fun ω hω => ?_).trans ((meas_ge_le_lintegral_div hm (ENNReal.ofReal_pos.2 ht2).ne' ENNReal.ofReal_ne_top).trans ?_)
  · exact ENNReal.ofReal_le_ofReal
      (by rw [← sq_abs (X ω - xs)]; exact pow_le_pow_left₀ ht.le (window_dev hxs hF hω) 2)
  · rw [← div_div, ENNReal.ofReal_div_of_pos ht2]
    exact ENNReal.div_le_div_right h _

/-- E f² (lower integral) is the squared L² norm of an a.e. measurable f. -/
lemma lintegral_sq_eq {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) {f : Ω → ℝ} (hf : AEMeasurable f μ) :
    ∫⁻ ω, ENNReal.ofReal (f ω ^ 2) ∂μ = eLpNorm f 2 μ ^ 2 := by
  have := eLpNorm_nnreal_pow_eq_lintegral (μ := μ) (f := f) (p := 2) two_ne_zero hf.aestronglyMeasurable
  simp only [NNReal.coe_ofNat, ENNReal.rpow_ofNat, ENNReal.coe_ofNat] at this
  rw [this]
  refine lintegral_congr fun ω => ?_
  rw [Real.enorm_eq_ofReal_abs, ← ENNReal.ofReal_pow (abs_nonneg _), sq_abs]

/-- E f² ≤ B gives ‖f‖₂ ≤ √B. -/
lemma eLpNorm_le_sqrt {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) {f : Ω → ℝ} (hf : AEMeasurable f μ) {B : ℝ}
    (h : ∫⁻ ω, ENNReal.ofReal (f ω ^ 2) ∂μ ≤ ENNReal.ofReal B) : eLpNorm f 2 μ ≤ ENNReal.ofReal (Real.sqrt B) := by
  rw [lintegral_sq_eq μ hf] at h
  rcases lt_or_ge B 0 with hB | hB
  · rw [ENNReal.ofReal_of_nonpos hB.le, nonpos_iff_eq_zero, pow_eq_zero_iff two_ne_zero] at h
    rw [h]
    exact zero_le
  · refine (ENNReal.pow_le_pow_left_iff two_ne_zero).1 (h.trans_eq ?_)
    rw [← ENNReal.ofReal_pow (Real.sqrt_nonneg _), Real.sq_sqrt hB]

/-- **Minkowski for mean-square rates.** If E(X_a − x_a)² ≤ M_a/n (lower integrals, X_a a.e. measurable) and
    w_a ≥ 0 then E(Σ w_a X_a − Σ w_a x_a)² ≤ (Σ w_a √(M_a/n))². -/
theorem mse_minkowski {Ω ι : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (s : Finset ι) (X : ι → Ω → ℝ)
    (hX : ∀ a ∈ s, AEMeasurable (X a) μ) (x M w : ι → ℝ) (n : ℕ) (hw : ∀ a ∈ s, 0 ≤ w a)
    (h : ∀ a ∈ s, ∫⁻ ω, ENNReal.ofReal ((X a ω - x a) ^ 2) ∂μ ≤ ENNReal.ofReal (M a / n)) :
    ∫⁻ ω, ENNReal.ofReal ((∑ a ∈ s, w a * X a ω - ∑ a ∈ s, w a * x a) ^ 2) ∂μ
      ≤ ENNReal.ofReal ((∑ a ∈ s, w a * Real.sqrt (M a / n)) ^ 2) := by
  have hsum : ∀ ω, ∑ a ∈ s, w a * X a ω - ∑ a ∈ s, w a * x a = (∑ a ∈ s, fun ω => w a * (X a ω - x a)) ω := by
    intro ω
    simp [Finset.sum_apply, mul_sub, Finset.sum_sub_distrib]
  have hm : AEMeasurable (∑ a ∈ s, fun ω => w a * (X a ω - x a)) μ :=
    Finset.aemeasurable_sum s fun a ha => ((hX a ha).sub_const _).const_mul _
  simp_rw [hsum]
  rw [lintegral_sq_eq μ hm]
  have hb : eLpNorm (∑ a ∈ s, fun ω => w a * (X a ω - x a)) 2 μ
      ≤ ENNReal.ofReal (∑ a ∈ s, w a * Real.sqrt (M a / n)) := by
    refine (eLpNorm_sum_le (by norm_num)).trans ?_
    rw [ENNReal.ofReal_sum_of_nonneg fun a ha => mul_nonneg (hw a ha) (Real.sqrt_nonneg _)]
    refine Finset.sum_le_sum fun a ha => ?_
    have e : (fun ω => w a * (X a ω - x a)) = w a • fun ω => X a ω - x a := rfl
    rw [e, eLpNorm_const_smul, Real.enorm_eq_ofReal_abs, abs_of_nonneg (hw a ha), ENNReal.ofReal_mul (hw a ha)]
    exact mul_le_mul_right (eLpNorm_le_sqrt μ ((hX a ha).sub_const _) (h a ha)) _
  calc _ ≤ ENNReal.ofReal (∑ a ∈ s, w a * Real.sqrt (M a / n)) ^ 2 := pow_le_pow_left' hb 2
    _ = _ := by
      rw [ENNReal.ofReal_pow (Finset.sum_nonneg fun a ha => mul_nonneg (hw a ha) (Real.sqrt_nonneg _))]

/-- **RMS window.** The window of `mse_to_width` on the RMS scale (ratio F, not F²) from E(X − r)² ≤ M/n. -/
theorem rms_window {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (X : Ω → ℝ) (hX : AEMeasurable X μ)
    (r F M : ℝ) (n : ℕ) (hr : 0 < r) (hF : 1 < F)
    (h : ∫⁻ ω, ENNReal.ofReal ((X ω - r) ^ 2) ∂μ ≤ ENNReal.ofReal (M / n)) :
    μ {ω | X ω < r / F ∨ F * r < X ω} ≤ ENNReal.ofReal (M / (n * (r * (1 - 1 / F)) ^ 2)) := by
  have hs1 : 1 < Real.sqrt F := by
    rw [Real.lt_sqrt zero_le_one]
    linarith
  have := mse_to_width μ X hX r (Real.sqrt F) M n hr hs1 h
  simpa only [Real.sq_sqrt (show 0 ≤ F by linarith)] using this

/-- m = min(r_lo/r_t, r_t/r_hi) > 0 satisfies m r_t ≤ x and m x ≤ r_t for every x ∈ [r_lo, r_hi]. -/
lemma min_ratio_le {rlo rhi rt x : ℝ} (hlo : 0 < rlo) (h1 : rlo ≤ rt) (h2 : rt ≤ rhi) (hx1 : rlo ≤ x) (hx2 : x ≤ rhi) :
    0 < min (rlo / rt) (rt / rhi) ∧ min (rlo / rt) (rt / rhi) * rt ≤ x ∧ min (rlo / rt) (rt / rhi) * x ≤ rt := by
  have hrt : 0 < rt := hlo.trans_le h1
  have hrhi : 0 < rhi := hrt.trans_le h2
  have hx : 0 < x := hlo.trans_le hx1
  refine ⟨lt_min (div_pos hlo hrt) (div_pos hrt hrhi), ?_, ?_⟩
  · calc min (rlo / rt) (rt / rhi) * rt ≤ rlo / rt * rt := by gcongr; exact min_le_left _ _
      _ = rlo := by field_simp
      _ ≤ x := hx1
  · calc min (rlo / rt) (rt / rhi) * x ≤ rt / rhi * x := by gcongr; exact min_le_right _ _
      _ ≤ rt / rhi * rhi := by gcongr
      _ = rt := by field_simp

/-- The bound M / (n t²) only grows when t shrinks. -/
lemma ofReal_div_sq_mono (M : ℝ) (n : ℕ) {a b : ℝ} (hb : 0 < b) (hab : b ≤ a) :
    ENNReal.ofReal (M / (n * a ^ 2)) ≤ ENNReal.ofReal (M / (n * b ^ 2)) := by
  rcases lt_or_ge M 0 with hM | hM
  · rw [ENNReal.ofReal_of_nonpos (div_nonpos_of_nonpos_of_nonneg hM.le (by positivity)),
      ENNReal.ofReal_of_nonpos (div_nonpos_of_nonpos_of_nonneg hM.le (by positivity))]
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  refine ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_left hM (by positivity) ?_)
  gcongr

/-- **Mean-square window around a reported value.** For the true limit x ∈ [r_lo, r_hi] of X and the reported
    r_t ∈ [r_lo, r_hi], with F'² = F² min(r_lo/r_t, r_t/r_hi) > 1: E(X − x)² ≤ M/n gives
    μ{X < r_t/F² ∨ X > F² r_t} ≤ M / (n (r_lo (1 − 1/F'²))²). -/
theorem mse_window_interval {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (X : Ω → ℝ) (hX : AEMeasurable X μ)
    (rlo rhi rt x F M : ℝ) (n : ℕ) (hlo : 0 < rlo) (h1 : rlo ≤ rt) (h2 : rt ≤ rhi) (hx1 : rlo ≤ x) (hx2 : x ≤ rhi)
    (hF : 1 < F ^ 2 * min (rlo / rt) (rt / rhi))
    (h : ∫⁻ ω, ENNReal.ofReal ((X ω - x) ^ 2) ∂μ ≤ ENNReal.ofReal (M / n)) :
    μ {ω | X ω < rt / F ^ 2 ∨ F ^ 2 * rt < X ω}
      ≤ ENNReal.ofReal (M / (n * (rlo * (1 - 1 / (F ^ 2 * min (rlo / rt) (rt / rhi)))) ^ 2)) := by
  obtain ⟨hm, hm1, hm2⟩ := min_ratio_le hlo h1 h2 hx1 hx2
  set m := min (rlo / rt) (rt / rhi)
  have hx : 0 < x := hlo.trans_le hx1
  have hF2 : 0 < F ^ 2 := by
    by_contra hc
    have : F ^ 2 * m ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (not_lt.1 hc) hm.le
    linarith
  have hs : 1 < Real.sqrt (F ^ 2 * m) := by
    rw [Real.lt_sqrt zero_le_one]
    linarith
  have hw := mse_to_width μ X hX x (Real.sqrt (F ^ 2 * m)) M n hx hs h
  rw [Real.sq_sqrt (mul_pos hF2 hm).le] at hw
  refine (measure_mono fun ω hω => ?_).trans (hw.trans ?_)
  · rcases hω with hω | hω
    · refine Or.inl (hω.trans_le ?_)
      rw [div_le_div_iff₀ hF2 (mul_pos hF2 hm)]
      nlinarith
    · refine Or.inr (lt_of_le_of_lt ?_ hω)
      nlinarith
  · refine ofReal_div_sq_mono M n (mul_pos hlo (sub_pos.2 ?_)) ?_
    · rw [div_lt_one (by linarith)]
      exact hF
    · gcongr
      rw [sub_nonneg, div_le_one (by linarith)]
      exact hF.le

/-- **RMS window around a reported value.** The same on the RMS scale (ratio F): for x ∈ [r_lo, r_hi], r_t ∈
    [r_lo, r_hi] and F' = F min(r_lo/r_t, r_t/r_hi) > 1, E(X − x)² ≤ M/n gives
    μ{X < r_t/F ∨ X > F r_t} ≤ M / (n (r_lo (1 − 1/F'))²). -/
theorem rms_window_interval {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (X : Ω → ℝ) (hX : AEMeasurable X μ)
    (rlo rhi rt x F M : ℝ) (n : ℕ) (hlo : 0 < rlo) (h1 : rlo ≤ rt) (h2 : rt ≤ rhi) (hx1 : rlo ≤ x) (hx2 : x ≤ rhi)
    (hF : 1 < F * min (rlo / rt) (rt / rhi))
    (h : ∫⁻ ω, ENNReal.ofReal ((X ω - x) ^ 2) ∂μ ≤ ENNReal.ofReal (M / n)) :
    μ {ω | X ω < rt / F ∨ F * rt < X ω}
      ≤ ENNReal.ofReal (M / (n * (rlo * (1 - 1 / (F * min (rlo / rt) (rt / rhi)))) ^ 2)) := by
  obtain ⟨hm, hm1, hm2⟩ := min_ratio_le hlo h1 h2 hx1 hx2
  set m := min (rlo / rt) (rt / rhi)
  have hx : 0 < x := hlo.trans_le hx1
  have hF0 : 0 < F := by
    by_contra hc
    have : F * m ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (not_lt.1 hc) hm.le
    linarith
  have hw := rms_window μ X hX x (F * m) M n hx hF h
  refine (measure_mono fun ω hω => ?_).trans (hw.trans ?_)
  · rcases hω with hω | hω
    · refine Or.inl (hω.trans_le ?_)
      rw [div_le_div_iff₀ hF0 (mul_pos hF0 hm)]
      nlinarith
    · refine Or.inr (lt_of_le_of_lt ?_ hω)
      nlinarith
  · refine ofReal_div_sq_mono M n (mul_pos hlo (sub_pos.2 ?_)) ?_
    · rw [div_lt_one (by linarith)]
      exact hF
    · gcongr
      rw [sub_nonneg, div_le_one (by linarith)]
      exact hF.le

/-- Reverse triangle inequality for the weighted ℓ² norm: (√Σ w X² − √Σ w r²)² ≤ Σ w (X − r)². -/
lemma sq_sqrt_sub_le {ι : Type*} (s : Finset ι) (X r w : ι → ℝ) (hw : ∀ a ∈ s, 0 ≤ w a) :
    (Real.sqrt (∑ a ∈ s, w a * X a ^ 2) - Real.sqrt (∑ a ∈ s, w a * r a ^ 2)) ^ 2
      ≤ ∑ a ∈ s, w a * (X a - r a) ^ 2 := by
  have hA : 0 ≤ ∑ a ∈ s, w a * X a ^ 2 := Finset.sum_nonneg fun a ha => mul_nonneg (hw a ha) (sq_nonneg _)
  have hB : 0 ≤ ∑ a ∈ s, w a * r a ^ 2 := Finset.sum_nonneg fun a ha => mul_nonneg (hw a ha) (sq_nonneg _)
  have hcs := Real.sum_mul_le_sqrt_mul_sqrt s (fun a => Real.sqrt (w a) * X a) (fun a => Real.sqrt (w a) * r a)
  have e : ∀ f : ι → ℝ, ∑ a ∈ s, (Real.sqrt (w a) * f a) ^ 2 = ∑ a ∈ s, w a * f a ^ 2 := fun f =>
    Finset.sum_congr rfl fun a ha => by rw [mul_pow, Real.sq_sqrt (hw a ha)]
  have e2 : ∑ a ∈ s, (Real.sqrt (w a) * X a) * (Real.sqrt (w a) * r a) = ∑ a ∈ s, w a * (X a * r a) :=
    Finset.sum_congr rfl fun a ha => by rw [mul_mul_mul_comm, Real.mul_self_sqrt (hw a ha)]
  rw [e2, e, e] at hcs
  have e3 : ∑ a ∈ s, w a * (X a - r a) ^ 2
      = ∑ a ∈ s, w a * X a ^ 2 + ∑ a ∈ s, w a * r a ^ 2 - 2 * ∑ a ∈ s, w a * (X a * r a) := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun a _ => by ring
  rw [e3, sub_sq, Real.sq_sqrt hA, Real.sq_sqrt hB, mul_assoc, ← mul_assoc 2, mul_comm 2]
  nlinarith

/-- **Weighted ℓ² combination of RMS rates.** E(√Σ w X² − √Σ w r²)² ≤ Σ w M / n from E(X_a − r_a)² ≤ M_a/n
    (X_a a.e. measurable, w, M ≥ 0). -/
theorem rms_wsum {Ω ι : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (s : Finset ι) (X : ι → Ω → ℝ)
    (hX : ∀ a ∈ s, AEMeasurable (X a) μ) (r M w : ι → ℝ) (n : ℕ) (hw : ∀ a ∈ s, 0 ≤ w a)
    (hM : ∀ a ∈ s, 0 ≤ M a)
    (h : ∀ a ∈ s, ∫⁻ ω, ENNReal.ofReal ((X a ω - r a) ^ 2) ∂μ ≤ ENNReal.ofReal (M a / n)) :
    ∫⁻ ω, ENNReal.ofReal ((Real.sqrt (∑ a ∈ s, w a * X a ω ^ 2) - Real.sqrt (∑ a ∈ s, w a * r a ^ 2)) ^ 2) ∂μ
      ≤ ENNReal.ofReal ((∑ a ∈ s, w a * M a) / n) := by
  calc _ ≤ ∫⁻ ω, ∑ a ∈ s, ENNReal.ofReal (w a) * ENNReal.ofReal ((X a ω - r a) ^ 2) ∂μ := by
        refine lintegral_mono fun ω => ?_
        refine (ENNReal.ofReal_le_ofReal (sq_sqrt_sub_le s (fun a => X a ω) r w hw)).trans_eq ?_
        rw [ENNReal.ofReal_sum_of_nonneg fun a ha => mul_nonneg (hw a ha) (sq_nonneg _)]
        exact Finset.sum_congr rfl fun a ha => ENNReal.ofReal_mul (hw a ha)
    _ = ∑ a ∈ s, ENNReal.ofReal (w a) * ∫⁻ ω, ENNReal.ofReal ((X a ω - r a) ^ 2) ∂μ := by
        rw [lintegral_finsetSum' _ fun a ha => (((hX a ha).sub_const _).pow_const 2).ennreal_ofReal.const_mul _]
        exact Finset.sum_congr rfl fun a ha =>
          lintegral_const_mul'' _ (((hX a ha).sub_const _).pow_const 2).ennreal_ofReal
    _ ≤ ∑ a ∈ s, ENNReal.ofReal (w a) * ENNReal.ofReal (M a / n) :=
        Finset.sum_le_sum fun a ha => mul_le_mul_right (h a ha) _
    _ = _ := by
        rw [Finset.sum_div, ENNReal.ofReal_sum_of_nonneg fun a ha =>
          div_nonneg (mul_nonneg (hw a ha) (hM a ha)) n.cast_nonneg]
        exact Finset.sum_congr rfl fun a ha => by
          rw [mul_div_assoc, ENNReal.ofReal_mul (hw a ha)]

end TensorEngine.RatesGen
