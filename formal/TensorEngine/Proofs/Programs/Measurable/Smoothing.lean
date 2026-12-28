/- Polynomial Gaussian smoothing (gap G5a).

   For |f(u, y)| ≤ A(1 + ‖u‖ + |y|)^p, ‖v(u)‖ ≤ V(1 + ‖u‖)^d (d ≥ 1), ‖a‖ ≤ B and 0 ≤ s ≤ S, with R₀ = 1 + BV + S
   and m_j = E(1 + |N|)^j: 1 + ‖u‖ + |⟪a, v(u)⟫ + sN| ≤ R₀(1 + ‖u‖)^d(1 + |N|) (`smoothing_arg_le`), so
   E|f(u, ⟪a, v(u)⟫ + sN)|^r ≤ H_f(u) = A^r R₀^{rp} m_{rp}(1 + ‖u‖)^{rdp} (`smoothing_moment_le`) and
   |K_f(a, s; u)| ≤ A R₀^p m_p (1 + ‖u‖)^{dp} (`abs_smoothK_le`). For s, s' ∈ [s₀, S] (s₀ > 0), (4.14) holds with
   L_f(u) = A R₀^p (V + 1) m_{p+2} (1 + ‖u‖)^{d(p+1)}/s₀ (`abs_smoothK_sub_le`, from `abs_gauss_affine_sub_le`), and
   K_f(a, s; ·) is Borel (`measurable_smoothK`). -/
import TensorEngine.Proofs.Limits.GaussianRows
import TensorEngine.Proofs.Programs.Measurable.GaussShift

open MeasureTheory ProbabilityTheory Real Filter Set
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- m_j = E(1 + |N|)^j. -/
def gaussAbsMoment (j : ℕ) : ℝ := ∫ x, (1 + |x|) ^ j ∂gaussianReal 0 1

lemma gauss_moment_nonneg (j : ℕ) : 0 ≤ gaussAbsMoment j := integral_nonneg fun _ => by positivity

variable {U H : Type*} [NormedAddCommGroup U] [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- The smoothed test K_f(a, s; u) = E f(u, ⟪a, v(u)⟫ + sN) (4.10). -/
def smoothK (f : U → ℝ → ℝ) (v : U → H) (a : H) (s : ℝ) (u : U) : ℝ :=
  ∫ x, f u (⟪a, v u⟫ + s * x) ∂gaussianReal 0 1

/-- 1 + ‖u‖ + |⟪a, v(u)⟫ + sx| ≤ R₀(1 + ‖u‖)^d(1 + |x|). -/
lemma smoothing_arg_le {v : U → H} {V B S : ℝ} {d : ℕ} (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, ‖v u‖ ≤ V * (1 + ‖u‖) ^ d) {a : H} (ha : ‖a‖ ≤ B) {s : ℝ} (hs0 : 0 ≤ s) (hsS : s ≤ S)
    (u : U) (x : ℝ) :
    1 + ‖u‖ + |⟪a, v u⟫ + s * x| ≤ (1 + B * V + S) * (1 + ‖u‖) ^ d * (1 + |x|) := by
  set T := 1 + ‖u‖
  have hT : 1 ≤ T := by simp [T, norm_nonneg]
  have hTd : T ≤ T ^ d := le_self_pow₀ hT (by omega)
  have hTd1 : 1 ≤ T ^ d := one_le_pow₀ hT
  have hB : 0 ≤ B := (norm_nonneg _).trans ha
  have hin : |⟪a, v u⟫| ≤ B * (V * T ^ d) :=
    (abs_real_inner_le_norm _ _).trans (mul_le_mul ha (hv u) (norm_nonneg _) hB)
  have hsx : |s * x| ≤ S * |x| := by
    rw [abs_mul, abs_of_nonneg hs0]
    exact mul_le_mul_of_nonneg_right hsS (abs_nonneg x)
  have hS : 0 ≤ S := hs0.trans hsS
  have hx := abs_nonneg x
  calc 1 + ‖u‖ + |⟪a, v u⟫ + s * x| ≤ T ^ d + B * (V * T ^ d) + S * |x| := by
        linarith [abs_add_le ⟪a, v u⟫ (s * x)]
    _ ≤ (1 + B * V + S) * T ^ d * (1 + |x|) := by
        nlinarith [mul_nonneg (mul_nonneg hB hV) (mul_nonneg (sub_nonneg.mpr hTd1) hx),
          mul_nonneg hS (mul_nonneg (sub_nonneg.mpr hTd1) hx), mul_nonneg (mul_nonneg hB hV) hx,
          mul_nonneg hS hx, mul_nonneg hx (sub_nonneg.mpr hTd1)]

variable {f : U → ℝ → ℝ} {v : U → H} {A V B S : ℝ} {p d : ℕ}

/-- |f(u, ⟪a, v(u)⟫ + sx)| ≤ A R₀^p (1 + ‖u‖)^{dp} (1 + |x|)^p. -/
lemma abs_smoothing_integrand_le (hf : ∀ u y, |f u y| ≤ A * (1 + ‖u‖ + |y|) ^ p) (hd : 1 ≤ d) (hV : 0 ≤ V)
    (hv : ∀ u, ‖v u‖ ≤ V * (1 + ‖u‖) ^ d) {a : H} (ha : ‖a‖ ≤ B) {s : ℝ} (hs0 : 0 ≤ s) (hsS : s ≤ S)
    (u : U) (x : ℝ) :
    |f u (⟪a, v u⟫ + s * x)| ≤ A * (1 + B * V + S) ^ p * (1 + ‖u‖) ^ (d * p) * (1 + |x|) ^ p := by
  have hA : 0 ≤ A := by
    have h := (abs_nonneg _).trans (hf u 0)
    exact nonneg_of_mul_nonneg_left h (by positivity)
  refine (hf u _).trans ?_
  calc A * (1 + ‖u‖ + |⟪a, v u⟫ + s * x|) ^ p ≤ A * ((1 + B * V + S) * (1 + ‖u‖) ^ d * (1 + |x|)) ^ p :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
          (smoothing_arg_le hd hV hv ha hs0 hsS u x) p) hA
    _ = _ := by rw [mul_pow, mul_pow, ← pow_mul, mul_assoc, mul_assoc, mul_assoc]

/-- Smoothed moment at order r: E|f(u, ⟪a, v(u)⟫ + sN)|^r ≤ H_f(u) = A^r R₀^{rp} m_{rp}(1 + ‖u‖)^{rdp}. -/
theorem smoothing_moment_le (hf : ∀ u y, |f u y| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    (hd : 1 ≤ d) (hV : 0 ≤ V) (hv : ∀ u, ‖v u‖ ≤ V * (1 + ‖u‖) ^ d) {a : H} (ha : ‖a‖ ≤ B) {s : ℝ}
    (hs0 : 0 ≤ s) (hsS : s ≤ S) (r : ℕ) (u : U) :
    ∫ x, |f u (⟪a, v u⟫ + s * x)| ^ r ∂gaussianReal 0 1 ≤
      A ^ r * (1 + B * V + S) ^ (r * p) * gaussAbsMoment (r * p) * (1 + ‖u‖) ^ (r * d * p) := by
  have hpt : ∀ x, |f u (⟪a, v u⟫ + s * x)| ^ r ≤
      A ^ r * (1 + B * V + S) ^ (r * p) * (1 + ‖u‖) ^ (r * d * p) * (1 + |x|) ^ (r * p) := fun x => by
    refine (pow_le_pow_left₀ (abs_nonneg _) (abs_smoothing_integrand_le hf hd hV hv ha hs0 hsS u x) r).trans_eq ?_
    rw [mul_pow, mul_pow, mul_pow, ← pow_mul, ← pow_mul, ← pow_mul, mul_comm p r, mul_comm (d * p) r,
      ← mul_assoc]
  refine (integral_mono_of_nonneg (Eventually.of_forall fun _ => by positivity)
    ((Limits.integrable_one_add_abs_pow (r * p) 1).const_mul _) (Eventually.of_forall hpt)).trans_eq ?_
  rw [integral_const_mul, gaussAbsMoment]
  ring

/-- Smoothed kernel bound: |K_f(a, s; u)| ≤ A R₀^p m_p (1 + ‖u‖)^{dp}. -/
theorem abs_smoothK_le (hf : ∀ u y, |f u y| ≤ A * (1 + ‖u‖ + |y|) ^ p)
    (hd : 1 ≤ d) (hV : 0 ≤ V) (hv : ∀ u, ‖v u‖ ≤ V * (1 + ‖u‖) ^ d) {a : H} (ha : ‖a‖ ≤ B) {s : ℝ}
    (hs0 : 0 ≤ s) (hsS : s ≤ S) (u : U) :
    |smoothK f v a s u| ≤ A * (1 + B * V + S) ^ p * gaussAbsMoment p * (1 + ‖u‖) ^ (d * p) := by
  refine (abs_integral_le_integral_abs).trans ((integral_mono_of_nonneg
    (Eventually.of_forall fun _ => abs_nonneg _) ((Limits.integrable_one_add_abs_pow p 1).const_mul
      (A * (1 + B * V + S) ^ p * (1 + ‖u‖) ^ (d * p)))
    (Eventually.of_forall fun x => abs_smoothing_integrand_le hf hd hV hv ha hs0 hsS u x)).trans_eq ?_)
  rw [integral_const_mul, gaussAbsMoment]
  ring

/-- |N ΔM + (N² − 1)ΔS|/σ ≤ (1 + |N|)²(|ΔM| + |ΔS|)/s₀ for σ ≥ s₀ > 0. -/
lemma abs_gauss_score_le {s₀ σ : ℝ} (hs₀ : 0 < s₀) (hσ : s₀ ≤ σ) (dm ds x : ℝ) :
    |(x * dm + (x ^ 2 - 1) * ds) / σ| ≤ (|dm| + |ds|) / s₀ * (1 + |x|) ^ 2 := by
  have hx := abs_nonneg x
  have h1 : |x| ≤ (1 + |x|) ^ 2 := by nlinarith
  have h2 : |x ^ 2 - 1| ≤ (1 + |x|) ^ 2 := by
    rw [abs_le]
    constructor <;> nlinarith [sq_abs x]
  rw [abs_div, abs_of_pos (hs₀.trans_le hσ), div_le_iff₀ (hs₀.trans_le hσ)]
  calc |x * dm + (x ^ 2 - 1) * ds| ≤ |x| * |dm| + |x ^ 2 - 1| * |ds| := by
        exact (abs_add_le _ _).trans_eq (by rw [abs_mul, abs_mul])
    _ ≤ (1 + |x|) ^ 2 * (|dm| + |ds|) := by
        nlinarith [mul_le_mul_of_nonneg_right h1 (abs_nonneg dm),
          mul_le_mul_of_nonneg_right h2 (abs_nonneg ds)]
    _ ≤ (|dm| + |ds|) / s₀ * (1 + |x|) ^ 2 * σ := by
        rw [div_mul_eq_mul_div, div_mul_eq_mul_div, le_div_iff₀ hs₀]
        have := mul_nonneg (abs_nonneg dm) (abs_nonneg ds)
        nlinarith [mul_le_mul_of_nonneg_left hσ (by positivity : 0 ≤ (|dm| + |ds|) * (1 + |x|) ^ 2)]

/-- Smoothed kernel Lipschitz bound with the polynomial envelope: |K_f(a, s; u) − K_f(a', s'; u)| ≤ L_f(u)(‖a − a'‖ + |s − s'|). -/
theorem abs_smoothK_sub_le (hf : ∀ u y, |f u y| ≤ A * (1 + ‖u‖ + |y|) ^ p) (hfm : ∀ u, Measurable (f u))
    (hd : 1 ≤ d) (hV : 0 ≤ V) (hv : ∀ u, ‖v u‖ ≤ V * (1 + ‖u‖) ^ d) {a a' : H} (ha : ‖a‖ ≤ B) (ha' : ‖a'‖ ≤ B)
    {s s' s₀ : ℝ} (hs₀ : 0 < s₀) (hs : s₀ ≤ s) (hsS : s ≤ S) (hs' : s₀ ≤ s') (hs'S : s' ≤ S) (u : U) :
    |smoothK f v a s u - smoothK f v a' s' u| ≤
      A * (1 + B * V + S) ^ p * (V + 1) * gaussAbsMoment (p + 2) * (1 + ‖u‖) ^ (d * (p + 1)) / s₀ *
        (‖a - a'‖ + |s - s'|) := by
  set T := 1 + ‖u‖
  set C := A * (1 + B * V + S) ^ p * T ^ (d * p)
  have hA : 0 ≤ A := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans (hf u 0)) (by positivity)
  have hB : 0 ≤ B := (norm_nonneg _).trans ha
  have hR : 0 ≤ 1 + B * V + S := by nlinarith [mul_nonneg hB hV]
  have hC : 0 ≤ C := mul_nonneg (mul_nonneg hA (pow_nonneg hR _)) (by positivity)
  have hT : 1 ≤ T ^ d := one_le_pow₀ (by simp [T, norm_nonneg])
  have hball : ∀ t ∈ Icc (0 : ℝ) 1, ‖a' + t • (a - a')‖ ≤ B := fun t ht => by
    simpa using (convex_closedBall (0 : H) B).add_smul_sub_mem (by simpa using ha') (by simpa using ha) ht
  have hint : ∀ b : H, ‖b‖ ≤ B → ∀ σ, 0 ≤ σ → σ ≤ S →
      Integrable (fun x => f u (⟪b, v u⟫ + σ * x)) (gaussianReal 0 1) := fun b hb σ hσ0 hσS =>
    Integrable.mono' ((Limits.integrable_one_add_abs_pow p 1).const_mul C)
      ((hfm u).comp (by fun_prop)).aestronglyMeasurable (Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs]
        exact (abs_smoothing_integrand_le hf hd hV hv hb hσ0 hσS u x))
  have hm0 : 0 ≤ gaussAbsMoment (p + 2) := gauss_moment_nonneg _
  have e1 : ⟪a', v u⟫ + ⟪a - a', v u⟫ = ⟪a, v u⟫ := by
    rw [inner_sub_left]
    ring
  have e2 : s' + (s - s') = s := by ring
  have key := abs_gauss_affine_sub_le (hfm u) (m := ⟪a', v u⟫) (dm := ⟪a - a', v u⟫)
    (M := C * gaussAbsMoment (p + 2) * ((|⟪a - a', v u⟫| + |s - s'|) / s₀)) (hs₀.trans_le hs')
    (by
      rw [e2]
      exact hs₀.trans_le hs) (mul_nonneg (mul_nonneg hC hm0) (div_nonneg (by positivity) hs₀.le))
    (hint a' ha' s' (hs₀.trans_le hs').le hs'S) (by
      rw [e1, e2]
      exact hint a ha s (hs₀.trans_le hs).le hsS)
    fun t ht => by
      have hst0 : s₀ ≤ s' + t * (s - s') := by nlinarith [ht.1, ht.2]
      have hstS : s' + t * (s - s') ≤ S := by nlinarith [ht.1, ht.2]
      have hmt : ⟪a', v u⟫ + t * ⟪a - a', v u⟫ = ⟪a' + t • (a - a'), v u⟫ := by
        rw [inner_add_left, real_inner_smul_left]
      have hpt : ∀ x, ‖f u (⟪a', v u⟫ + t * ⟪a - a', v u⟫ + (s' + t * (s - s')) * x) *
          ((x * ⟪a - a', v u⟫ + (x ^ 2 - 1) * (s - s')) / (s' + t * (s - s')))‖ₑ ≤
          ENNReal.ofReal (C * ((|⟪a - a', v u⟫| + |s - s'|) / s₀) * (1 + |x|) ^ (p + 2)) := fun x => by
        rw [← ofReal_norm, Real.norm_eq_abs, abs_mul, hmt]
        refine ENNReal.ofReal_le_ofReal ?_
        calc _ ≤ C * (1 + |x|) ^ p * ((|⟪a - a', v u⟫| + |s - s'|) / s₀ * (1 + |x|) ^ 2) :=
              mul_le_mul (abs_smoothing_integrand_le hf hd hV hv (hball t ht) (hs₀.le.trans hst0) hstS u x)
                (abs_gauss_score_le hs₀ hst0 _ _ x) (abs_nonneg _) (by positivity)
          _ = _ := by ring
      refine (lintegral_mono hpt).trans_eq ?_
      rw [← ofReal_integral_eq_lintegral_ofReal ((Limits.integrable_one_add_abs_pow (p + 2) 1).const_mul _)
        (Eventually.of_forall fun x => by positivity), integral_const_mul]
      congr 1
      rw [gaussAbsMoment]
      ring
  rw [e1, e2] at key
  refine key.trans ?_
  have hdm : |⟪a - a', v u⟫| ≤ ‖a - a'‖ * (V * T ^ d) :=
    (abs_real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_left (hv u) (norm_nonneg _))
  have hsum : |⟪a - a', v u⟫| + |s - s'| ≤ (V + 1) * T ^ d * (‖a - a'‖ + |s - s'|) := by
    have hT0 : 0 ≤ T ^ d := zero_le_one.trans hT
    nlinarith [mul_nonneg (sub_nonneg.2 hT) (abs_nonneg (s - s')), mul_nonneg (mul_nonneg hV hT0)
      (abs_nonneg (s - s')), mul_nonneg hT0 (norm_nonneg (a - a'))]
  calc C * gaussAbsMoment (p + 2) * ((|⟪a - a', v u⟫| + |s - s'|) / s₀)
      ≤ C * gaussAbsMoment (p + 2) * ((V + 1) * T ^ d * (‖a - a'‖ + |s - s'|) / s₀) := by gcongr
    _ = A * (1 + B * V + S) ^ p * (V + 1) * gaussAbsMoment (p + 2) * T ^ (d * (p + 1)) / s₀ *
          (‖a - a'‖ + |s - s'|) := by
        rw [mul_add d p 1, mul_one, pow_add]
        ring

omit [NormedAddCommGroup U] in
/-- K_f(a, s; ·) is Borel when f and v are. -/
theorem measurable_smoothK [MeasurableSpace U] [MeasurableSpace H] [BorelSpace H] {f : U → ℝ → ℝ}
    (hf : Measurable (Function.uncurry f)) {v : U → H} (hv : Measurable v) (a : H) (s : ℝ) :
    Measurable (smoothK f v a s) := by
  have h : Measurable fun q : U × ℝ => f q.1 (⟪a, v q.1⟫ + s * q.2) :=
    hf.comp (measurable_fst.prodMk (((continuous_const.inner continuous_id).measurable.comp
      (hv.comp measurable_fst)).add (measurable_const.mul measurable_snd)))
  exact h.stronglyMeasurable.integral_prod_right'.measurable

end TensorEngine.Programs.Measurable
