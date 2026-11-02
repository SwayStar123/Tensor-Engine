import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Spec
import TensorEngine.Proofs.Programs.Stein

/-! `SmoothingFacts` (p4b §2.1): positivity and reflection symmetries of the Gaussian smoothings of d and tanh, the
sign of k_μ, μ k ≤ m, and the curvature bounds k_v ≥ −k/(1 + 2v), m_v ≥ −m/(1 + 2v), all from Stein's identity in
the standard Gaussian coordinate z (E[z² d(Y)] ≥ E d(Y)/(1 + 2v), Y = μ + √v z, via tanh's 1-Lipschitz bound). -/

open MeasureTheory ProbabilityTheory Set

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance.Window

attribute [local fun_prop] continuous_tanh continuous_d

/-- d″ = (−2 tanh · d)′. -/
private def d2 (x : ℝ) : ℝ := 4 * Real.tanh x ^ 2 * d x - 2 * d x ^ 2

private lemma hasDerivAt_d1 (x : ℝ) : HasDerivAt (fun y => -2 * Real.tanh y * d y) (d2 x) x := by
  convert ((hasDerivAt_tanh x).const_mul (-2)).mul (hasDerivAt_d x) using 1
  unfold d2 d
  ring

private lemma d_pos (x : ℝ) : 0 < d x := by
  have h := Real.abs_tanh_lt_one x
  unfold d
  nlinarith [sq_abs (Real.tanh x), abs_nonneg (Real.tanh x)]

private lemma d_neg (x : ℝ) : d (-x) = d x := by
  simp only [d, Real.tanh_neg, neg_sq]

private lemma abs_d1_le (x : ℝ) : |-2 * Real.tanh x * d x| ≤ 2 := by
  rw [abs_mul, abs_mul, abs_of_nonneg (d_bounds x).1]
  have := mul_le_mul (Real.abs_tanh_lt_one x).le (d_bounds x).2 (d_bounds x).1 zero_le_one
  norm_num
  linarith

private lemma abs_d2_le (x : ℝ) : |d2 x| ≤ 6 := by
  have ht := tanh_sq_bounds x
  have hd := d_bounds x
  unfold d2
  rw [abs_le]
  constructor <;> nlinarith [mul_nonneg ht.1 hd.1, mul_nonneg hd.1 hd.1]

private lemma tanh_mono {x y : ℝ} (h : x ≤ y) : Real.tanh x ≤ Real.tanh y :=
  monotone_of_deriv_nonneg (fun x => (hasDerivAt_tanh x).differentiableAt)
    (fun x => (hasDerivAt_tanh x).deriv ▸ (d_bounds x).1) h

/-- d decreases in |x|. -/
private lemma d_anti {x y : ℝ} (h : |x| ≤ |y|) : d y ≤ d x := by
  have habs (z : ℝ) : Real.tanh z ^ 2 = Real.tanh |z| ^ 2 := by
    rcases abs_cases z with ⟨hz, _⟩ | ⟨hz, _⟩ <;> simp [hz, Real.tanh_neg]
  have h0 : 0 ≤ Real.tanh |x| := Real.tanh_zero ▸ tanh_mono (abs_nonneg x)
  unfold d
  rw [habs x, habs y]
  nlinarith [tanh_mono h]

private lemma hasDerivAt_affine {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) (μ s z : ℝ) :
    HasDerivAt (fun z => f (μ + s * z)) (s * f' (μ + s * z)) z := by
  convert (hf (μ + s * z)).comp z (((hasDerivAt_id z).const_mul s).const_add μ) using 1
  · rfl
  · ring

private lemma poly_bound {a B x : ℝ} (hB : 0 ≤ B) (h : |a| ≤ B * (1 + |x|)) : |a| ≤ B * (1 + |x|) ^ 2 :=
  h.trans (by nlinarith [abs_nonneg x, mul_nonneg hB (abs_nonneg x)])

private lemma const_bound {a B x : ℝ} (hB : 0 ≤ B) (h : |a| ≤ B) : |a| ≤ B * (1 + |x|) ^ 2 :=
  poly_bound hB (h.trans (le_mul_of_one_le_right hB (by linarith [abs_nonneg x])))

private lemma stein {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) {C : ℝ}
    (hfb : ∀ x, |f x| ≤ C * (1 + |x|) ^ 2) (hf'b : ∀ x, |f' x| ≤ C * (1 + |x|) ^ 2) :
    ∫ x, x * f x ∂γ = ∫ x, f' x ∂γ := by
  simpa using TensorEngine.Programs.stein_gaussianReal 1 hf hfb hf'b

private lemma integrable_poly {f : ℝ → ℝ} (hf : Continuous f) {C : ℝ}
    (hb : ∀ x, |f x| ≤ C * (1 + |x|) ^ 2) : Integrable f γ :=
  ((TensorEngine.Limits.integrable_one_add_abs_pow 2 1).const_mul C).mono' hf.aestronglyMeasurable
    (Filter.Eventually.of_forall hb)

private lemma integral_reflect {f g : ℝ → ℝ} (h : ∀ z, f (-z) = g z) : ∫ z, f z ∂γ = ∫ z, g z ∂γ := by
  rw [← gamma_reflection.integral_comp measurableEmbedding_neg f]
  exact integral_congr_ae (Filter.Eventually.of_forall h)

private lemma integrable_d (μ s : ℝ) : Integrable (fun z => d (μ + s * z)) γ :=
  integrable_bounded (B := 1) (by fun_prop) fun z => by
    rw [abs_of_nonneg (d_bounds _).1]
    exact (d_bounds _).2

private lemma integrable_zd (μ s : ℝ) : Integrable (fun z => z * d (μ + s * z)) γ :=
  integrable_poly (by fun_prop) fun z => poly_bound zero_le_one (by
    rw [abs_mul, abs_of_nonneg (d_bounds _).1]
    nlinarith [abs_nonneg z, (d_bounds (μ + s * z)).2, (d_bounds (μ + s * z)).1])

private lemma integrable_zzd (μ s : ℝ) : Integrable (fun z => z * (z * d (μ + s * z))) γ :=
  integrable_poly (C := 1) (by fun_prop) fun z => by
    rw [abs_mul, abs_mul, abs_of_nonneg (d_bounds _).1]
    nlinarith [abs_nonneg z, (d_bounds (μ + s * z)).2, (d_bounds (μ + s * z)).1,
      mul_nonneg (abs_nonneg z) (abs_nonneg z)]

private lemma integrable_d1z (μ s : ℝ) :
    Integrable (fun z => -2 * Real.tanh (μ + s * z) * d (μ + s * z) * z) γ := by
  refine integrable_poly (by fun_prop) fun z => poly_bound zero_le_two ?_
  rw [abs_mul]
  nlinarith [abs_d1_le (μ + s * z), abs_nonneg z]

/-- Stein for d: E[Z d(Y)] = s E[d′(Y)]. -/
private lemma stein_d (μ s : ℝ) :
    ∫ z, z * d (μ + s * z) ∂γ = s * ∫ z, -2 * Real.tanh (μ + s * z) * d (μ + s * z) ∂γ := by
  rw [← integral_const_mul]
  refine stein (C := 1 + 2 * |s|) (fun z => hasDerivAt_affine hasDerivAt_d μ s z) (fun z => ?_) (fun z => ?_)
  · refine const_bound (by positivity) ?_
    rw [abs_of_nonneg (d_bounds _).1]
    linarith [(d_bounds (μ + s * z)).2, abs_nonneg s]
  · refine const_bound (by positivity) ?_
    rw [abs_mul]
    nlinarith [abs_d1_le (μ + s * z), abs_nonneg s]

/-- Stein for z d: E[Z² d(Y)] = E d(Y) + s E[d′(Y) Z]. -/
private lemma stein_zd (μ s : ℝ) :
    ∫ z, z * (z * d (μ + s * z)) ∂γ =
      (∫ z, d (μ + s * z) ∂γ) + s * ∫ z, -2 * Real.tanh (μ + s * z) * d (μ + s * z) * z ∂γ := by
  rw [← integral_const_mul, ← integral_add (integrable_d μ s) ((integrable_d1z μ s).const_mul s)]
  refine (stein (C := 1 + 2 * |s|) (fun z => (hasDerivAt_id z).mul (hasDerivAt_affine hasDerivAt_d μ s z))
    (fun z => ?_) (fun z => ?_)).trans (integral_congr_ae (Filter.Eventually.of_forall fun z => ?_))
  · refine poly_bound (by positivity) ?_
    change |z * d (μ + s * z)| ≤ _
    rw [abs_mul, abs_of_nonneg (d_bounds _).1]
    nlinarith [abs_nonneg z, (d_bounds (μ + s * z)).2, (d_bounds (μ + s * z)).1, abs_nonneg s]
  · refine poly_bound (by positivity) ?_
    simp only [id, one_mul]
    refine (abs_add_le _ _).trans ?_
    rw [abs_of_nonneg (d_bounds _).1, abs_mul, abs_mul]
    nlinarith [abs_d1_le (μ + s * z), abs_nonneg z, abs_nonneg s, (d_bounds (μ + s * z)).2,
      mul_nonneg (abs_nonneg s) (abs_nonneg z), mul_le_mul_of_nonneg_left (abs_d1_le (μ + s * z))
        (mul_nonneg (abs_nonneg s) (abs_nonneg z))]
  · simp only [id]
    ring

/-- Stein for d′: E[d′(Y) Z] = s E[d″(Y)]. -/
private lemma stein_d1 (μ s : ℝ) :
    ∫ z, -2 * Real.tanh (μ + s * z) * d (μ + s * z) * z ∂γ = s * ∫ z, d2 (μ + s * z) ∂γ := by
  rw [← integral_const_mul]
  refine (integral_congr_ae (Filter.Eventually.of_forall fun z => mul_comm _ z)).trans
    (stein (C := 2 + 6 * |s|) (fun z => hasDerivAt_affine hasDerivAt_d1 μ s z) (fun z => ?_) (fun z => ?_))
  · exact const_bound (by positivity) ((abs_d1_le _).trans (by linarith [abs_nonneg s]))
  · refine const_bound (by positivity) ?_
    rw [abs_mul]
    nlinarith [abs_d2_le (μ + s * z), abs_nonneg s, abs_nonneg (d2 (μ + s * z))]

/-- E[Z d(μ + sZ)] ≤ 0 for μ, s ≥ 0, by reflection. -/
private lemma first_moment_nonpos {μ s : ℝ} (hμ : 0 ≤ μ) (hs : 0 ≤ s) : ∫ z, z * d (μ + s * z) ∂γ ≤ 0 := by
  have hr : ∫ z, z * d (μ + s * z) ∂γ = -∫ z, z * d (μ + -s * z) ∂γ := by
    rw [← integral_neg]
    exact integral_reflect fun z => by ring_nf
  have hp : ∫ z, z * (d (μ + s * z) - d (μ + -s * z)) ∂γ ≤ 0 := by
    refine integral_nonpos fun z => ?_
    rcases le_total 0 z with hz | hz
    · have hsz := mul_nonneg hs hz
      have := d_anti (x := μ + -s * z) (y := μ + s * z) (by
        rw [abs_of_nonneg (by linarith : 0 ≤ μ + s * z), abs_le]
        constructor <;> linarith)
      exact mul_nonpos_of_nonneg_of_nonpos hz (by linarith)
    · have hsz := mul_nonpos_of_nonneg_of_nonpos hs hz
      have := d_anti (x := μ + s * z) (y := μ + -s * z) (by
        rw [abs_of_nonneg (by linarith : 0 ≤ μ + -s * z), abs_le]
        constructor <;> linarith)
      exact mul_nonpos_of_nonpos_of_nonneg hz (by linarith)
  simp only [mul_sub] at hp
  rw [integral_sub (integrable_zd μ s) (integrable_zd μ (-s))] at hp
  linarith

/-- The curvature bound (1 + 2s²) E[d′(Y) Z] ≥ −2s E d(Y) for μ, s ≥ 0 (k_v ≥ −k/(1 + 2v)). -/
private lemma curvature {μ s : ℝ} (hμ : 0 ≤ μ) (hs : 0 ≤ s) :
    -2 * s * ∫ z, d (μ + s * z) ∂γ ≤
      (1 + 2 * s ^ 2) * ∫ z, -2 * Real.tanh (μ + s * z) * d (μ + s * z) * z ∂γ := by
  have hp : ∫ z, (-2 * Real.tanh μ * (z * d (μ + s * z)) - 2 * s * (z * (z * d (μ + s * z)))) ∂γ ≤
      ∫ z, -2 * Real.tanh (μ + s * z) * d (μ + s * z) * z ∂γ := by
    refine integral_mono (((integrable_zd μ s).const_mul _).sub ((integrable_zzd μ s).const_mul _))
      (integrable_d1z μ s) fun z => ?_
    have hl : z * (Real.tanh (μ + s * z) - Real.tanh μ) ≤ s * z ^ 2 := by
      have h := tanh_lipschitz (μ + s * z) μ
      rw [show μ + s * z - μ = s * z by ring, abs_mul, abs_of_nonneg hs] at h
      calc z * (Real.tanh (μ + s * z) - Real.tanh μ) ≤ |z| * |Real.tanh (μ + s * z) - Real.tanh μ| := by
            rw [← abs_mul]
            exact le_abs_self _
        _ ≤ |z| * (s * |z|) := mul_le_mul_of_nonneg_left h (abs_nonneg z)
        _ = s * z ^ 2 := by
          rw [← sq_abs z]
          ring
    nlinarith [mul_le_mul_of_nonneg_right hl (d_bounds (μ + s * z)).1]
  rw [integral_sub ((integrable_zd μ s).const_mul _) ((integrable_zzd μ s).const_mul _), integral_const_mul,
    integral_const_mul, stein_zd] at hp
  have h1 := first_moment_nonpos hμ hs
  have ht : 0 ≤ Real.tanh μ := Real.tanh_zero ▸ tanh_mono hμ
  nlinarith [mul_nonneg ht (neg_nonneg.mpr h1)]

/-- Differentiation in μ of E f(μ + sZ) for a bounded f with bounded continuous derivative. -/
private lemma hasDerivAt_smooth {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) (hc : Continuous f')
    {B : ℝ} (hfb : ∀ x, |f x| ≤ B) (hf'b : ∀ x, |f' x| ≤ B) (s μ : ℝ) :
    HasDerivAt (fun μ => ∫ z, f (μ + s * z) ∂γ) (∫ z, f' (μ + s * z) ∂γ) μ := by
  have hfc : Continuous f := continuous_iff_continuousAt.2 fun x => (hf x).continuousAt
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (bound := fun _ => B) Filter.univ_mem
    (Filter.Eventually.of_forall fun t => (hfc.comp (by fun_prop : Continuous fun z => t + s * z)).aestronglyMeasurable)
    (integrable_bounded (hfc.comp (by fun_prop : Continuous fun z => μ + s * z)).aestronglyMeasurable
      fun z => hfb _)
    (hc.comp (by fun_prop : Continuous fun z => μ + s * z)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z t _ => by simpa only [Real.norm_eq_abs] using hf'b _) (integrable_const B)
    (Filter.Eventually.of_forall fun z t _ => (hf (t + s * z)).comp_add_const t (s * z))).2

/-- A function vanishing at 0 with nonnegative derivative on (0, ∞) is nonnegative on [0, ∞). -/
private lemma nonneg_of_hasDerivAt {f f' : ℝ → ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) (h0 : f 0 = 0)
    (hd : ∀ x, 0 < x → 0 ≤ f' x) {μ : ℝ} (hμ : 0 ≤ μ) : 0 ≤ f μ := by
  rcases hμ.eq_or_lt with rfl | hpos
  · rw [h0]
  obtain ⟨c, hc, hfc⟩ := exists_hasDerivAt_eq_slope f f' hpos
    (continuous_iff_continuousAt.2 fun x => (hf x).continuousAt).continuousOn fun x _ => hf x
  rw [h0, sub_zero, sub_zero] at hfc
  have h := mul_nonneg (hfc ▸ hd c hc.1) hpos.le
  rwa [div_mul_cancel₀ _ hpos.ne'] at h

theorem smoothing_facts : SmoothingFacts := by
  intro μ v hv
  have hs : 0 < Real.sqrt v := Real.sqrt_pos.mpr hv
  have hss : Real.sqrt v ^ 2 = v := Real.sq_sqrt hv.le
  have hr (μ z : ℝ) : -μ + Real.sqrt v * -z = -(μ + Real.sqrt v * z) := by ring
  have kS_neg (μ : ℝ) : kS (-μ) v = kS μ v := integral_reflect fun z => by rw [hr, d_neg]
  have kMu_neg (μ : ℝ) : kMu (-μ) v = -kMu μ v := by
    rw [kMu, kMu, ← integral_neg]
    refine integral_reflect fun z => ?_
    rw [hr, Real.tanh_neg, d_neg]
    ring
  have kV_neg (μ : ℝ) : kV (-μ) v = kV μ v := by
    rw [kV, kV]
    congr 1
    refine integral_reflect fun z => ?_
    rw [hr, Real.tanh_neg, d_neg]
    ring
  have mS_neg (μ : ℝ) : mS (-μ) v = -mS μ v := by
    rw [mS, mS, ← integral_neg]
    exact integral_reflect fun z => by rw [hr, Real.tanh_neg]
  have mV_neg (μ : ℝ) : mV (-μ) v = -mV μ v := by
    rw [mV, mV, ← neg_div, ← integral_neg]
    congr 1
    refine integral_reflect fun z => ?_
    rw [hr, d_neg]
    ring
  have hmV (μ : ℝ) : mV μ v = kMu μ v / 2 := by
    rw [mV, integral_congr_ae (Filter.Eventually.of_forall fun z => mul_comm _ z), stein_d, kMu]
    field_simp
  have hkV (μ : ℝ) : 2 * kV μ v = ∫ z, d2 (μ + Real.sqrt v * z) ∂γ := by
    rw [kV, stein_d1]
    field_simp
  have hcurv (μ : ℝ) (hμ : 0 ≤ μ) : 0 ≤ kV μ v + kS μ v / (1 + 2 * v) := by
    have h := curvature hμ hs.le
    rw [hss] at h
    rw [kV, kS, div_add_div _ _ (by positivity) (by positivity), le_div_iff₀ (by positivity)]
    nlinarith
  have hkMu (μ : ℝ) (hμ : 0 ≤ μ) : kMu μ v ≤ 0 := by
    have h := first_moment_nonpos hμ hs.le
    rw [stein_d] at h
    exact nonpos_of_mul_nonpos_right h hs
  have hm (μ : ℝ) : HasDerivAt (fun μ => mS μ v) (kS μ v) μ :=
    hasDerivAt_smooth hasDerivAt_tanh continuous_d (fun x => (Real.abs_tanh_lt_one x).le)
      (fun x => by
        rw [abs_of_nonneg (d_bounds x).1]
        exact (d_bounds x).2) _ μ
  have hk (μ : ℝ) : HasDerivAt (fun μ => kS μ v) (kMu μ v) μ :=
    hasDerivAt_smooth hasDerivAt_d (by fun_prop)
      (fun x => by
        rw [abs_of_nonneg (d_bounds x).1]
        linarith [(d_bounds x).2]) abs_d1_le _ μ
  have hkm (μ : ℝ) : HasDerivAt (fun μ => kMu μ v) (∫ z, d2 (μ + Real.sqrt v * z) ∂γ) μ :=
    hasDerivAt_smooth hasDerivAt_d1 (by
      unfold d2
      fun_prop)
      (fun x => (abs_d1_le x).trans (by norm_num)) abs_d2_le _ μ
  have hkMu0 : kMu 0 v = 0 := by
    have h := kMu_neg 0
    rw [neg_zero] at h
    linarith
  have hmS0 : mS 0 v = 0 := by
    have h := mS_neg 0
    rw [neg_zero] at h
    linarith
  refine ⟨?_, ?_, kS_neg μ, kMu_neg μ, kV_neg μ, mS_neg μ, mV_neg μ, fun hμ => ⟨hkMu μ hμ, ?_, ?_⟩⟩
  · rw [kS, integral_pos_iff_support_of_nonneg (fun z => (d_bounds _).1) (integrable_d μ _),
      Set.eq_univ_of_forall fun z => Function.mem_support.mpr (d_pos _).ne', measure_univ]
    exact zero_lt_one
  · rcases le_total 0 μ with hμ | hμ
    · exact hcurv μ hμ
    · simpa only [kV_neg, kS_neg, neg_neg] using hcurv (-μ) (neg_nonneg.mpr hμ)
  · have h := nonneg_of_hasDerivAt (fun μ => (hm μ).sub ((hasDerivAt_id μ).mul (hk μ)))
      (by simp [hmS0]) (fun x hx => by
        simp only [id, one_mul]
        nlinarith [hkMu x hx.le]) hμ
    simp only [Pi.sub_apply, Pi.mul_apply, id] at h
    linarith
  · have h := nonneg_of_hasDerivAt (fun μ => ((hkm μ).const_mul (1 + 2 * v)).add ((hm μ).const_mul 2))
      (by simp [hkMu0, hmS0]) (fun x hx => by
        rw [← hkV]
        have h := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 * (1 + 2 * v)) (hcurv x hx.le)
        have e : 2 * (1 + 2 * v) * (kV x v + kS x v / (1 + 2 * v)) = (1 + 2 * v) * (2 * kV x v) + 2 * kS x v := by
          field_simp
        linarith) hμ
    rw [hmV, show kMu μ v / 2 + mS μ v / (1 + 2 * v) =
      ((1 + 2 * v) * kMu μ v + 2 * mS μ v) / (2 * (1 + 2 * v)) by field_simp]
    positivity

end TensorEngine.LearningRateTransfer.Instance.Window
