import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Spec

/-! The pointwise monotonicity criterion (p4b §2.3): from `SmoothingFacts`, the gate signs at s give F ≥ 0 and
F′ ≥ 𝒩 F / (J(1 + 2e + 2J²)) (`criterion : SmoothingFacts → CriterionStatement`). -/

open MeasureTheory ProbabilityTheory Set

noncomputable section

attribute [local fun_prop] TensorEngine.LearningRateTransfer.Instance.continuous_tanh
  TensorEngine.LearningRateTransfer.Instance.continuous_d TensorEngine.LearningRateTransfer.Instance.continuous_H

namespace TensorEngine.LearningRateTransfer.Instance.Window

/-- The criterion at one outer point h ≥ 0, with the smoothings as abstract reals: F_h ≥ 0 and F_h′ ≥ 𝒩 F_h /
    (J(1 + 2e + 2J²)), with μ = C h / q, μ′ = C′ h / q and v′ = e′ + 2 J J′ d². -/
lemma criterion_core {s σ e C C' D D' q J J' N dh t h v kS kMu kV mS mV : ℝ}
    (hs : 0 < s) (hC : 0 < C) (hC' : C' ≤ 0) (hD : 0 ≤ D) (hB : 0 ≤ C' * D - C * D') (hq : 0 < q)
    (he : 0 ≤ e) (hσ : 0 ≤ σ) (hJ : J = s * (C + D)) (hJ' : J' = C + D + s * (C' + D'))
    (hN : N = J' * (1 + 2 * σ) - J * e) (hN0 : 0 < N) (hv : v = σ + J ^ 2 * dh ^ 2)
    (hd0 : 0 ≤ dh) (hd1 : dh ≤ 1) (hh : 0 ≤ h) (ht : 0 ≤ t) (hkS : 0 < kS) (hkMu : kMu ≤ 0)
    (hmS : C / q * h * kS ≤ mS) (hkV : 0 ≤ kV + kS / (1 + 2 * v)) (hmV : 0 ≤ mV + mS / (1 + 2 * v)) :
    0 ≤ J * dh * kS + s * t * mS ∧
      N / (J * (1 + 2 * σ + 2 * J ^ 2)) * (J * dh * kS + s * t * mS) ≤
        J' * dh * kS + J * dh * (C' / q * h * kMu + (e + 2 * J * J' * dh ^ 2) * kV) + t * mS +
          s * t * (C' / q * h * kS + (e + 2 * J * J' * dh ^ 2) * mV) := by
  have hCD : 0 < C + D := by linarith
  have hJ0 : 0 < J := hJ ▸ mul_pos hs hCD
  have hJ'0 : 0 < J' := by
    by_contra hneg
    nlinarith [mul_nonneg hJ0.le he]
  have hv' : 0 ≤ e + 2 * J * J' * dh ^ 2 := by positivity
  have hw : 0 < 1 + 2 * v := by nlinarith [sq_nonneg (J * dh)]
  have hμ : 0 ≤ C / q * h := by positivity
  have hμ' : C' / q * h ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (div_nonpos_of_nonpos_of_nonneg hC' hq.le) hh
  have hmS0 : 0 ≤ mS := (mul_nonneg hμ hkS.le).trans hmS
  have hF : 0 ≤ J * dh * kS + s * t * mS := by positivity
  -- Rate: N / (J(1 + 2v)) = J′/J − v′/(1 + 2v), bounded below by the stated constant since d² ≤ 1.
  have hrate : N / (J * (1 + 2 * σ + 2 * J ^ 2)) ≤ N / (J * (1 + 2 * v)) := by
    apply div_le_div_of_nonneg_left hN0.le (by positivity)
    rw [hv]
    nlinarith [mul_le_mul_of_nonneg_left (pow_le_one₀ hd0 hd1 : dh ^ 2 ≤ 1) (sq_nonneg J)]
  -- The excess of the slope over the rate times F_h splits into four nonnegative parts.
  have hsplit : J' * dh * kS + J * dh * (C' / q * h * kMu + (e + 2 * J * J' * dh ^ 2) * kV) + t * mS +
        s * t * (C' / q * h * kS + (e + 2 * J * J' * dh ^ 2) * mV) -
        N / (J * (1 + 2 * v)) * (J * dh * kS + s * t * mS) =
      J * dh * (C' / q * h * kMu) + J * dh * (e + 2 * J * J' * dh ^ 2) * (kV + kS / (1 + 2 * v)) +
        s * t * (-(C' + D') / (C + D) * mS + C' / q * h * kS) +
        s * t * (e + 2 * J * J' * dh ^ 2) * (mV + mS / (1 + 2 * v)) := by
    subst hN hv hJ'
    rw [hJ] at hw ⊢
    field_simp
    ring
  have hratio : -C' / C ≤ -(C' + D') / (C + D) := by
    rw [div_le_div_iff₀ hC hCD]
    nlinarith
  have hP : 0 ≤ -(C' + D') / (C + D) * mS + C' / q * h * kS := by
    have h1 := mul_le_mul_of_nonneg_right hratio hmS0
    have h2 := mul_le_mul_of_nonneg_left hmS (div_nonneg (neg_nonneg.mpr hC') hC.le)
    have h3 : -C' / C * (C / q * h * kS) = -(C' / q * h * kS) := by
      field_simp
    linarith
  have hexcess : 0 ≤ J' * dh * kS + J * dh * (C' / q * h * kMu + (e + 2 * J * J' * dh ^ 2) * kV) + t * mS +
      s * t * (C' / q * h * kS + (e + 2 * J * J' * dh ^ 2) * mV) -
      N / (J * (1 + 2 * v)) * (J * dh * kS + s * t * mS) := by
    rw [hsplit]
    have hG := mul_nonneg (mul_nonneg hJ0.le hd0) (mul_nonneg_of_nonpos_of_nonpos hμ' hkMu)
    have hst : 0 ≤ s * t := mul_nonneg hs.le ht
    have hdv : 0 ≤ J * dh * (e + 2 * J * J' * dh ^ 2) := by positivity
    exact add_nonneg (add_nonneg (add_nonneg hG (mul_nonneg hdv hkV)) (mul_nonneg hst hP))
      (mul_nonneg (mul_nonneg hst hv') hmV)
  exact ⟨hF, (mul_le_mul_of_nonneg_right hrate hF).trans (by linarith)⟩

lemma tanh_nonneg {x : ℝ} (hx : 0 ≤ x) : 0 ≤ Real.tanh x := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_nonneg (Real.sinh_nonneg_iff.mpr hx) (Real.cosh_pos x).le

/-- The criterion at one outer point h = H x: the gate signs give F_h ≥ 0 and F_h′ ≥ 𝒩 F_h / (J(1 + 2e + 2J²)) for
    the inner Gaussian integrals F_h and F_h′ in smoothing form. -/
lemma criterion_point (hS : SmoothingFacts) {s : ℝ} (hs : 0 < s) (hC : 0 < C s) (hC' : C' s ≤ 0)
    (he : 0 ≤ eD s) (hB : 0 ≤ Bb s) (hN : 0 < Nn s) (h : ℝ) :
    0 ≤ J s * d h * kS (C s / q * h) (R s h) + s * Real.tanh h * mS (C s / q * h) (R s h) ∧
      Nn s / (J s * (1 + 2 * sigmaSq s + 2 * J s ^ 2)) *
          (J s * d h * kS (C s / q * h) (R s h) + s * Real.tanh h * mS (C s / q * h) (R s h)) ≤
        J' s * d h * kS (C s / q * h) (R s h) +
          J s * d h * (C' s / q * h * kMu (C s / q * h) (R s h) +
            (eD s + 2 * J s * J' s * d h ^ 2) * kV (C s / q * h) (R s h)) +
          Real.tanh h * mS (C s / q * h) (R s h) +
          s * Real.tanh h * (C' s / q * h * kS (C s / q * h) (R s h) +
            (eD s + 2 * J s * J' s * d h ^ 2) * mV (C s / q * h) (R s h)) := by
  have hσ := residual_variance_pos hs.ne'
  have hv := R_pos hσ h
  have hd := d_bounds h
  obtain ⟨hkS, hkV, rkS, rkMu, rkV, rmS, rmV, -⟩ := hS (C s / q * h) _ hv
  rcases le_total 0 h with hh | hh
  · obtain ⟨hkMu, hmS, hmV⟩ := (hS (C s / q * h) _ hv).2.2.2.2.2.2.2
      (mul_nonneg (div_nonneg hC.le q_pos.le) hh)
    exact criterion_core (σ := sigmaSq s) (J := J s) (J' := J' s) (N := Nn s) (v := R s h) hs hC hC' (D_bounds s).1 hB q_pos he hσ.le rfl rfl rfl hN rfl hd.1 hd.2 hh
      (tanh_nonneg hh) hkS hkMu hmS hkV hmV
  · obtain ⟨hkMu, hmS, hmV⟩ := (hS (-(C s / q * h)) _ hv).2.2.2.2.2.2.2
      (neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos (div_nonneg hC.le q_pos.le) hh))
    rw [rkMu] at hkMu
    rw [rkS, rmS] at hmS
    rw [rmV, rmS] at hmV
    have ht : 0 ≤ -Real.tanh h := by
      rw [← Real.tanh_neg]
      exact tanh_nonneg (neg_nonneg.mpr hh)
    obtain ⟨h1, h2⟩ := criterion_core (σ := sigmaSq s) (J := J s) (J' := J' s) (N := Nn s) (v := R s h) (h := -h) (t := -Real.tanh h) (mS := -mS (C s / q * h) (R s h))
      hs hC hC' (D_bounds s).1 hB q_pos he hσ.le rfl rfl rfl hN rfl hd.1 hd.2 (neg_nonneg.mpr hh) ht hkS
      hkMu (by rwa [mul_neg]) hkV hmV
    constructor
    · linarith
    · linarith

lemma integrable_affine {f : ℝ → ℝ} (hf : Continuous f) {B : ℝ} (hb : ∀ y, |f y| ≤ B) (μ v : ℝ) :
    Integrable (fun z => f (μ + Real.sqrt v * z)) γ ∧ Integrable (fun z => f (μ + Real.sqrt v * z) * z) γ := by
  have hm : AEStronglyMeasurable (fun z => f (μ + Real.sqrt v * z)) γ :=
    (hf.comp (continuous_const.add (continuous_const.mul continuous_id))).measurable.aestronglyMeasurable
  exact ⟨integrable_bounded hm fun z => hb _,
    ((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).bdd_mul hm
      (ae_of_all _ fun z => by simpa only [Real.norm_eq_abs] using hb _)⟩

/-- The inner Gaussian integral of the Stein integrand at fixed outer point, in smoothing form. -/
lemma integral_value (μ v c₁ c₂ : ℝ) :
    ∫ z, c₁ * d (μ + Real.sqrt v * z) + c₂ * Real.tanh (μ + Real.sqrt v * z) ∂γ = c₁ * kS μ v + c₂ * mS μ v := by
  obtain ⟨hA, -⟩ := integrable_affine continuous_d (fun y => by
    rw [abs_of_nonneg (d_bounds y).1]
    exact (d_bounds y).2) μ v
  obtain ⟨hT, -⟩ := integrable_affine Instance.continuous_tanh (fun y => (Real.abs_tanh_lt_one y).le) μ v
  rw [integral_add (hA.const_mul c₁) (hT.const_mul c₂), integral_const_mul, integral_const_mul]
  rfl

/-- The inner Gaussian integral of the differentiated Stein integrand, with velocity m + v′/(2√v) z. -/
lemma integral_slope (μ v v' m c₁ c₂ c₃ c₄ : ℝ) :
    ∫ z, c₁ * d (μ + Real.sqrt v * z) -
        c₂ * Real.tanh (μ + Real.sqrt v * z) * d (μ + Real.sqrt v * z) * (m + v' / (2 * Real.sqrt v) * z) +
        c₃ * Real.tanh (μ + Real.sqrt v * z) +
        c₄ * d (μ + Real.sqrt v * z) * (m + v' / (2 * Real.sqrt v) * z) ∂γ =
      c₁ * kS μ v + c₂ / 2 * (m * kMu μ v + v' * kV μ v) + c₃ * mS μ v + c₄ * (m * kS μ v + v' * mV μ v) := by
  have hdb (y : ℝ) : |d y| ≤ 1 := by
    rw [abs_of_nonneg (d_bounds y).1]
    exact (d_bounds y).2
  obtain ⟨hA, hAz⟩ := integrable_affine continuous_d hdb μ v
  obtain ⟨hT, -⟩ := integrable_affine Instance.continuous_tanh (fun y => (Real.abs_tanh_lt_one y).le) μ v
  obtain ⟨hP, hPz⟩ := integrable_affine (f := fun y => -2 * Real.tanh y * d y)
    ((continuous_const.mul Instance.continuous_tanh).mul continuous_d) (B := 2) (fun y => by
      rw [abs_mul, abs_mul, abs_neg, abs_two]
      nlinarith [(Real.abs_tanh_lt_one y).le, hdb y, abs_nonneg (Real.tanh y), abs_nonneg (d y)]) μ v
  set a := v' / (2 * Real.sqrt v)
  calc
    _ = ∫ z, c₁ * d (μ + Real.sqrt v * z) +
          c₂ / 2 * m * (-2 * Real.tanh (μ + Real.sqrt v * z) * d (μ + Real.sqrt v * z)) +
          c₂ / 2 * a * (-2 * Real.tanh (μ + Real.sqrt v * z) * d (μ + Real.sqrt v * z) * z) +
          c₃ * Real.tanh (μ + Real.sqrt v * z) + c₄ * m * d (μ + Real.sqrt v * z) +
          c₄ * a * (d (μ + Real.sqrt v * z) * z) ∂γ :=
      integral_congr_ae (ae_of_all _ fun z => by ring)
    _ = _ := by
      rw [integral_add ?_ (hAz.const_mul _), integral_add ?_ (hA.const_mul _), integral_add ?_ (hT.const_mul _),
        integral_add ?_ (hPz.const_mul _), integral_add (hA.const_mul _) (hP.const_mul _)]
      · simp only [integral_const_mul, kS, kMu, kV, mS, mV, a]
        ring
      all_goals first
        | exact (hA.const_mul _).add (hP.const_mul _)
        | exact ((hA.const_mul _).add (hP.const_mul _)).add (hPz.const_mul _)
        | exact (((hA.const_mul _).add (hP.const_mul _)).add (hPz.const_mul _)).add (hT.const_mul _)
        | exact ((((hA.const_mul _).add (hP.const_mul _)).add (hPz.const_mul _)).add (hT.const_mul _)).add
            (hA.const_mul _)

lemma integral_outerValue (s x : ℝ) :
    ∫ z, outerValue s (x, z) ∂γ =
      J s * d (H x) * kS (C s / q * H x) (R s (H x)) + s * Real.tanh (H x) * mS (C s / q * H x) (R s (H x)) :=
  integral_value (C s / q * H x) (R s (H x)) (J s * d (H x)) (s * Real.tanh (H x))

lemma integral_outerSlope (s x : ℝ) :
    ∫ z, outerSlope s (x, z) ∂γ =
      J' s * d (H x) * kS (C s / q * H x) (R s (H x)) +
        J s * d (H x) * (C' s / q * H x * kMu (C s / q * H x) (R s (H x)) +
          (eD s + 2 * J s * J' s * d (H x) ^ 2) * kV (C s / q * H x) (R s (H x))) +
        Real.tanh (H x) * mS (C s / q * H x) (R s (H x)) +
        s * Real.tanh (H x) * (C' s / q * H x * kS (C s / q * H x) (R s (H x)) +
          (eD s + 2 * J s * J' s * d (H x) ^ 2) * mV (C s / q * H x) (R s (H x))) :=
  (integral_slope (C s / q * H x) (R s (H x)) (eD s + 2 * J s * J' s * d (H x) ^ 2) (C' s / q * H x)
    (J' s * d (H x)) (2 * J s * d (H x)) (Real.tanh (H x)) (s * Real.tanh (H x))).trans (by ring)

/-- The pointwise monotonicity criterion (p4b (1)), from the smoothing facts. -/
theorem criterion (h : SmoothingFacts) : CriterionStatement := by
  intro s hs hC hC' he hB hN
  have hσ := residual_variance_pos hs.ne'
  have hiV : Integrable (outerValue s) columnLaw := by
    apply integrable_bounded (B := |J s| + |s|)
    · apply Continuous.aestronglyMeasurable
      unfold outerValue Y R
      fun_prop
    · intro w
      calc
        _ ≤ |J s| * |d (H w.1) * d (Y s w)| + |s| * |Real.tanh (H w.1) * Real.tanh (Y s w)| := by
          simpa only [outerValue, mul_assoc, abs_mul] using abs_add_le (J s * (d (H w.1) * d (Y s w)))
            (s * (Real.tanh (H w.1) * Real.tanh (Y s w)))
        _ ≤ _ := add_le_add (mul_le_of_le_one_right (abs_nonneg _) (d_pair_bound _ _))
          (mul_le_of_le_one_right (abs_nonneg _) (tanh_pair_bound _ _))
  have hiS : Integrable (outerSlope s) columnLaw := by
    have hh : Integrable (fun w : ℝ × ℝ => |H w.1|) columnLaw :=
      (((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).const_mul (Real.sqrt q)).abs.comp_fst γ
    have hz : Integrable (fun w : ℝ × ℝ => |w.2|) columnLaw :=
      ((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).abs.comp_snd γ
    have hb := (integrable_const (3 + 3 * |s|)).add
      (((hh.const_mul 4).add (hz.const_mul ((10 + 4 * |s| * (2 + 3 * |s|)) / (2 * Real.sqrt (sigmaSq s))))).const_mul
        (5 * |s|))
    refine hb.mono' ?_ (ae_of_all _ fun w => ?_)
    · apply Measurable.aestronglyMeasurable
      unfold outerSlope Y' Y R
      fun_prop
    · rw [Real.norm_eq_abs]
      refine (outerSlope_bound le_rfl w).trans ?_
      dsimp only [Pi.add_apply]
      gcongr
      exact Y'_bound hσ le_rfl le_rfl w
  have hF : F s = ∫ x, ∫ z, outerValue s (x, z) ∂γ ∂γ := (F_eq_outer s).trans (integral_prod _ hiV)
  have hF' : F' s = ∫ x, ∫ z, outerSlope s (x, z) ∂γ ∂γ := integral_prod _ hiS
  rw [hF, hF']
  constructor
  · refine integral_nonneg fun x => ?_
    show (0 : ℝ) ≤ _
    simpa only [integral_outerValue] using (criterion_point h hs hC hC' he hB hN (H x)).1
  · rw [mul_div_right_comm, ← integral_const_mul]
    refine integral_mono (hiV.integral_prod_left.const_mul _) hiS.integral_prod_left fun x => ?_
    simpa only [integral_outerValue, integral_outerSlope] using (criterion_point h hs hC hC' he hB hN (H x)).2

end TensorEngine.LearningRateTransfer.Instance.Window

#print axioms TensorEngine.LearningRateTransfer.Instance.Window.criterion
