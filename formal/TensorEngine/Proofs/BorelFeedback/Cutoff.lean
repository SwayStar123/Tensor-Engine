import TensorEngine.Proofs.BorelFeedback.EnvelopeAlgebra

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments)

variable {d e l : ℕ} {ν : Measure (Row d)} {θ : Row l}

/-- Split the local oscillation at radius √δ from the polynomial tail beyond 1 / √δ. -/
def cutoff {d e : ℕ} (A : Row d →L[ℝ] Row e) (C : ℝ) (p : ℕ) (D : ℝ → Row d → ℝ)
    (δ : ℝ) (u : Row d) : ℝ :=
  D (Real.sqrt δ) u +
    if (Real.sqrt δ)⁻¹ < ‖u‖ then 2 * C * (2 + ‖A‖) ^ p * (1 + ‖u‖) ^ p else 0

/-- The moving tail cutoff contributes a uniformly dominated term of vanishing mean. -/
lemma cutoff_envelope {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (hm : PolyMoments ν) (h : Oscillation ν A θ F r₀ C p N D) :
    Envelope ν (min (r₀ ^ 2) 1) (cutoff A C p D) := by
  let r₁ := min (r₀ ^ 2) 1
  have hr₁ : 0 < r₁ := lt_min (pow_pos h.envelope.positive _) zero_lt_one
  have hSqrtLim : Tendsto Real.sqrt (𝓝[Set.Ioi 0] 0) (𝓝[Set.Ioi 0] 0) := by
    apply tendsto_nhdsWithin_iff.2
    refine ⟨?_, ?_⟩
    · simpa using (Real.continuous_sqrt.tendsto 0).mono_left nhdsWithin_le_nhds
    · have hδ : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
      exact hδ.mono (fun _ hr => Real.sqrt_pos.mpr hr)
  have hSqrtPos {δ : ℝ} (hδ : 0 < δ) (hδ₁ : δ ≤ r₁) :
      0 < Real.sqrt δ ∧ Real.sqrt δ ≤ r₀ := by
    refine ⟨Real.sqrt_pos.mpr hδ, ?_⟩
    simpa only [Real.sqrt_sq h.envelope.positive.le] using
      Real.sqrt_le_sqrt (hδ₁.trans (min_le_left _ _))
  have e₁ : Envelope ν r₁ (fun δ u => D (Real.sqrt δ) u) := by
    obtain ⟨C', p', hb⟩ := h.envelope.bound
    exact ⟨hr₁, ⟨C', p', fun _ hδ hδ₁ => hb _ (hSqrtPos hδ hδ₁).1 (hSqrtPos hδ hδ₁).2⟩,
      fun _ hδ hδ₁ => h.envelope.integrable _ (hSqrtPos hδ hδ₁).1 (hSqrtPos hδ hδ₁).2,
      h.envelope.vanishes.comp hSqrtLim⟩
  have hC : 0 ≤ C := by
    have h0 := h.growth 0 0 θ (by simpa using h.envelope.positive.le)
    simp only [norm_zero, add_zero, one_pow, mul_one] at h0
    exact (abs_nonneg _).trans h0
  let C' := 2 * C * (2 + ‖A‖)^p
  let W : Row d → ℝ := fun u => C' * (1 + ‖u‖)^p
  let T : ℝ → Row d → ℝ := fun δ u => if (Real.sqrt δ)⁻¹ < ‖u‖ then W u else 0
  have hCW : 0 ≤ C' := by
    dsimp [C']
    positivity
  have hWₘ : Measurable W := ((continuous_const.mul ((continuous_const.add continuous_norm).pow p))).measurable
  have hWi : Integrable W ν := (hm p).const_mul _
  have hW₀ (u : Row d) : 0 ≤ W u := by
    dsimp [W]
    positivity
  have hTm (δ : ℝ) : Measurable (T δ) :=
    hWₘ.ite (measurableSet_lt measurable_const continuous_norm.measurable) measurable_const
  have hTb (δ : ℝ) (u : Row d) : 0 ≤ T δ u ∧ T δ u ≤ W u := by
    unfold T
    split_ifs
    · exact ⟨hW₀ _, le_rfl⟩
    · exact ⟨le_rfl, hW₀ _⟩
  have hTailLim : Tendsto (fun δ => ∫ u, T δ u ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
    have hInv : Tendsto (fun δ => (Real.sqrt δ)⁻¹) (𝓝[Set.Ioi 0] 0) atTop :=
      tendsto_inv_nhdsGT_zero.comp hSqrtLim
    have hPoint (u : Row d) : Tendsto (fun δ => T δ u) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [(tendsto_atTop.1 hInv) ‖u‖] with δ hδ
      simp [T, not_lt_of_ge hδ]
    simpa only [integral_zero] using tendsto_integral_filter_of_dominated_convergence (f := fun _ => 0)
      W (Eventually.of_forall fun δ => (hTm δ).aestronglyMeasurable)
      (Eventually.of_forall fun δ => ae_of_all _ fun u =>
        (Real.norm_of_nonneg (hTb δ u).1).trans_le (hTb δ u).2)
      hWi (ae_of_all _ hPoint)
  have e₂ : Envelope ν r₁ T :=
    ⟨hr₁, ⟨C', p, fun δ _ _ => ⟨hTm δ, hTb δ⟩⟩, fun δ _ _ =>
      hWi.mono' (hTm δ).aestronglyMeasurable
        (ae_of_all _ fun u => (Real.norm_of_nonneg (hTb δ u).1).trans_le (hTb δ u).2),
      hTailLim⟩
  unfold cutoff
  simpa only [r₁, T, W, C', min_self, abs_one, one_mul] using envelope_linear e₁ e₂ 1 1

/-- On the small-row set apply oscillation; on its complement use the joint growth bound. -/
lemma cutoff_pointwise {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D) :
    ∀ δ, 0 < δ → δ ≤ min (r₀ ^ 2) 1 → ∀ u ∉ N, ∀ B : Row d →L[ℝ] Row e,
      ‖B - A‖ ≤ δ → ∀ t, ‖t - θ‖ ≤ δ → |F ((u,B u),t) - F ((u,A u),θ)| ≤ cutoff A C p D δ u := by
  intro δ hδ hδm u huN B hB t ht
  have hs : 0 < Real.sqrt δ := Real.sqrt_pos.mpr hδ
  have hs₀ : Real.sqrt δ ≤ r₀ := by
    simpa only [Real.sqrt_sq h.envelope.positive.le] using
      Real.sqrt_le_sqrt (hδm.trans (min_le_left _ _))
  have hδ₁ := hδm.trans (min_le_right (r₀ ^ 2) 1)
  have hs₁ : Real.sqrt δ ≤ 1 := by simpa using Real.sqrt_le_sqrt hδ₁
  have hδs : δ ≤ Real.sqrt δ := by
    calc
      δ = Real.sqrt δ * Real.sqrt δ := (Real.mul_self_sqrt hδ.le).symm
      _ ≤ Real.sqrt δ := mul_le_of_le_one_right hs.le hs₁
  have htr : ‖t - θ‖ ≤ r₀ := ht.trans (hδs.trans hs₀)
  by_cases htail : (Real.sqrt δ)⁻¹ < ‖u‖
  · have hC : 0 ≤ C := by
      have hh := h.growth 0 0 θ (by simpa using h.envelope.positive.le)
      simp only [norm_zero, add_zero, one_pow, mul_one] at hh
      exact (abs_nonneg _).trans hh
    have hBn : ‖B‖ ≤ ‖A‖ + 1 := by
      calc
        ‖B‖ = ‖(B - A) + A‖ := by rw [sub_add_cancel]
        _ ≤ ‖B - A‖ + ‖A‖ := norm_add_le _ _
        _ ≤ ‖A‖ + 1 := by linarith [hB.trans hδ₁]
    have hBu : ‖B u‖ ≤ (‖A‖ + 1) * ‖u‖ :=
      (B.le_opNorm u).trans (mul_le_mul_of_nonneg_right hBn (norm_nonneg _))
    have hAu : ‖A u‖ ≤ (‖A‖ + 1) * ‖u‖ :=
      (A.le_opNorm u).trans (mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _))
    let R := (2 + ‖A‖) * (1 + ‖u‖)
    have hg (v : Row e) (hv : ‖v‖ ≤ (‖A‖ + 1) * ‖u‖) :
        (1 + ‖u‖ + ‖v‖) ^ p ≤ R ^ p := by
      apply pow_le_pow_left₀ (by positivity)
      dsimp [R]
      nlinarith [norm_nonneg A]
    have h1 := (h.growth u (B u) t htr).trans (mul_le_mul_of_nonneg_left (hg _ hBu) hC)
    have h2 := (h.growth u (A u) θ (by simpa using h.envelope.positive.le)).trans
      (mul_le_mul_of_nonneg_left (hg _ hAu) hC)
    obtain ⟨C', p', hb⟩ := h.envelope.bound
    have hD : 0 ≤ D (Real.sqrt δ) u := ((hb _ hs hs₀).2 u).1
    simp only [cutoff, htail, ite_true]
    calc
      |F ((u,B u),t) - F ((u,A u),θ)| ≤ |F ((u,B u),t)| + |F ((u,A u),θ)| := abs_sub _ _
      _ ≤ C * R^p + C * R^p := add_le_add h1 h2
      _ = 2 * C * (2 + ‖A‖)^p * (1 + ‖u‖)^p := by
        dsimp [R]
        rw [mul_pow]
        ring
      _ ≤ _ := le_add_of_nonneg_left hD
  · have hin : ‖u‖ ≤ (Real.sqrt δ)⁻¹ := le_of_not_gt htail
    have hdiff : ‖B u - A u‖ ≤ Real.sqrt δ := by
      calc
        ‖B u - A u‖ = ‖(B - A) u‖ := rfl
        _ ≤ ‖B - A‖ * ‖u‖ := (B - A).le_opNorm u
        _ ≤ δ * (Real.sqrt δ)⁻¹ :=
          mul_le_mul hB hin (norm_nonneg _) hδ.le
        _ = (Real.sqrt δ * Real.sqrt δ) * (Real.sqrt δ)⁻¹ :=
          congrArg (fun x : ℝ => x * (Real.sqrt δ)⁻¹) (Real.mul_self_sqrt hδ.le).symm
        _ = Real.sqrt δ := by rw [mul_assoc, mul_inv_cancel₀ hs.ne', mul_one]
    simp only [cutoff, htail, ite_false, add_zero]
    exact h.osc _ hs hs₀ u huN (B u) t hdiff (ht.trans hδs)

lemma cutoff_bound {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (hm : PolyMoments ν) (h : Oscillation ν A θ F r₀ C p N D) :
    Envelope ν (min (r₀ ^ 2) 1) (cutoff A C p D) ∧
    ∀ δ, 0 < δ → δ ≤ min (r₀ ^ 2) 1 → ∀ u ∉ N, ∀ B : Row d →L[ℝ] Row e,
      ‖B - A‖ ≤ δ → ∀ t, ‖t - θ‖ ≤ δ → |F ((u,B u),t) - F ((u,A u),θ)| ≤ cutoff A C p D δ u :=
  ⟨cutoff_envelope hm h, cutoff_pointwise h⟩

lemma cutoff_comp_growth {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D)
    (B : Row l → (Row d →L[ℝ] Row e)) (hB : Measurable B) (hc : ContinuousAt B θ) :
    LocalPoly (fun x => F ((x.1,B x.2 x.1),x.2)) θ := by
  have hap : Continuous (fun x : (Row d →L[ℝ] Row e) × Row d => x.1 x.2) :=
    continuous_fst.clm_apply continuous_snd
  have hm : Measurable (fun x : Row d × Row l => B x.2 x.1) :=
    hap.measurable.comp ((hB.comp measurable_snd).prodMk measurable_fst)
  obtain ⟨r, hr, hb⟩ := Metric.continuousAt_iff.1 hc 1 zero_lt_one
  let r₁ := min r₀ (r / 2)
  have hr₁ : 0 < r₁ := lt_min h.envelope.positive (half_pos hr)
  have hC : 0 ≤ C := by
    have h0 := h.growth 0 0 θ (by simpa using h.envelope.positive.le)
    simp only [norm_zero, add_zero, one_pow, mul_one] at h0
    exact (abs_nonneg _).trans h0
  refine ⟨h.measurable.comp ((measurable_fst.prodMk hm).prodMk measurable_snd),
    r₁, hr₁, C * (2 + ‖B θ‖)^p, p, ?_⟩
  intro u t ht
  have htr : dist t θ < r := by
    rw [dist_eq_norm]
    exact (ht.trans (min_le_right _ _)).trans_lt (half_lt_self hr)
  have hbt := hb htr
  rw [dist_eq_norm] at hbt
  have hn : ‖B t‖ ≤ ‖B θ‖ + 1 := by
    calc
      ‖B t‖ = ‖(B t - B θ) + B θ‖ := by rw [sub_add_cancel]
      _ ≤ ‖B t - B θ‖ + ‖B θ‖ := norm_add_le _ _
      _ ≤ _ := by linarith
  have hBu := ((B t).le_opNorm u).trans (mul_le_mul_of_nonneg_right hn (norm_nonneg _))
  have hW : 1 + ‖u‖ + ‖B t u‖ ≤ (2 + ‖B θ‖) * (1 + ‖u‖) := by
    nlinarith [norm_nonneg (B θ)]
  calc
    |F ((u,B t u),t)| ≤ C * (1 + ‖u‖ + ‖B t u‖)^p := h.growth _ _ _ (ht.trans (min_le_left _ _))
    _ ≤ C * ((2 + ‖B θ‖) * (1 + ‖u‖))^p :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hW p) hC
    _ = _ := by rw [mul_pow, mul_assoc]

lemma cutoff_comp_envelope {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D) (hm : PolyMoments ν)
    (B : Row l → (Row d →L[ℝ] Row e)) (hc : ContinuousAt B θ) (heq : B θ = A) :
    ∃ r₁ D', Envelope ν r₁ D' ∧ MeasurableSet N ∧ ν N = 0 ∧
      ∀ r, 0 < r → r ≤ r₁ → ∀ u ∉ N, ∀ t, ‖t - θ‖ ≤ r →
        |F ((u,B t u),t) - F ((u,A u),θ)| ≤ D' r u := by
  let V (r : ℝ) : Set ℝ := (fun t => ‖B t - A‖) '' {t | ‖t - θ‖ ≤ r}
  let η (r : ℝ) := max r (sSup (V r))
  have hV (r : ℝ) (hr : 0 ≤ r) : (V r).Nonempty :=
    ⟨‖B θ - A‖, ⟨θ, by simpa using hr, rfl⟩⟩
  have hLoc (ε : ℝ) (he : 0 < ε) :
      ∃ s > 0, ∀ r ≤ s, ∀ y ∈ V r, y ≤ ε := by
    obtain ⟨σ, hs, hb⟩ := Metric.continuousAt_iff.1 hc ε he
    refine ⟨σ/2, half_pos hs, ?_⟩
    rintro r hr y ⟨t, ht, rfl⟩
    have hdist : dist t θ < σ := by
      rw [dist_eq_norm]
      exact (ht.trans hr).trans_lt (half_lt_self hs)
    simpa only [dist_eq_norm, heq] using (hb hdist).le
  let M := min (r₀^2) 1
  have hM : 0 < M := lt_min (pow_pos h.envelope.positive _) zero_lt_one
  obtain ⟨s, hs, hnear⟩ := hLoc M hM
  let r₁ := min s M
  have hr₁ : 0 < r₁ := lt_min hs hM
  have hη₁ (r : ℝ) (hr : 0 < r) (hr' : r ≤ r₁) : 0 < η r ∧ η r ≤ M := by
    exact ⟨hr.trans_le (le_max_left _ _), max_le (hr'.trans (min_le_right _ _))
      (csSup_le (hV r hr.le) (hnear r (hr'.trans (min_le_left _ _))))⟩
  have hηt : Tendsto η (𝓝[Set.Ioi 0] 0) (𝓝[Set.Ioi 0] 0) := by
    have hpos : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
    refine tendsto_nhdsWithin_iff.2 ⟨tendsto_order.2 ⟨?_, ?_⟩, ?_⟩
    · intro a ha
      exact hpos.mono fun r hr => (ha.trans hr).trans_le (le_max_left _ _)
    · intro a ha
      obtain ⟨s', hs', hnear'⟩ := hLoc (a/2) (half_pos ha)
      have htiny : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ min s' (a/2) :=
        nhdsWithin_le_nhds (Iic_mem_nhds (lt_min hs' (half_pos ha)))
      filter_upwards [hpos, htiny] with r hr hrr
      exact (max_le (hrr.trans (min_le_right _ _))
        (csSup_le (hV r hr.le) (hnear' r (hrr.trans (min_le_left _ _))))).trans_lt (half_lt_self ha)
    · exact hpos.mono fun _ hr => hr.trans_le (le_max_left _ _)
  let D' := fun r => cutoff A C p D (η r)
  have hE := cutoff_envelope hm h
  have hE' : Envelope ν r₁ D' := by
    obtain ⟨C', p', hb⟩ := hE.bound
    exact ⟨hr₁, ⟨C', p', fun r hr hrr => hb _ (hη₁ r hr hrr).1 (hη₁ r hr hrr).2⟩,
      fun r hr hrr => hE.integrable _ (hη₁ r hr hrr).1 (hη₁ r hr hrr).2,
      hE.vanishes.comp hηt⟩
  refine ⟨r₁, D', hE', h.nullMeas, h.null, ?_⟩
  intro r hr hrr u hu t ht
  have hupp : BddAbove (V r) := ⟨M, hnear r (hrr.trans (min_le_left _ _))⟩
  have hB : ‖B t - A‖ ≤ η r :=
    (le_csSup hupp (Set.mem_image_of_mem _ ht)).trans (le_max_right _ _)
  exact cutoff_pointwise h (η r) (hη₁ r hr hrr).1 (hη₁ r hr hrr).2 u hu (B t) hB t
    (ht.trans (le_max_left _ _))

lemma h1_of_cutoff {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D) (hm : PolyMoments ν)
    (B : Row l → (Row d →L[ℝ] Row e)) (hB : Measurable B) (hcont : ContinuousAt B θ) (heq : B θ = A) :
    H1 ν θ (fun x => F ((x.1,B x.2 x.1),x.2)) := by
  refine ⟨cutoff_comp_growth h B hB hcont, ?_⟩
  obtain ⟨r, D', he, hN, h0, hbound⟩ := cutoff_comp_envelope h hm B hcont heq
  exact ⟨r, D', he, N, hN, h0, by simpa only [heq] using hbound⟩

/-- The cutoff controls linear perturbations and Borel families continuous at the center. -/
theorem borel_feedback_cutoff {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (hm : PolyMoments ν) (h : Oscillation ν A θ F r₀ C p N D) :
    (Envelope ν (min (r₀ ^ 2) 1) (cutoff A C p D) ∧
    ∀ δ, 0 < δ → δ ≤ min (r₀ ^ 2) 1 → ∀ u ∉ N, ∀ B : Row d →L[ℝ] Row e,
      ‖B - A‖ ≤ δ → ∀ t, ‖t - θ‖ ≤ δ → |F ((u,B u),t) - F ((u,A u),θ)| ≤ cutoff A C p D δ u) ∧
    ∀ B : Row l → (Row d →L[ℝ] Row e), Measurable B → ContinuousAt B θ → B θ = A →
      H1 ν θ (fun x => F ((x.1,B x.2 x.1),x.2)) :=
  ⟨cutoff_bound hm h, h1_of_cutoff h hm⟩

end TensorEngine.BorelFeedback
