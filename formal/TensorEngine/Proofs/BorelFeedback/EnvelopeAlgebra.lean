-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Envelope
import TensorEngine.Proofs.DepthRay.Flip

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments)

variable {d e l : ℕ} {ν : Measure (Row d)} {θ : Row l}

lemma envelope_rpow (hm : PolyMoments ν) {r₀ : ℝ} {D : ℝ → Row d → ℝ} (hD : Envelope ν r₀ D)
    (q : ℝ) (hq : 1 ≤ q) :
    Tendsto (fun r => ∫ u, (D r u) ^ q ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
  obtain ⟨C, p, hbound⟩ := hD.bound
  let N := ⌈2 * q - 1⌉₊
  let W : Row d → ℝ := fun u => (1 + |C|) * (1 + ‖u‖) ^ p
  have hW₁ (u : Row d) : 1 ≤ W u := by
    exact one_le_mul_of_one_le_of_one_le (le_add_of_nonneg_right (abs_nonneg C))
      (one_le_pow₀ (le_add_of_nonneg_right (norm_nonneg u)))
  have hWi : Integrable (fun u => W u ^ N) ν := by
    simpa only [W, mul_pow, ← pow_mul] using (hm (p * N)).const_mul ((1 + |C|) ^ N)
  have hWt : Tendsto (fun r => Real.sqrt (∫ u, D r u ∂ν) * Real.sqrt (∫ u, W u ^ N ∂ν))
      (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
    simpa using ((Real.continuous_sqrt.tendsto 0).comp hD.vanishes).mul_const
      (Real.sqrt (∫ u, W u ^ N ∂ν))
  have hpos : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
  have hle : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ :=
    nhdsWithin_le_nhds (Iic_mem_nhds hD.positive)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hWt ?_ ?_
  · filter_upwards [hpos, hle] with r hr hrr
    exact integral_nonneg fun u => Real.rpow_nonneg ((hbound r hr hrr).2 u).1 _
  · filter_upwards [hpos, hle] with r hr hrr
    have hDm := (hbound r hr hrr).1
    have hD₀ (u : Row d) : 0 ≤ D r u := ((hbound r hr hrr).2 u).1
    have hDW (u : Row d) : D r u ≤ W u :=
      (((hbound r hr hrr).2 u).2).trans
        (mul_le_mul_of_nonneg_right (by linarith [le_abs_self C]) (by positivity))
    let Y : Row d → ℝ := fun u => D r u ^ (q - 1/2)
    have hYm : Measurable Y := by
      have h := ((continuous_abs.rpow_const fun _ => Or.inr (show 0 ≤ q - 1/2 by linarith)).measurable.comp hDm)
      convert h using 1
      funext u
      simp [Y, abs_of_nonneg (hD₀ u)]
    have hYsq (u : Row d) : (Y u)^2 ≤ W u ^ N := by
      dsimp only [Y]
      rw [← Real.rpow_two, ← Real.rpow_mul (hD₀ u), show (q - 1/2) * 2 = 2*q - 1 by ring,
        ← Real.rpow_natCast]
      exact (Real.rpow_le_rpow (hD₀ u) (hDW u) (by linarith)).trans
        (Real.rpow_le_rpow_of_exponent_le (hW₁ u) (Nat.le_ceil _))
    have hYi : Integrable (fun u => Y u ^ 2) ν :=
      hWi.mono' (hYm.pow_const 2).aestronglyMeasurable
        (ae_of_all _ fun u => by rw [Real.norm_of_nonneg (sq_nonneg (Y u))]; exact hYsq u)
    have hYS : MemLp Y 2 ν := (memLp_two_iff_integrable_sq hYm.aestronglyMeasurable).2 hYi
    have hDmS : Measurable fun u => Real.sqrt (D r u) := Real.continuous_sqrt.measurable.comp hDm
    have hDS : MemLp (fun u => Real.sqrt (D r u)) 2 ν :=
      (memLp_two_iff_integrable_sq hDmS.aestronglyMeasurable).2
        ((hD.integrable r hr hrr).congr (ae_of_all _ fun u => (Real.sq_sqrt (hD₀ u)).symm))
    have hEq : (∫ u, D r u ^ q ∂ν) = ∫ u, Real.sqrt (D r u) * Y u ∂ν := by
      apply integral_congr_ae
      filter_upwards [] with u
      rw [Real.sqrt_eq_rpow]
      change D r u ^ q = D r u ^ (1 / 2 : ℝ) * D r u ^ (q - 1/2)
      rw [← Real.rpow_add_of_nonneg (hD₀ u) (by norm_num) (by linarith)]
      congr 1
      ring
    rw [hEq]
    refine (DepthRay.integral_mul_le_sqrt hDS hYS).trans ?_
    have hDs : (∫ u, Real.sqrt (D r u) ^ 2 ∂ν) = ∫ u, D r u ∂ν :=
      integral_congr_ae (ae_of_all _ fun u => Real.sq_sqrt (hD₀ u))
    rw [hDs]
    exact mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (integral_mono hYi hWi hYsq)) (Real.sqrt_nonneg _)

/-- The zero envelope needs no integrability assumptions on the reference measure. -/
lemma zeroEnvelope (ν : Measure (Row d)) {r₀ : ℝ} (hr : 0 < r₀) :
    Envelope ν r₀ (fun _ _ => 0) where
  positive := hr
  bound := ⟨0, 0, fun _ _ _ => ⟨measurable_const, fun _ => by simp⟩⟩
  integrable := fun _ _ _ => integrable_zero _ _ _
  vanishes := by
    simpa using (tendsto_const_nhds : Tendsto (fun _ : ℝ => (0 : ℝ)) (𝓝[Set.Ioi 0] 0) (𝓝 0))

lemma h1_const (ν : Measure (Row d)) (θ : Row l) (c : ℝ) : H1 ν θ (fun _ => c) := by
  refine ⟨⟨measurable_const, 1, zero_lt_one, |c|, 0, ?_⟩, ?_⟩
  · intro u t ht
    simp
  · refine ⟨1, (fun _ _ => 0), zeroEnvelope ν zero_lt_one, ∅, MeasurableSet.empty, measure_empty, ?_⟩
    intro r hr hle u hu t ht
    simp

private lemma weighted_growth {x y C D w : ℝ} {p q : ℕ}
    (hw : 1 ≤ w) (hx : |x| ≤ C * w ^ p) (hy : |y| ≤ D * w ^ q) (a b : ℝ) :
    |a * x + b * y| ≤ (|a| * C + |b| * D) * w ^ (p + q) := by
  have hw0 : 0 < w := zero_lt_one.trans_le hw
  have hC := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans hx) (by positivity : 0 < w ^ p)
  have hD := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans hy) (by positivity : 0 < w ^ q)
  have hxp := hx.trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hw (Nat.le_add_right p q)) hC)
  have hyp := hy.trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hw (Nat.le_add_left q p)) hD)
  calc
    |a * x + b * y| ≤ |a| * |x| + |b| * |y| := by simpa only [abs_mul] using abs_add_le (a*x) (b*y)
    _ ≤ |a| * (C * w^(p+q)) + |b| * (D * w^(p+q)) :=
      add_le_add (mul_le_mul_of_nonneg_left hxp (abs_nonneg _))
        (mul_le_mul_of_nonneg_left hyp (abs_nonneg _))
    _ = _ := by ring

private lemma linear_difference {x x₀ y y₀ DX DY : ℝ}
    (hx : |x-x₀| ≤ DX) (hy : |y-y₀| ≤ DY) (a b : ℝ) :
    |(a*x + b*y) - (a*x₀ + b*y₀)| ≤ |a| * DX + |b| * DY := by
  rw [show (a*x + b*y) - (a*x₀ + b*y₀) = a*(x-x₀) + b*(y-y₀) by ring]
  calc
    |a*(x-x₀) + b*(y-y₀)| ≤ |a| * |x-x₀| + |b| * |y-y₀| := by
      simpa only [abs_mul] using abs_add_le (a*(x-x₀)) (b*(y-y₀))
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left hx (abs_nonneg _))
      (mul_le_mul_of_nonneg_left hy (abs_nonneg _))

lemma envelope_linear {rF rG : ℝ} {Df Dg : ℝ → Row d → ℝ}
    (hf : Envelope ν rF Df) (hg : Envelope ν rG Dg) (a b : ℝ) :
    Envelope ν (min rF rG) (fun r u => |a| * Df r u + |b| * Dg r u) := by
  obtain ⟨C, p, hF⟩ := hf.bound
  obtain ⟨D, q, hG⟩ := hg.bound
  have hmin : 0 < min rF rG := lt_min hf.positive hg.positive
  refine ⟨hmin, ⟨|a| * C+|b| * D, p+q, ?_⟩, ?_, ?_⟩
  · intro r hr hle
    obtain ⟨hmF, hpF⟩ := hF r hr (hle.trans (min_le_left _ _))
    obtain ⟨hmG, hpG⟩ := hG r hr (hle.trans (min_le_right _ _))
    refine ⟨(hmF.const_mul _).add (hmG.const_mul _), ?_⟩
    intro u
    obtain ⟨h0F,hpF⟩ := hpF u
    obtain ⟨h0G,hpG⟩ := hpG u
    have hn : 0 ≤ |a| * Df r u + |b| * Dg r u := by positivity
    have hFa : |Df r u| ≤ C * (1 + ‖u‖)^p := by rwa [abs_of_nonneg h0F]
    have hGa : |Dg r u| ≤ D * (1 + ‖u‖)^q := by rwa [abs_of_nonneg h0G]
    have hb := weighted_growth (by linarith [norm_nonneg u]) hFa hGa |a| |b|
    exact ⟨hn, by simpa only [abs_of_nonneg hn, abs_abs] using hb⟩
  · intro r hr hle
    exact ((hf.integrable r hr (hle.trans (min_le_left _ _))).const_mul _).add
      ((hg.integrable r hr (hle.trans (min_le_right _ _))).const_mul _)
  · have hpos : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
    have hle : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ min rF rG :=
      nhdsWithin_le_nhds (Iic_mem_nhds hmin)
    have heq : (fun r => |a| * (∫ u, Df r u ∂ν) + |b| * (∫ u, Dg r u ∂ν)) =ᶠ[𝓝[Set.Ioi 0] 0]
        (fun r => ∫ u, |a| * Df r u + |b| * Dg r u ∂ν) := by
      filter_upwards [hpos, hle] with r hr hrr
      rw [integral_add ((hf.integrable r hr (hrr.trans (min_le_left _ _))).const_mul _)
        ((hg.integrable r hr (hrr.trans (min_le_right _ _))).const_mul _),
        integral_const_mul, integral_const_mul]
    have hlim := ((tendsto_const_nhds (x := |a|)).mul hf.vanishes).add ((tendsto_const_nhds (x := |b|)).mul hg.vanishes)
    have hlim' : Tendsto (fun r => |a| * (∫ u, Df r u ∂ν) + |b| * (∫ u, Dg r u ∂ν))
        (𝓝[Set.Ioi 0] 0) (𝓝 0) := by simpa using hlim
    exact hlim'.congr' heq

lemma h1_linear {F G : Row d × Row l → ℝ} (hf : H1 ν θ F) (hg : H1 ν θ G) (a b : ℝ) :
    H1 ν θ (fun x => a * F x + b * G x) := by
  obtain ⟨⟨hmF, rF, hFpos, C, p, hbF⟩, r₁, Df, heF, NF, hmNF, hNF, hoF⟩ := hf
  obtain ⟨⟨hmG, rG, hGpos, D, q, hbG⟩, r₂, Dg, heG, NG, hmNG, hNG, hoG⟩ := hg
  refine ⟨⟨(hmF.const_mul _).add (hmG.const_mul _), min rF rG, lt_min hFpos hGpos,
    |a| * C+|b| * D, p+q, ?_⟩,
    min r₁ r₂, (fun r u => |a| * Df r u + |b| * Dg r u), envelope_linear heF heG a b,
    NF ∪ NG, hmNF.union hmNG, measure_union_null hNF hNG, ?_⟩
  · intro u t ht
    exact weighted_growth (by linarith [norm_nonneg u])
      (hbF u t (ht.trans (min_le_left _ _))) (hbG u t (ht.trans (min_le_right _ _))) a b
  · intro r hr hle u hu t ht
    exact linear_difference
      (hoF r hr (hle.trans (min_le_left _ _)) u (fun hn => hu (Or.inl hn)) t ht)
      (hoG r hr (hle.trans (min_le_right _ _)) u (fun hn => hu (Or.inr hn)) t ht) a b

lemma h1_product (hm : PolyMoments ν) {F G : Row d × Row l → ℝ} (hf : H1 ν θ F) (hg : H1 ν θ G) :
    H1 ν θ (fun x => F x * G x) := by
  sorry

lemma h1_algebra (hm : PolyMoments ν) : ObservableAlgebra (H1 ν θ) :=
  ⟨h1_const ν θ, fun _ _ hf hg => ⟨h1_linear hf hg, h1_product hm hf hg⟩⟩

lemma oscillation_const (A : Row d →L[ℝ] Row e) (c : ℝ) : H2b ν A θ (fun _ => c) := by
  refine ⟨1, |c|, 0, ∅, (fun _ _ => 0),
    ⟨measurable_const, zeroEnvelope ν zero_lt_one, MeasurableSet.empty, measure_empty, ?_, ?_⟩⟩
  · intro u v t ht
    simp
  · intro r hr hle u hu v t hv ht
    simp

lemma oscillation_linear {A : Row d →L[ℝ] Row e} {F G : (Row d × Row e) × Row l → ℝ}
    (hf : H2b ν A θ F) (hg : H2b ν A θ G) (a b : ℝ) :
    H2b ν A θ (fun x => a * F x + b * G x) := by
  obtain ⟨rF, C, p, NF, Df, hF⟩ := hf
  obtain ⟨rG, D, q, NG, Dg, hG⟩ := hg
  refine ⟨min rF rG, |a| * C+|b| * D, p+q, NF ∪ NG, (fun r u => |a| * Df r u + |b| * Dg r u),
    ⟨(hF.measurable.const_mul _).add (hG.measurable.const_mul _),
      envelope_linear hF.envelope hG.envelope a b, hF.nullMeas.union hG.nullMeas,
      measure_union_null hF.null hG.null, ?_, ?_⟩⟩
  · intro u v t ht
    exact weighted_growth (by linarith [norm_nonneg u, norm_nonneg v])
      (hF.growth u v t (ht.trans (min_le_left _ _))) (hG.growth u v t (ht.trans (min_le_right _ _))) a b
  · intro r hr hle u hu v t hv ht
    exact linear_difference
      (hF.osc r hr (hle.trans (min_le_left _ _)) u (fun hx => hu (Or.inl hx)) v t hv ht)
      (hG.osc r hr (hle.trans (min_le_right _ _)) u (fun hx => hu (Or.inr hx)) v t hv ht) a b

lemma oscillation_product (hm : PolyMoments ν) {A : Row d →L[ℝ] Row e}
    {F G : (Row d × Row e) × Row l → ℝ} (hf : H2b ν A θ F) (hg : H2b ν A θ G) :
    H2b ν A θ (fun x => F x * G x) := by
  sorry

lemma oscillation_algebra (hm : PolyMoments ν) (A : Row d →L[ℝ] Row e) :
    ObservableAlgebra (H2b ν A θ) :=
  ⟨oscillation_const A, fun _ _ hf hg => ⟨oscillation_linear hf hg, oscillation_product hm hf hg⟩⟩

/-- Lemma 1.1: interpolation at real exponents and algebra closure for both envelopes. -/
theorem borel_feedback_interpolation (hm : PolyMoments ν) (A : Row d →L[ℝ] Row e) :
    (∀ r₀ D, Envelope ν r₀ D → ∀ q : ℝ, 1 ≤ q →
      Tendsto (fun r => ∫ u, (D r u) ^ q ∂ν) (𝓝[Set.Ioi 0] 0) (𝓝 0)) ∧
    ObservableAlgebra (H1 ν θ) ∧ ObservableAlgebra (H2b ν A θ) :=
  ⟨fun _ _ h => envelope_rpow hm h, h1_algebra hm, oscillation_algebra hm A⟩

end TensorEngine.BorelFeedback
