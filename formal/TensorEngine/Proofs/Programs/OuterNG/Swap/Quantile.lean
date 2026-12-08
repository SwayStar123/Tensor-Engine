/- The standard Gaussian quantile Φ⁻¹ (`gaussQuantile`), the 1-D swap map Q_{ν,σ}(y) = √(σ²+1) Φ⁻¹(F(y)) with F the CDF
   of σZ + w, Z ~ N(0,1) independent of w ~ ν (`swapMap`), and two facts the swap chain uses: Q pushes the law of
   σZ + w onto N(0, σ²+1) exactly (`swapMap_law`, through the probability integral transform `map_gaussQuantile_cdf`),
   and the quantile displacement bound (`quantile_displacement`): relative closeness of tails moves Φ⁻¹ by O(η). -/
import Mathlib.Probability.CDF
import TensorEngine.Proofs.Gelu.Cdf
import TensorEngine.Proofs.Programs.Stability.Tail

open MeasureTheory ProbabilityTheory Set Filter Topology
open TensorEngine.Ops TensorEngine.Gelu

noncomputable section

namespace TensorEngine.Programs.OuterNG

private lemma normCdf_lt_one (x : ℝ) : normCdf x < 1 := by
  linarith [normCdf_neg x, normCdf_pos (-x)]

/-- Φ as an order isomorphism of ℝ onto (0, 1). -/
private def normCdfIso : ℝ ≃o Ioo (0 : ℝ) 1 :=
  StrictMono.orderIsoOfSurjective (fun x => ⟨normCdf x, normCdf_pos x, normCdf_lt_one x⟩)
    (fun _ _ h => strictMono_normCdf h) fun u => by
      obtain ⟨a, ha⟩ := (tendsto_normCdf_atBot.eventually (gt_mem_nhds u.2.1)).exists
      obtain ⟨b, hb⟩ := (tendsto_normCdf_atTop.eventually (lt_mem_nhds u.2.2)).exists
      obtain ⟨x, hx⟩ := intermediate_value_univ a b continuous_normCdf ⟨ha.le, hb.le⟩
      exact ⟨x, Subtype.ext hx⟩

/-- The standard Gaussian quantile Φ⁻¹ on (0, 1), and 0 elsewhere. -/
def gaussQuantile (u : ℝ) : ℝ :=
  if h : u ∈ Ioo (0 : ℝ) 1 then normCdfIso.symm ⟨u, h⟩ else 0

theorem normCdf_gaussQuantile {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : normCdf (gaussQuantile u) = u := by
  rw [gaussQuantile, dite_eq_left_of_eq_true (eq_true hu)]
  exact congrArg Subtype.val (normCdfIso.apply_symm_apply ⟨u, hu⟩)

theorem gaussQuantile_normCdf (x : ℝ) : gaussQuantile (normCdf x) = x := by
  rw [gaussQuantile, dite_eq_left_of_eq_true (eq_true ⟨normCdf_pos x, normCdf_lt_one x⟩)]
  exact normCdfIso.symm_apply_apply x

theorem gaussQuantile_le_iff {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (x : ℝ) : gaussQuantile u ≤ x ↔ u ≤ normCdf x := by
  conv_rhs => rw [← normCdf_gaussQuantile hu]
  exact strictMono_normCdf.le_iff_le.symm

theorem measurable_gaussQuantile : Measurable gaussQuantile :=
  Measurable.dite normCdfIso.symm.continuous.measurable measurable_const measurableSet_Ioo

/-- Probability integral transform: a law with continuous CDF F is pushed onto N(0, 1) by Φ⁻¹ ∘ F. -/
theorem map_gaussQuantile_cdf (μ : Measure ℝ) [IsProbabilityMeasure μ] (hF : Continuous (cdf μ)) :
    μ.map (fun y => gaussQuantile (cdf μ y)) = gaussianReal 0 1 := by
  -- Each sublevel set {F ≤ v}, v ∈ (0, 1), is some Iic y₁ with F y₁ = v.
  have hlevel (v : ℝ) (hv : v ∈ Ioo (0 : ℝ) 1) : μ {y | cdf μ y ≤ v} = ENNReal.ofReal v := by
    obtain ⟨a, ha⟩ := ((tendsto_cdf_atBot μ).eventually (gt_mem_nhds hv.1)).exists
    obtain ⟨b, hb⟩ := ((tendsto_cdf_atTop μ).eventually (lt_mem_nhds hv.2)).exists
    obtain ⟨y₀, hy₀⟩ := intermediate_value_univ a b hF ⟨ha.le, hb.le⟩
    let S := {y | cdf μ y ≤ v}
    have hbdd : BddAbove S := ⟨b, fun y hy => le_of_not_gt fun h => (hb.trans_le ((cdf μ).mono h.le)).not_ge hy⟩
    have hne : S.Nonempty := ⟨y₀, hy₀.le⟩
    have hmem : sSup S ∈ S := (isClosed_le hF continuous_const).csSup_mem hne hbdd
    have hS : S = Iic (sSup S) :=
      Set.ext fun y => ⟨fun hy => le_csSup hbdd hy, fun hy => ((cdf μ).mono hy).trans hmem⟩
    have hval : cdf μ (sSup S) = v := le_antisymm hmem (hy₀ ▸ (cdf μ).mono (le_csSup hbdd hy₀.le))
    change μ S = _
    rw [hS, ← ofReal_cdf, hval]
  have hlim : Tendsto (fun k : ℕ => ENNReal.ofReal (1 / ((k : ℝ) + 2))) atTop (𝓝 0) := by
    have h : Tendsto (fun k : ℕ => 1 / ((k : ℝ) + 2)) atTop (𝓝 0) :=
      tendsto_const_nhds.div_atTop (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)
    simpa only [ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal h
  have hk (k : ℕ) : 1 / ((k : ℝ) + 2) ∈ Ioo (0 : ℝ) 1 :=
    ⟨by positivity, (div_lt_one (by positivity)).2 (by linarith [k.cast_nonneg (α := ℝ)])⟩
  -- F lies in (0, 1) almost surely.
  have hin : ∀ᵐ y ∂μ, cdf μ y ∈ Ioo (0 : ℝ) 1 := by
    have hlo : μ {y | cdf μ y ≤ 0} = 0 := le_antisymm (ge_of_tendsto' hlim fun k =>
      (measure_mono fun y (hy : cdf μ y ≤ 0) => hy.trans (hk k).1.le).trans (hlevel _ (hk k)).le) zero_le
    have hhi : μ {y | 1 ≤ cdf μ y} = 0 := by
      refine le_antisymm (ge_of_tendsto' hlim fun k => ?_) zero_le
      have hv : 1 - 1 / ((k : ℝ) + 2) ∈ Ioo (0 : ℝ) 1 := ⟨by linarith [(hk k).2], by linarith [(hk k).1]⟩
      have hc : μ {y | cdf μ y ≤ 1 - 1 / ((k : ℝ) + 2)}ᶜ = ENNReal.ofReal (1 / ((k : ℝ) + 2)) := by
        rw [prob_compl_eq_one_sub (measurableSet_le hF.measurable measurable_const), hlevel _ hv,
          ← ENNReal.ofReal_one, ← ENNReal.ofReal_sub _ hv.1.le]
        ring_nf
      exact hc ▸ measure_mono fun y (hy : 1 ≤ cdf μ y) (h : cdf μ y ≤ _) => by linarith [(hk k).1]
    filter_upwards [measure_eq_zero_iff_ae_notMem.1 hlo, measure_eq_zero_iff_ae_notMem.1 hhi] with y h₁ h₂
    exact ⟨lt_of_not_ge h₁, lt_of_not_ge h₂⟩
  have hG : Measurable fun y => gaussQuantile (cdf μ y) := measurable_gaussQuantile.comp hF.measurable
  refine Measure.ext_of_Iic _ _ fun z => ?_
  have hset : (fun y => gaussQuantile (cdf μ y)) ⁻¹' Iic z =ᵐ[μ] {y | cdf μ y ≤ normCdf z} :=
    eventuallyEqSet_iff.2 (hin.mono fun y hy => gaussQuantile_le_iff hy z)
  rw [Measure.map_apply hG measurableSet_Iic, measure_congr hset, hlevel _ ⟨normCdf_pos z, normCdf_lt_one z⟩,
    ← ofReal_cdf]
  rfl

/-- The law of σZ + w for Z ~ N(0, 1) independent of w ~ ν. -/
def smoothLaw (ν : Measure ℝ) (σ : ℝ) : Measure ℝ :=
  ((gaussianReal 0 1).prod ν).map fun p => σ * p.1 + p.2

/-- Q_{ν,σ}(y) = √(σ²+1) Φ⁻¹(F(y)) with F the CDF of σZ + w: the increasing map onto N(0, σ²+1). -/
def swapMap (ν : Measure ℝ) (σ y : ℝ) : ℝ :=
  Real.sqrt (σ ^ 2 + 1) * gaussQuantile (cdf (smoothLaw ν σ) y)

variable {ν : Measure ℝ} [IsProbabilityMeasure ν]

instance (σ : ℝ) : IsProbabilityMeasure (smoothLaw ν σ) := by
  unfold smoothLaw
  infer_instance

private lemma measurable_smooth (σ : ℝ) : Measurable fun p : ℝ × ℝ => σ * p.1 + p.2 := by fun_prop

private lemma cdf_smoothLaw (σ y : ℝ) :
    cdf (smoothLaw ν σ) y = ((gaussianReal 0 1).prod ν {p | σ * p.1 + p.2 ≤ y}).toReal := by
  rw [cdf_eq_real, measureReal_def, smoothLaw, Measure.map_apply (measurable_smooth σ) measurableSet_Iic]
  rfl

/-- The swap map is jointly Borel in (σ, y). -/
theorem measurable_swapMap : Measurable fun p : ℝ × ℝ => swapMap ν p.1 p.2 := by
  have hT : MeasurableSet {q : (ℝ × ℝ) × (ℝ × ℝ) | q.1.1 * q.2.1 + q.2.2 ≤ q.1.2} :=
    measurableSet_le (by fun_prop) (by fun_prop)
  have hF : Measurable fun p : ℝ × ℝ => cdf (smoothLaw ν p.1) p.2 := by
    simp_rw [cdf_smoothLaw]
    exact (measurable_measure_prodMk_left hT).ennreal_toReal
  exact (by fun_prop : Measurable fun p : ℝ × ℝ => Real.sqrt (p.1 ^ 2 + 1)).mul (measurable_gaussQuantile.comp hF)

/-- σZ + w has no atoms for σ > 0, so its CDF is continuous. -/
private lemma continuous_cdf_smoothLaw {σ : ℝ} (hσ : 0 < σ) : Continuous (cdf (smoothLaw ν σ)) := by
  have hatom (y : ℝ) : smoothLaw ν σ {y} = 0 := by
    rw [smoothLaw, Measure.map_apply (measurable_smooth σ) (measurableSet_singleton y),
      Measure.prod_apply_symm (measurable_smooth σ (measurableSet_singleton y))]
    refine lintegral_eq_zero_of_ae_eq_zero (ae_of_all _ fun w => ?_)
    have hsec : (fun z => (z, w)) ⁻¹' ((fun p : ℝ × ℝ => σ * p.1 + p.2) ⁻¹' {y}) = {(y - w) / σ} := by
      ext z
      simp only [mem_preimage, mem_singleton_iff]
      constructor <;> intro h
      · rw [← h]
        field_simp
        ring
      · rw [h]
        field_simp
        ring
    change gaussianReal 0 1 ((fun z => (z, w)) ⁻¹' ((fun p : ℝ × ℝ => σ * p.1 + p.2) ⁻¹' {y})) = 0
    rw [hsec]
    have := nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
    exact measure_singleton _
  refine continuous_iff_continuousAt.2 fun y => (cdf (smoothLaw ν σ)).mono.continuousAt_iff_leftLim_eq_rightLim.2 ?_
  have hs := (cdf (smoothLaw ν σ)).measure_singleton y
  rw [measure_cdf, hatom, eq_comm, ENNReal.ofReal_eq_zero, sub_nonpos] at hs
  rw [StieltjesFunction.rightLim_eq]
  exact le_antisymm ((cdf (smoothLaw ν σ)).mono.leftLim_le le_rfl) hs

/-- Lemma 1 (law): for σ > 0, Q_{ν,σ}(σZ + w) ~ N(0, σ²+1) exactly. -/
theorem swapMap_law {σ : ℝ} (hσ : 0 < σ) :
    ((gaussianReal 0 1).prod ν).map (fun p => swapMap ν σ (σ * p.1 + p.2)) = gaussianReal 0 (σ ^ 2 + 1).toNNReal := by
  have hG : Measurable fun y => gaussQuantile (cdf (smoothLaw ν σ) y) :=
    measurable_gaussQuantile.comp (continuous_cdf_smoothLaw hσ).measurable
  have hcomp : (fun p : ℝ × ℝ => swapMap ν σ (σ * p.1 + p.2)) =
      (fun x => Real.sqrt (σ ^ 2 + 1) * x) ∘ (fun y => gaussQuantile (cdf (smoothLaw ν σ) y)) ∘
        fun p : ℝ × ℝ => σ * p.1 + p.2 := rfl
  rw [hcomp, ← Measure.map_map (by fun_prop) (hG.comp (measurable_smooth σ)), ← Measure.map_map hG
    (measurable_smooth σ), ← smoothLaw, map_gaussQuantile_cdf _ (continuous_cdf_smoothLaw hσ),
    gaussianReal_map_const_mul, mul_zero, mul_one]
  congr 1
  ext
  simp [Real.sq_sqrt (by positivity : (0 : ℝ) ≤ σ ^ 2 + 1), Real.coe_toNNReal _ (by positivity : (0 : ℝ) ≤ σ ^ 2 + 1)]

/-- φ(x) ≥ φ(1) Φ̄(x) for x ≥ −1: φ(x) ≥ φ(1) on [−1, 1], and Chernoff Φ̄(x) ≤ e^{−x²/2} = √(2π) φ(x) beyond. -/
private lemma normPdf_ge_tail {x : ℝ} (hx : -1 ≤ x) : normPdf 1 * (1 - normCdf x) ≤ normPdf x := by
  have hΦ : 1 - normCdf x ≤ 1 := by linarith [normCdf_nonneg x]
  by_cases h1 : x ≤ 1
  · have : normPdf 1 ≤ normPdf x := by
      unfold normPdf
      exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by nlinarith)) (by positivity)
    nlinarith [normPdf_pos 1]
  push Not at h1
  have htail : 1 - normCdf x ≤ Real.exp (-(x ^ 2) / 2) := by
    have h := Stab.gaussian_tail (v := 1) (by simp) (s := x) (by linarith)
    have hset : gaussianReal 0 1 {y | x ≤ y} = gaussianReal 0 1 (Iic (-x)) := by
      have hneg := gaussianReal_map_neg (μ := 0) (v := 1)
      rw [neg_zero] at hneg
      nth_rewrite 2 [← hneg]
      rw [Measure.map_apply measurable_neg measurableSet_Iic]
      congr 1
      ext y
      simp
    rw [hset, ← ofReal_cdf, ← normCdf, normCdf_neg] at h
    exact (ENNReal.ofReal_le_ofReal_iff (Real.exp_pos _).le).1 h
  have hpdf : Real.exp (-(x ^ 2) / 2) = Real.sqrt (2 * Real.pi) * normPdf x := by
    unfold normPdf
    rw [← mul_assoc, mul_inv_cancel₀ (by positivity), one_mul, neg_div]
  have h1' : normPdf 1 * Real.sqrt (2 * Real.pi) ≤ 1 := by
    unfold normPdf
    rw [mul_comm, ← mul_assoc, mul_inv_cancel₀ (by positivity), one_mul]
    exact Real.exp_le_one_iff.2 (by norm_num)
  calc
    _ ≤ normPdf 1 * (Real.sqrt (2 * Real.pi) * normPdf x) :=
      mul_le_mul_of_nonneg_left (htail.trans hpdf.le) (normPdf_pos 1).le
    _ ≤ normPdf x := by nlinarith [normPdf_pos x]

/-- For −1 ≤ x ≤ y: Φ̄(x) − Φ̄(y) ≥ φ(1) (y − x) Φ̄(y) (mean value theorem and `normPdf_ge_tail`). -/
private lemma tail_sub_ge {x y : ℝ} (hx : -1 ≤ x) (hxy : x ≤ y) :
    normPdf 1 * (y - x) * (1 - normCdf y) ≤ normCdf y - normCdf x := by
  rcases hxy.eq_or_lt with rfl | hlt
  · simp
  obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope normCdf normPdf hlt continuous_normCdf.continuousOn
    fun c _ => hasDerivAt_normCdf c
  have hd : normCdf y - normCdf x = normPdf c * (y - x) := by
    rw [hslope, div_mul_cancel₀ _ (sub_pos.2 hlt).ne']
  have hmono : 1 - normCdf y ≤ 1 - normCdf c := by linarith [strictMono_normCdf.monotone hc.2.le]
  rw [hd]
  calc
    _ = normPdf 1 * (1 - normCdf y) * (y - x) := by ring
    _ ≤ normPdf c * (y - x) := mul_le_mul_of_nonneg_right
      ((mul_le_mul_of_nonneg_left hmono (normPdf_pos 1).le).trans (normPdf_ge_tail (hx.trans hc.1.le)))
      (sub_pos.2 hlt).le

/-- Φ(−1) < 1/4: ∫₀¹ φ ≥ (5/6)/√(2π) > 1/4, from e^{−t²/2} ≥ 1 − t²/2. -/
private lemma normCdf_neg_one_lt : normCdf (-1) < 1 / 4 := by
  have hs : Real.sqrt (2 * Real.pi) < 10 / 3 := by
    rw [Real.sqrt_lt' (by norm_num)]
    nlinarith [Real.pi_lt_four]
  have hint : (Real.sqrt (2 * Real.pi))⁻¹ * (5 / 6) ≤ ∫ t in (0 : ℝ)..1, normPdf t := by
    have hle : ∫ t in (0 : ℝ)..1, (Real.sqrt (2 * Real.pi))⁻¹ * (1 - t ^ 2 / 2) ≤ ∫ t in (0 : ℝ)..1, normPdf t :=
      intervalIntegral.integral_mono_on (by norm_num) (Continuous.intervalIntegrable (by fun_prop) _ _)
        (continuous_normPdf.intervalIntegrable _ _)
        fun t _ => by
          unfold normPdf
          gcongr
          linarith [Real.add_one_le_exp (-t ^ 2 / 2)]
    refine le_of_eq_of_le ?_ hle
    rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_sub
      (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _),
      intervalIntegral.integral_div, integral_pow]
    norm_num
  have h1 := normCdf_eq_add 1
  have hpos : 0 < Real.sqrt (2 * Real.pi) := by positivity
  have hbound : 1 / 4 < (Real.sqrt (2 * Real.pi))⁻¹ * (5 / 6) := by
    rw [← div_eq_inv_mul, lt_div_iff₀ hpos]
    linarith
  rw [normCdf_neg, h1, normCdf_zero]
  linarith

/-- Quantile displacement (plan §2.2 (g)): if 1 − u is within relative error η ≤ 1/2 of Φ̄(t), t ≥ 0, then Φ⁻¹(u) is
    within 2η/φ(1) of t. The hypothesis forces u ∈ (0, 1). -/
theorem quantile_displacement {η t u : ℝ} (hη : η ≤ 1 / 2) (ht : 0 ≤ t)
    (h : |(1 - u) / (1 - normCdf t) - 1| ≤ η) : |gaussQuantile u - t| ≤ 2 * η / normPdf 1 := by
  have hΦt : 0 < 1 - normCdf t := by linarith [normCdf_lt_one t]
  have hhalf : 1 - normCdf t ≤ 1 / 2 := by linarith [normCdf_zero, strictMono_normCdf.monotone ht]
  rw [abs_le, le_sub_iff_add_le, sub_le_iff_le_add, le_div_iff₀ hΦt, div_le_iff₀ hΦt] at h
  obtain ⟨hlo, hhi⟩ := h
  have hη₀ : 0 ≤ η := by nlinarith
  have hu : u ∈ Ioo (0 : ℝ) 1 := ⟨by nlinarith, by nlinarith⟩
  have hT := normCdf_gaussQuantile hu
  set T := gaussQuantile u
  have hφ := normPdf_pos 1
  have hu4 : 1 / 4 ≤ u := by nlinarith
  rw [le_div_iff₀ hφ]
  rcases le_total t T with htT | hTt
  · -- φ(1)(T − t) Φ̄(T) ≤ Φ̄(t) − Φ̄(T) ≤ η Φ̄(t), and Φ̄(T) ≥ Φ̄(t)/2.
    have hs := tail_sub_ge (by linarith) htT
    rw [hT] at hs
    have hD : 0 ≤ normPdf 1 * (T - t) := mul_nonneg hφ.le (sub_nonneg.2 htT)
    have h₁ : normPdf 1 * (T - t) * ((1 - normCdf t) / 2) ≤ normPdf 1 * (T - t) * (1 - u) :=
      mul_le_mul_of_nonneg_left (by nlinarith) hD
    rw [abs_of_nonneg (sub_nonneg.2 htT)]
    nlinarith
  · -- Φ̄(T) ≤ 3/4 < Φ̄(−1) puts T above −1; then φ(1)(t − T) Φ̄(t) ≤ Φ̄(T) − Φ̄(t) ≤ η Φ̄(t).
    have hT₁ : -1 ≤ T := by
      by_contra hlt
      push Not at hlt
      linarith [strictMono_normCdf hlt, normCdf_neg_one_lt]
    have hs := tail_sub_ge hT₁ hTt
    rw [hT] at hs
    rw [abs_of_nonpos (sub_nonpos.2 hTt), neg_sub]
    nlinarith

end TensorEngine.Programs.OuterNG
