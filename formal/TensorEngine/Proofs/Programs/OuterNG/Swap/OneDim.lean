/- The 1-D displacement lemma of the S7 swap chain (plan §2.2, Lemma 2). For Y = σZ + w with w ~ ν ∈ 𝒞(m) and the
   swap map Q = `swapMap ν σ` of `Swap.Quantile`, ‖Y − Q(Y)‖_p ≤ C·min(1, σ^{−2(1−δ)}) (`swap_displacement`).
   On |Y| ≤ sT₁ the relative tail bound of `Swap.Mixture` and `quantile_displacement` give O((log σ)²/σ²); the rest
   has probability σ^{−6N} (`mix_tail_abs`), paid by an AM–GM split against E|Y − Q(Y)|^{2N}, N = ⌈p⌉. Small σ is the
   moment bound alone. Fang–Koike–Su (arXiv:2609.11557, Prop 2.1 at d = 1) give the sharp rate C_p/(σ² + 1). -/
import TensorEngine.Proofs.Programs.OuterNG.Swap.Mixture

open MeasureTheory ProbabilityTheory Set Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterNG.Swap

open Univ Ops Gelu

variable {ν : Measure ℝ} {σ : ℝ}

/-- The displacement Y − Q(Y) of the swap map, as a function of (Z, w). -/
def swapGap (ν : Measure ℝ) (σ : ℝ) (p : ℝ × ℝ) : ℝ := (σ * p.1 + p.2) - swapMap ν σ (σ * p.1 + p.2)

theorem gaussQuantile_one_sub {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : gaussQuantile (1 - u) = -gaussQuantile u := by
  have h : 1 - u = normCdf (-gaussQuantile u) := by rw [normCdf_neg, normCdf_gaussQuantile hu]
  rw [h, gaussQuantile_normCdf]

/-- A tail within a relative ½ of Φ̄(t), t ≥ 0, comes from a level u ∈ (0, 1). -/
theorem mem_Ioo_of_tail {u t : ℝ} (ht : 0 ≤ t) (h : |(1 - u) / (1 - normCdf t) - 1| ≤ 1 / 2) :
    u ∈ Ioo (0 : ℝ) 1 := by
  have hG : 0 < 1 - normCdf t := lt_of_lt_of_le (normPdf_pos _) (normPdf_le_one_sub_normCdf ht)
  have hG2 : 1 - normCdf t ≤ 1 / 2 := by linarith [normCdf_zero, strictMono_normCdf.monotone ht]
  rw [div_sub_one hG.ne', abs_div, abs_of_pos hG, div_le_iff₀ hG, abs_le] at h
  constructor <;> linarith [h.1, h.2]

/-- **Good set** (plan §2.2 (h)): on |y| ≤ sT₁, relative tail bounds ε ≤ ½ for ν and its reflection put Q(y) within
    s·2ε/φ(1) of y. -/
theorem abs_sub_swapMap_le [IsProbabilityMeasure ν] (hσ : 0 < σ) {T₁ ε y : ℝ} (hε : ε ≤ 1 / 2)
    (hup : ∀ t ∈ Icc 0 T₁, |(1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * t)) / (1 - normCdf t) - 1| ≤ ε)
    (hlo : ∀ t ∈ Icc 0 T₁,
      |(1 - mixCdf (ν.map fun x => -x) σ (Real.sqrt (σ ^ 2 + 1) * t)) / (1 - normCdf t) - 1| ≤ ε)
    (hy : |y| ≤ Real.sqrt (σ ^ 2 + 1) * T₁) :
    |y - swapMap ν σ y| ≤ Real.sqrt (σ ^ 2 + 1) * (2 * ε / normPdf 1) := by
  have hs : 0 < Real.sqrt (σ ^ 2 + 1) := Real.sqrt_pos.2 (by positivity)
  rw [swapMap, cdf_smoothLaw_eq hσ]
  set s := Real.sqrt (σ ^ 2 + 1)
  rcases le_total 0 y with h0 | h0
  · have ht : y / s ∈ Icc 0 T₁ :=
      ⟨div_nonneg h0 hs.le, (div_le_iff₀ hs).2 (by rw [mul_comm]; linarith [le_abs_self y])⟩
    have hsy : s * (y / s) = y := by field_simp
    have hd := quantile_displacement hε ht.1 (by simpa only [hsy] using hup _ ht)
    rw [show y - s * gaussQuantile (mixCdf ν σ y) = s * -(gaussQuantile (mixCdf ν σ y) - y / s) by
      field_simp; ring, abs_mul, abs_neg, abs_of_pos hs]
    exact mul_le_mul_of_nonneg_left hd hs.le
  · have ht : -y / s ∈ Icc 0 T₁ :=
      ⟨div_nonneg (by linarith) hs.le, (div_le_iff₀ hs).2 (by rw [mul_comm]; linarith [neg_abs_le y])⟩
    have hsy : s * (-y / s) = -y := by field_simp
    have h1 := hlo _ ht
    rw [hsy, mixCdf_map_neg, neg_neg, sub_sub_cancel] at h1
    have h2 : |(1 - (1 - mixCdf ν σ y)) / (1 - normCdf (-y / s)) - 1| ≤ ε := by rwa [sub_sub_cancel]
    have hd := quantile_displacement hε ht.1 h2
    have hq : gaussQuantile (mixCdf ν σ y) = -gaussQuantile (1 - mixCdf ν σ y) := by
      rw [← gaussQuantile_one_sub (mem_Ioo_of_tail ht.1 (h2.trans hε)), sub_sub_cancel]
    rw [hq, show y - s * -gaussQuantile (1 - mixCdf ν σ y) = s * (gaussQuantile (1 - mixCdf ν σ y) - -y / s) by
      field_simp; ring, abs_mul, abs_of_pos hs]
    exact mul_le_mul_of_nonneg_left hd hs.le

/-! ### Moments -/

/-- E|Z|^n for Z ~ N(0, 1). -/
def gaussMom (n : ℕ) : ℝ := ∫ z, |z| ^ n ∂gaussianReal 0 1

theorem integrable_abs_pow_gaussianReal (v : NNReal) (n : ℕ) :
    Integrable (fun z : ℝ => |z| ^ n) (gaussianReal 0 v) := by
  simpa using (memLp_id_gaussianReal' (μ := 0) (v := v) (n : ENNReal) (ENNReal.natCast_ne_top n)).integrable_norm_pow'

theorem integral_abs_pow_gaussianReal {s : ℝ} (hs : 0 ≤ s) (n : ℕ) :
    ∫ x, |x| ^ n ∂gaussianReal 0 (s ^ 2).toNNReal = s ^ n * gaussMom n := by
  have h := gaussianReal_map_const_mul (μ := 0) (v := 1) s
  rw [mul_zero, mul_one] at h
  have h' : gaussianReal 0 (s ^ 2).toNNReal = (gaussianReal 0 1).map (s * ·) := by
    rw [h]
    congr 1
    ext
    simp [Real.coe_toNNReal _ (sq_nonneg s)]
  rw [h', integral_map (by fun_prop) (f := fun x : ℝ => |x| ^ n) (continuous_abs.pow n).aestronglyMeasurable]
  simp_rw [abs_mul, mul_pow, abs_of_nonneg hs]
  rw [integral_const_mul, gaussMom]

theorem abs_add_add_pow_le (a b c : ℝ) (n : ℕ) : |a + b + c| ^ n ≤ 3 ^ n * (|a| ^ n + |b| ^ n + |c| ^ n) := by
  have h1 : |a + b + c| ≤ 3 * max |a| (max |b| |c|) := (abs_add_three a b c).trans (by
    have := le_max_left |a| (max |b| |c|)
    have := le_max_right |a| (max |b| |c|)
    have := le_max_left |b| |c|
    have := le_max_right |b| |c|
    linarith)
  have h2 : max |a| (max |b| |c|) ^ n ≤ |a| ^ n + |b| ^ n + |c| ^ n := by
    have ha := pow_nonneg (abs_nonneg a) n
    have hb := pow_nonneg (abs_nonneg b) n
    have hc := pow_nonneg (abs_nonneg c) n
    rcases max_choice |a| (max |b| |c|) with h | h <;> rw [h]
    · linarith
    · rcases max_choice |b| |c| with h' | h' <;> rw [h'] <;> linarith
  calc |a + b + c| ^ n ≤ (3 * max |a| (max |b| |c|)) ^ n := pow_le_pow_left₀ (abs_nonneg _) h1 n
    _ = 3 ^ n * max |a| (max |b| |c|) ^ n := mul_pow _ _ _
    _ ≤ _ := mul_le_mul_of_nonneg_left h2 (by positivity)

/-- E|Y − Q(Y)|^n ≤ 3^n(σ^n E|Z|^n + m_n + s^n E|Z|^n), since Q(Y) ~ N(0, s²) (`swapMap_law`). -/
theorem moment_swapGap [IsProbabilityMeasure ν] {m : ℕ → ℝ} (hc : InClass m ν) (hσ : 0 < σ) (n : ℕ) :
    Integrable (fun p => |swapGap ν σ p| ^ n) ((gaussianReal 0 1).prod ν) ∧
      ∫ p, |swapGap ν σ p| ^ n ∂(gaussianReal 0 1).prod ν ≤
        3 ^ n * (σ ^ n * gaussMom n + m n + Real.sqrt (σ ^ 2 + 1) ^ n * gaussMom n) := by
  set μ := (gaussianReal 0 1).prod ν
  have hY : Measurable fun p : ℝ × ℝ => σ * p.1 + p.2 := by fun_prop
  have hQm : Measurable fun p : ℝ × ℝ => swapMap ν σ (σ * p.1 + p.2) :=
    (measurable_swapMap (ν := ν)).comp (measurable_const.prodMk hY)
  have hlaw := swapMap_law (ν := ν) hσ
  have hs := Real.sqrt_nonneg (σ ^ 2 + 1)
  have hsq : (Real.sqrt (σ ^ 2 + 1) ^ 2).toNNReal = (σ ^ 2 + 1).toNNReal := by
    rw [Real.sq_sqrt (by positivity)]
  have hpow : AEStronglyMeasurable (fun x : ℝ => |x| ^ n) (μ.map fun p => swapMap ν σ (σ * p.1 + p.2)) :=
    (continuous_abs.pow n).aestronglyMeasurable
  have hZ : Integrable (fun p : ℝ × ℝ => σ ^ n * |p.1| ^ n) μ :=
    ((integrable_abs_pow_gaussianReal 1 n).comp_fst ν).const_mul _
  have hW : Integrable (fun p : ℝ × ℝ => |p.2| ^ n) μ := (hc.mom n).1.comp_snd _
  have hQ : Integrable (fun p : ℝ × ℝ => |swapMap ν σ (σ * p.1 + p.2)| ^ n) μ := by
    have h := integrable_abs_pow_gaussianReal (σ ^ 2 + 1).toNNReal n
    rw [← hlaw, integrable_map_measure hpow hQm.aemeasurable] at h
    exact h
  have hdom : ∀ p, |swapGap ν σ p| ^ n ≤
      3 ^ n * (σ ^ n * |p.1| ^ n + |p.2| ^ n + |swapMap ν σ (σ * p.1 + p.2)| ^ n) := fun p => by
    have := abs_add_add_pow_le (σ * p.1) p.2 (-swapMap ν σ (σ * p.1 + p.2)) n
    rwa [abs_neg, abs_mul, mul_pow, abs_of_pos hσ, ← sub_eq_add_neg] at this
  have hI : Integrable (fun p : ℝ × ℝ =>
      3 ^ n * (σ ^ n * |p.1| ^ n + |p.2| ^ n + |swapMap ν σ (σ * p.1 + p.2)| ^ n)) μ :=
    ((hZ.add hW).add hQ).const_mul _
  have hgap : Measurable fun p => |swapGap ν σ p| ^ n := (continuous_abs.measurable.comp (hY.sub hQm)).pow_const n
  refine ⟨hI.mono' hgap.aestronglyMeasurable (ae_of_all _ fun p => ?_), ?_⟩
  · rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    exact hdom p
  have e1 : ∫ p, σ ^ n * |p.1| ^ n ∂μ = σ ^ n * gaussMom n := by
    rw [integral_const_mul, integral_fun_fst (fun z : ℝ => |z| ^ n)]
    simp [gaussMom]
  have e2 : ∫ p, |p.2| ^ n ∂μ = ∫ w, |w| ^ n ∂ν := by
    rw [integral_fun_snd (fun w : ℝ => |w| ^ n)]
    simp
  have e3 : ∫ p, |swapMap ν σ (σ * p.1 + p.2)| ^ n ∂μ = Real.sqrt (σ ^ 2 + 1) ^ n * gaussMom n := by
    rw [show ∫ p, |swapMap ν σ (σ * p.1 + p.2)| ^ n ∂μ =
        ∫ x, |x| ^ n ∂(μ.map fun p => swapMap ν σ (σ * p.1 + p.2)) from
        (integral_map hQm.aemeasurable hpow).symm, hlaw, ← hsq, integral_abs_pow_gaussianReal hs]
  refine (integral_mono_of_nonneg (ae_of_all _ fun _ => by positivity) hI (ae_of_all _ hdom)).trans ?_
  rw [integral_const_mul, integral_add (f := fun p : ℝ × ℝ => σ ^ n * |p.1| ^ n + |p.2| ^ n) (hZ.add hW) hQ,
    integral_add hZ hW, e1, e2, e3]
  gcongr
  exact (hc.mom n).2

/-- P(|Y| > a) ≤ P(Y > a) + P(−Y ≥ a), the second through the reflected law ν ∘ (−·). -/
theorem measureReal_abs_gt_le [IsProbabilityMeasure ν] (hσ : 0 < σ) (a : ℝ) :
    ((gaussianReal 0 1).prod ν).real {p | a < |σ * p.1 + p.2|} ≤
      (1 - mixCdf ν σ a) + (1 - mixCdf (ν.map fun x => -x) σ a) := by
  have hm : Measurable fun p : ℝ × ℝ => σ * p.1 + p.2 := by fun_prop
  have hsub : {p : ℝ × ℝ | a < |σ * p.1 + p.2|} ⊆
      (fun p : ℝ × ℝ => σ * p.1 + p.2) ⁻¹' Ioi a ∪ (fun p : ℝ × ℝ => σ * p.1 + p.2) ⁻¹' Iic (-a) := by
    intro p hp
    rcases lt_abs.1 (show a < |σ * p.1 + p.2| from hp) with h | h
    · exact Or.inl h
    · exact Or.inr (show σ * p.1 + p.2 ≤ -a by linarith)
  have hF := cdf_smoothLaw_eq (ν := ν) hσ
  have h1 : ((gaussianReal 0 1).prod ν).real ((fun p : ℝ × ℝ => σ * p.1 + p.2) ⁻¹' Ioi a) = 1 - mixCdf ν σ a := by
    rw [← map_measureReal_apply hm measurableSet_Ioi]
    change (smoothLaw ν σ).real (Ioi a) = _
    rw [← compl_Iic, probReal_compl_eq_one_sub measurableSet_Iic, ← cdf_eq_real, hF]
  have h2 : ((gaussianReal 0 1).prod ν).real ((fun p : ℝ × ℝ => σ * p.1 + p.2) ⁻¹' Iic (-a)) =
      1 - mixCdf (ν.map fun x => -x) σ a := by
    rw [← map_measureReal_apply hm measurableSet_Iic]
    change (smoothLaw ν σ).real (Iic (-a)) = _
    rw [← cdf_eq_real, hF, mixCdf_map_neg]
    ring
  exact (measureReal_mono hsub).trans ((measureReal_union_le _ _).trans (by rw [h1, h2]))

/-- ‖f‖_p ≤ A from E|f|^N ≤ A^N for an integer N ≥ p (probability space). -/
theorem eLpNorm_le_of_integral_pow_le {α : Type*} [MeasurableSpace α] {μ : Measure α} [IsProbabilityMeasure μ]
    {f : α → ℝ} (hf : AEStronglyMeasurable f μ) {p : ℝ} {N : ℕ} (hN : 1 ≤ N) (hpN : p ≤ N)
    (hI : Integrable (fun x => |f x| ^ N) μ) {A : ℝ} (hA : 0 ≤ A) (h : ∫ x, |f x| ^ N ∂μ ≤ A ^ N) :
    eLpNorm f (ENNReal.ofReal p) μ ≤ ENNReal.ofReal A := by
  have hN0 : (N : ENNReal) ≠ 0 := by exact_mod_cast (by omega : N ≠ 0)
  have hmem : MemLp f N μ := by
    refine (integrable_norm_rpow_iff hf hN0 (ENNReal.natCast_ne_top N)).1 ?_
    simpa [Real.norm_eq_abs, Real.rpow_natCast] using hI
  have hle : ENNReal.ofReal p ≤ N := ENNReal.ofReal_le_of_le_toReal (by rw [ENNReal.toReal_natCast]; exact hpN)
  refine (eLpNorm_le_eLpNorm_of_exponent_le hle).trans ?_
  rw [hmem.eLpNorm_eq_integral_rpow_norm hN0 (ENNReal.natCast_ne_top N)]
  refine ENNReal.ofReal_le_ofReal ?_
  simp only [ENNReal.toReal_natCast, Real.norm_eq_abs, Real.rpow_natCast]
  calc (∫ x, |f x| ^ N ∂μ) ^ (N : ℝ)⁻¹ ≤ (A ^ N) ^ (N : ℝ)⁻¹ :=
        Real.rpow_le_rpow (integral_nonneg fun _ => by positivity) h (by positivity)
    _ = A := Real.pow_rpow_inv_natCast hA (by omega)

/-! ### Assembly -/

/-- **Large σ** (plan §2.2 (h)): with the good-set error A ≤ β, a bad set of probability ≤ 2σ^{−6N} and σ^{−2} ≤ β,
    E|Y − Q(Y)|^N ≤ (2 + K)β^N; the bad set is paid by AM–GM against E|Y − Q(Y)|^{2N} at the level σ^{4N}. -/
theorem integral_swapGap_pow_le [IsProbabilityMeasure ν] {m : ℕ → ℝ} (hc : InClass m ν) (hσ1 : 1 ≤ σ) (N : ℕ)
    {T₁ ε β : ℝ} (hε0 : 0 ≤ ε) (hε : ε ≤ 1 / 2)
    (hup : ∀ t ∈ Icc 0 T₁, |(1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * t)) / (1 - normCdf t) - 1| ≤ ε)
    (hlo : ∀ t ∈ Icc 0 T₁,
      |(1 - mixCdf (ν.map fun x => -x) σ (Real.sqrt (σ ^ 2 + 1) * t)) / (1 - normCdf t) - 1| ≤ ε)
    (htail : ((gaussianReal 0 1).prod ν).real {p | Real.sqrt (σ ^ 2 + 1) * T₁ < |σ * p.1 + p.2|} ≤
      2 * (σ ^ (6 * N))⁻¹)
    (hA : Real.sqrt (σ ^ 2 + 1) * (2 * ε / normPdf 1) ≤ β) (hβ : (σ ^ 2)⁻¹ ≤ β) :
    ∫ p, |swapGap ν σ p| ^ N ∂(gaussianReal 0 1).prod ν ≤
      (2 + 3 ^ (2 * N) * (gaussMom (2 * N) + m (2 * N) + 2 ^ (2 * N) * gaussMom (2 * N))) * β ^ N := by
  set μ := (gaussianReal 0 1).prod ν
  have hσ0 : 0 < σ := by linarith
  set S := {p : ℝ × ℝ | Real.sqrt (σ ^ 2 + 1) * T₁ < |σ * p.1 + p.2|}
  have hSm : MeasurableSet S := measurableSet_lt measurable_const (by fun_prop)
  set A := Real.sqrt (σ ^ 2 + 1) * (2 * ε / normPdf 1)
  have hA0 : 0 ≤ A := by
    have := normPdf_pos 1
    positivity
  set P := σ ^ (2 * N)
  have hP1 : 1 ≤ P := one_le_pow₀ hσ1
  have hP0 : 0 < P := by linarith
  obtain ⟨hI2, hM2⟩ := moment_swapGap hc hσ0 (2 * N)
  have hpt : ∀ p, |swapGap ν σ p| ^ N ≤
      A ^ N + |swapGap ν σ p| ^ (2 * N) / (2 * P ^ 2) + P ^ 2 / 2 * S.indicator 1 p := by
    intro p
    have h1 : 0 ≤ |swapGap ν σ p| ^ (2 * N) / (2 * P ^ 2) := by positivity
    have hAN := pow_nonneg hA0 N
    by_cases hp : p ∈ S
    · rw [Set.indicator_of_mem hp, Pi.one_apply, mul_one]
      set x := |swapGap ν σ p| ^ N
      have hx : |swapGap ν σ p| ^ (2 * N) = x ^ 2 := by rw [pow_mul']
      have key : x ^ 2 / (2 * P ^ 2) + P ^ 2 / 2 - x = (x - P ^ 2) ^ 2 / (2 * P ^ 2) := by
        field_simp
        ring
      have : 0 ≤ (x - P ^ 2) ^ 2 / (2 * P ^ 2) := by positivity
      rw [hx]
      linarith
    · rw [Set.indicator_of_notMem hp, mul_zero, add_zero]
      have hg := abs_sub_swapMap_le hσ0 hε hup hlo (not_lt.1 hp)
      have : |swapGap ν σ p| ^ N ≤ A ^ N := pow_le_pow_left₀ (abs_nonneg _) hg N
      linarith
  have hInd : Integrable (fun p => P ^ 2 / 2 * S.indicator 1 p) μ :=
    ((integrable_const (1 : ℝ)).indicator hSm).const_mul _
  have hR : Integrable (fun p => A ^ N + |swapGap ν σ p| ^ (2 * N) / (2 * P ^ 2)) μ :=
    (integrable_const _).add (hI2.div_const _)
  have e : ∫ p, (A ^ N + |swapGap ν σ p| ^ (2 * N) / (2 * P ^ 2) + P ^ 2 / 2 * S.indicator 1 p) ∂μ =
      A ^ N + (∫ p, |swapGap ν σ p| ^ (2 * N) ∂μ) / (2 * P ^ 2) + P ^ 2 / 2 * μ.real S := by
    rw [integral_add (f := fun p => A ^ N + |swapGap ν σ p| ^ (2 * N) / (2 * P ^ 2)) hR hInd,
      integral_add (integrable_const _) (hI2.div_const _), integral_const, integral_div, integral_const_mul,
      integral_indicator_one hSm]
    simp
    rfl
  have hRI : Integrable (fun p => A ^ N + |swapGap ν σ p| ^ (2 * N) / (2 * P ^ 2) + P ^ 2 / 2 * S.indicator 1 p) μ :=
    hR.add hInd
  have hmono := integral_mono_of_nonneg (ae_of_all _ fun _ => by positivity) hRI (ae_of_all _ hpt)
  rw [e] at hmono
  -- the three terms
  have hg0 : 0 ≤ gaussMom (2 * N) := integral_nonneg fun _ => by positivity
  have hm0 := moment_nonneg hc (2 * N)
  set K := 3 ^ (2 * N) * (gaussMom (2 * N) + m (2 * N) + 2 ^ (2 * N) * gaussMom (2 * N))
  have hK0 : 0 ≤ K := by positivity
  have hs2 : Real.sqrt (σ ^ 2 + 1) ^ (2 * N) ≤ 2 ^ (2 * N) * P := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (Real.sqrt_nonneg _) (Real.sqrt_le_iff.2 ⟨by positivity, by nlinarith⟩) _
  have hI2K : ∫ p, |swapGap ν σ p| ^ (2 * N) ∂μ ≤ K * P := by
    refine hM2.trans ?_
    have h1 : m (2 * N) ≤ m (2 * N) * P := le_mul_of_one_le_right hm0 hP1
    have h2 := mul_le_mul_of_nonneg_right hs2 hg0
    calc 3 ^ (2 * N) * (σ ^ (2 * N) * gaussMom (2 * N) + m (2 * N) + Real.sqrt (σ ^ 2 + 1) ^ (2 * N) *
          gaussMom (2 * N)) ≤ 3 ^ (2 * N) * (P * gaussMom (2 * N) + m (2 * N) * P + 2 ^ (2 * N) * P *
          gaussMom (2 * N)) := by gcongr
      _ = K * P := by ring
  have hβ0 : 0 ≤ β := (inv_nonneg.2 (sq_nonneg σ)).trans hβ
  have hPβ : P⁻¹ ≤ β ^ N := by
    rw [show P = (σ ^ 2) ^ N by rw [← pow_mul], ← inv_pow]
    exact pow_le_pow_left₀ (inv_nonneg.2 (sq_nonneg σ)) hβ N
  have t1 : A ^ N ≤ β ^ N := pow_le_pow_left₀ hA0 hA N
  have t2 : (∫ p, |swapGap ν σ p| ^ (2 * N) ∂μ) / (2 * P ^ 2) ≤ K * β ^ N := by
    rw [div_le_iff₀ (by positivity)]
    have : K * P ≤ K * P⁻¹ * (2 * P ^ 2) := by
      rw [show K * P⁻¹ * (2 * P ^ 2) = 2 * (K * P) by field_simp]
      linarith [mul_nonneg hK0 hP0.le]
    have := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hPβ hK0) (by positivity : (0 : ℝ) ≤ 2 * P ^ 2)
    linarith
  have t3 : P ^ 2 / 2 * μ.real S ≤ β ^ N := by
    have h6 : σ ^ (6 * N) = P ^ 3 := by rw [← pow_mul]; ring_nf
    have := mul_le_mul_of_nonneg_left htail (by positivity : (0 : ℝ) ≤ P ^ 2 / 2)
    rw [h6] at this
    refine this.trans (le_of_eq_of_le ?_ hPβ)
    field_simp
  linarith

/-- **1-D displacement** (plan §2.2, Lemma 2): uniformly over 𝒞(m) and σ > 0,
    ‖Y − Q(Y)‖_p ≤ C·min(1, σ^{−2(1−δ)}) for Y = σZ + w and Q = `swapMap ν σ`. -/
theorem swap_displacement (m : ℕ → ℝ) {p δ : ℝ} (hp : 1 ≤ p) (hδ : δ ∈ Ioo 0 1) : ∃ C : ℝ, ∀ ν : Measure ℝ,
    Std ν → InClass m ν → ∀ σ : ℝ, 0 < σ →
      eLpNorm (swapGap ν σ) (ENNReal.ofReal p) ((gaussianReal 0 1).prod ν) ≤
        ENNReal.ofReal (C * min 1 (σ ^ (-2 * (1 - δ)))) := by
  obtain ⟨N, hN, hpN⟩ : ∃ N : ℕ, 1 ≤ N ∧ p ≤ N :=
    ⟨⌈p⌉₊, Nat.one_le_iff_ne_zero.2 (Nat.ceil_pos.2 (by linarith)).ne', Nat.le_ceil p⟩
  obtain ⟨σ₁, B, hrel⟩ := mix_tail_rel m (c := 48 * N) (by omega)
  obtain ⟨σ₂, habs⟩ := mix_tail_abs m (k := 6 * N) (by omega)
  set B' := |B| + 1
  have hB' : 0 < B' := by positivity
  have hφ := normPdf_pos 1
  obtain ⟨σ₃, h₃⟩ := eventually_atTop.1 ((isLittleO_log_rpow_rpow_atTop 2
    (by linarith [hδ.1] : (0 : ℝ) < 2 * δ)).bound (show (0 : ℝ) < normPdf 1 / (4 * B') by positivity))
  set σ₀ := max (max σ₁ σ₂) (max σ₃ 1)
  have hσ₀1 : 1 ≤ σ₀ := (le_max_right _ _).trans (le_max_right _ _)
  set K := 3 ^ (2 * N) * (gaussMom (2 * N) + m (2 * N) + 2 ^ (2 * N) * gaussMom (2 * N))
  set K₀ := 3 ^ N * (σ₀ ^ N * gaussMom N + |m N| + (σ₀ + 1) ^ N * gaussMom N) + 1
  set β₀ := σ₀ ^ (-2 * (1 - δ))
  have hz : -2 * (1 - δ) ≤ 0 := by nlinarith [hδ.2]
  have hβ₀ : 0 < β₀ := Real.rpow_pos_of_pos (by linarith) _
  have hβ₀1 : β₀ ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hσ₀1 hz
  refine ⟨max (2 + K) (K₀ / β₀), fun ν hs hc σ hσ => ?_⟩
  have := hc.prob
  have hgN : 0 ≤ gaussMom N := integral_nonneg fun _ => by positivity
  have hg2 : 0 ≤ gaussMom (2 * N) := integral_nonneg fun _ => by positivity
  have hm2 := moment_nonneg hc (2 * N)
  have hK : 0 ≤ K := by positivity
  have hmeas : AEStronglyMeasurable (swapGap ν σ) ((gaussianReal 0 1).prod ν) :=
    ((by fun_prop : Measurable fun p : ℝ × ℝ => σ * p.1 + p.2).sub
      ((measurable_swapMap (ν := ν)).comp (measurable_const.prodMk (by fun_prop)))).aestronglyMeasurable
  have hβ0 : 0 ≤ σ ^ (-2 * (1 - δ)) := (Real.rpow_pos_of_pos hσ _).le
  obtain ⟨hIN, hMN⟩ := moment_swapGap hc hσ N
  rcases le_or_gt σ₀ σ with hlarge | hsmall
  · -- large σ
    have hσ1 : 1 ≤ σ := hσ₀1.trans hlarge
    have hσ12 : σ₁ ≤ σ := ((le_max_left _ _).trans (le_max_left _ _)).trans hlarge
    have hσ22 : σ₂ ≤ σ := ((le_max_right _ _).trans (le_max_left _ _)).trans hlarge
    have hσ32 : σ₃ ≤ σ := ((le_max_left _ _).trans (le_max_right _ _)).trans hlarge
    set L := Real.log σ
    have hL0 : 0 ≤ L := Real.log_nonneg hσ1
    have hX : 0 < σ ^ (2 * δ) := Real.rpow_pos_of_pos hσ _
    have hL2 : L ^ 2 ≤ normPdf 1 / (4 * B') * σ ^ (2 * δ) := by
      have h := h₃ σ hσ32
      rwa [Real.norm_eq_abs, Real.norm_eq_abs, Real.rpow_two, abs_of_nonneg (sq_nonneg L), abs_of_pos hX] at h
    have hL2' : 4 * B' * L ^ 2 ≤ normPdf 1 * σ ^ (2 * δ) := by
      calc 4 * B' * L ^ 2 ≤ 4 * B' * (normPdf 1 / (4 * B') * σ ^ (2 * δ)) := by gcongr
        _ = _ := by field_simp
    have hX3 : σ ^ (2 * δ) ≤ σ ^ 3 := by
      rw [← Real.rpow_natCast]
      exact Real.rpow_le_rpow_of_exponent_le hσ1 (by push_cast; linarith [hδ.2])
    set ε := B' * L ^ 2 / σ ^ 3
    have hε0 : 0 ≤ ε := by positivity
    have hε : ε ≤ 1 / 2 := by
      rw [div_le_iff₀ (by positivity)]
      nlinarith [normPdf_le_one 1]
    have hrelε : ∀ ν' : Measure ℝ, Std ν' → InClass m ν' → ∀ t ∈ Icc 0 (tcut ((48 * N : ℕ) : ℝ) σ),
        |(1 - mixCdf ν' σ (Real.sqrt (σ ^ 2 + 1) * t)) / (1 - normCdf t) - 1| ≤ ε := fun ν' hs' hc' t ht =>
      (hrel ν' hs' hc' σ hσ12 t ht).trans (by
        show B * Real.log σ ^ 2 / σ ^ 3 ≤ B' * Real.log σ ^ 2 / σ ^ 3
        gcongr
        exact (le_abs_self B).trans (by linarith))
    have hneg := inClass_map_neg hc
    have := hneg.prob
    have htail : ((gaussianReal 0 1).prod ν).real
        {p | Real.sqrt (σ ^ 2 + 1) * tcut ((48 * N : ℕ) : ℝ) σ < |σ * p.1 + p.2|} ≤ 2 * (σ ^ (6 * N))⁻¹ := by
      have h1 := habs ν hc σ hσ22
      have h2 := habs _ hneg σ hσ22
      rw [show (8 : ℝ) * ((6 * N : ℕ) : ℝ) = ((48 * N : ℕ) : ℝ) by push_cast; ring] at h1 h2
      linarith [measureReal_abs_gt_le (ν := ν) hσ (Real.sqrt (σ ^ 2 + 1) * tcut ((48 * N : ℕ) : ℝ) σ)]
    have hβeq : σ ^ (-2 * (1 - δ)) = σ ^ (2 * δ) * (σ ^ 2)⁻¹ := by
      rw [show -2 * (1 - δ) = 2 * δ + -2 by ring, Real.rpow_add hσ, Real.rpow_neg hσ.le, Real.rpow_two]
    have hsσ : Real.sqrt (σ ^ 2 + 1) ≤ 2 * σ := Real.sqrt_le_iff.2 ⟨by positivity, by nlinarith⟩
    have hA : Real.sqrt (σ ^ 2 + 1) * (2 * ε / normPdf 1) ≤ σ ^ (-2 * (1 - δ)) := by
      rw [hβeq]
      calc Real.sqrt (σ ^ 2 + 1) * (2 * ε / normPdf 1) ≤ 2 * σ * (2 * ε / normPdf 1) := by gcongr
        _ = 4 * B' * L ^ 2 / normPdf 1 * (σ ^ 2)⁻¹ := by
          simp only [ε]
          field_simp
          ring
        _ ≤ _ := by
          gcongr
          rw [div_le_iff₀ hφ]
          linarith
    have hβ : (σ ^ 2)⁻¹ ≤ σ ^ (-2 * (1 - δ)) := by
      rw [hβeq]
      exact le_mul_of_one_le_left (by positivity) (Real.one_le_rpow hσ1 (by linarith [hδ.1]))
    have hI := integral_swapGap_pow_le hc hσ1 N hε0 hε (hrelε ν hs hc)
      (hrelε _ (std_map_neg hs) hneg) htail hA hβ
    have h2K : 2 + K ≤ (2 + K) ^ N := le_self_pow₀ (by linarith) (by omega)
    have hfin := eLpNorm_le_of_integral_pow_le hmeas hN hpN hIN (by positivity : 0 ≤ (2 + K) * σ ^ (-2 * (1 - δ)))
      (hI.trans (by rw [mul_pow]; gcongr))
    refine hfin.trans (ENNReal.ofReal_le_ofReal ?_)
    rw [min_eq_right (Real.rpow_le_one_of_one_le_of_nonpos hσ1 hz)]
    exact mul_le_mul_of_nonneg_right (le_max_left _ _) hβ0
  · -- small σ: the moment bound
    have hK₀ : 1 ≤ K₀ := by
      have : 0 ≤ 3 ^ N * (σ₀ ^ N * gaussMom N + |m N| + (σ₀ + 1) ^ N * gaussMom N) := by positivity
      linarith
    have hsσ : Real.sqrt (σ ^ 2 + 1) ≤ σ₀ + 1 :=
      Real.sqrt_le_iff.2 ⟨by linarith, by nlinarith⟩
    have hI : ∫ q, |swapGap ν σ q| ^ N ∂(gaussianReal 0 1).prod ν ≤ K₀ ^ N := by
      refine hMN.trans (le_trans ?_ (le_self_pow₀ hK₀ (by omega)))
      have h1 : σ ^ N ≤ σ₀ ^ N := pow_le_pow_left₀ hσ.le hsmall.le N
      have h2 : Real.sqrt (σ ^ 2 + 1) ^ N ≤ (σ₀ + 1) ^ N := pow_le_pow_left₀ (Real.sqrt_nonneg _) hsσ N
      have : 3 ^ N * (σ ^ N * gaussMom N + m N + Real.sqrt (σ ^ 2 + 1) ^ N * gaussMom N) ≤
          3 ^ N * (σ₀ ^ N * gaussMom N + |m N| + (σ₀ + 1) ^ N * gaussMom N) := by
        gcongr
        exact le_abs_self _
      linarith
    refine (eLpNorm_le_of_integral_pow_le hmeas hN hpN hIN (by linarith) hI).trans (ENNReal.ofReal_le_ofReal ?_)
    have hmin : β₀ ≤ min 1 (σ ^ (-2 * (1 - δ))) :=
      le_min hβ₀1 (Real.rpow_le_rpow_of_nonpos hσ hsmall.le hz)
    calc K₀ = K₀ / β₀ * β₀ := by field_simp
      _ ≤ max (2 + K) (K₀ / β₀) * min 1 (σ ^ (-2 * (1 - δ))) :=
        mul_le_mul (le_max_right _ _) hmin hβ₀.le ((div_pos (by linarith) hβ₀).le.trans (le_max_right _ _))

end TensorEngine.Programs.OuterNG.Swap
