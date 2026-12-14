/- Calculus of the pair (absolutely continuous function, a.e. derivative) that `Along acPair` is built from. -/
import Mathlib.MeasureTheory.Integral.IntervalIntegral.LebesgueDifferentiationThm
import TensorEngine.Proofs.DyckTracking.Cube

open MeasureTheory Set Filter Real

noncomputable section

namespace TensorEngine.DyckTracking

local notation "U" => (volume.restrict (Ioc (0 : ℝ) 1))

variable {f g f' g' : ℝ → ℝ}

lemma acPair.hasDerivAt (h : acPair f f') : ∀ᵐ t ∂U, HasDerivAt f (f' t) t := by
  filter_upwards [ae_restrict_of_ae h.1.ae_differentiableAt, ae_restrict_mem measurableSet_Ioc, h.2]
    with t h1 h2 h3
  rw [h3]
  exact (h1 (by rw [uIcc_of_le zero_le_one]; exact Ioc_subset_Icc_self h2)).hasDerivAt

lemma acPair.of_hasDerivAt (hf : AbsolutelyContinuousOnInterval f 0 1) (h : ∀ᵐ t ∂U, HasDerivAt f (f' t) t) :
    acPair f f' :=
  ⟨hf, h.mono fun _ ht => ht.deriv.symm⟩

lemma acPair.const (c : ℝ) : acPair (fun _ => c) (fun _ => 0) :=
  acPair.of_hasDerivAt (LipschitzWith.const c).lipschitzOnWith.absolutelyContinuousOnInterval
    (Eventually.of_forall fun _ => hasDerivAt_const _ _)

lemma acPair.add (hf : acPair f f') (hg : acPair g g') :
    acPair (fun t => f t + g t) (fun t => f' t + g' t) :=
  acPair.of_hasDerivAt (hf.1.fun_add hg.1)
    ((hf.hasDerivAt.and hg.hasDerivAt).mono fun _ h => h.1.add h.2)

lemma acPair.mul (hf : acPair f f') (hg : acPair g g') :
    acPair (fun t => f t * g t) (fun t => f' t * g t + f t * g' t) :=
  acPair.of_hasDerivAt (hf.1.fun_mul hg.1)
    ((hf.hasDerivAt.and hg.hasDerivAt).mono fun _ h => h.1.mul h.2)

lemma acPair.const_mul (c : ℝ) (hf : acPair f f') : acPair (fun t => c * f t) (fun t => c * f' t) := by
  simpa using (acPair.const c).mul hf

lemma acPair.sub (hf : acPair f f') (hg : acPair g g') :
    acPair (fun t => f t - g t) (fun t => f' t - g' t) := by
  simpa [sub_eq_add_neg] using hf.add (hg.const_mul (-1))

lemma acPair.congr {h h' : ℝ → ℝ} (hf : acPair f f') (he : ∀ t ∈ Icc (0 : ℝ) 1, f t = h t)
    (hd : ∀ᵐ t ∂U, HasDerivAt h (h' t) t) : acPair h h' :=
  acPair.of_hasDerivAt (hf.1.congr fun t ht => by rw [uIcc_of_le zero_le_one] at ht; exact he t ht) hd

lemma AbsolutelyContinuousOnInterval.prodMk {a b : ℝ} {m q : ℝ → ℝ}
    (hm : AbsolutelyContinuousOnInterval m a b) (hq : AbsolutelyContinuousOnInterval q a b) :
    AbsolutelyContinuousOnInterval (fun t => (m t, q t)) a b := by
  rw [absolutelyContinuousOnInterval_iff] at *
  intro ε hε
  obtain ⟨d1, hd1, h1⟩ := hm (ε / 2) (by positivity)
  obtain ⟨d2, hd2, h2⟩ := hq (ε / 2) (by positivity)
  refine ⟨min d1 d2, lt_min hd1 hd2, fun E hE hs => ?_⟩
  have e1 := h1 E hE (hs.trans_le (min_le_left _ _))
  have e2 := h2 E hE (hs.trans_le (min_le_right _ _))
  calc _ ≤ ∑ i ∈ Finset.range E.1, (dist (m (E.2 i).1) (m (E.2 i).2) + dist (q (E.2 i).1) (q (E.2 i).2)) :=
        Finset.sum_le_sum fun i _ => by
          rw [Prod.dist_eq]
          exact max_le (le_add_of_nonneg_right dist_nonneg) (le_add_of_nonneg_left dist_nonneg)
    _ < ε := by
        rw [Finset.sum_add_distrib]
        linarith

/-- A C¹ function of two absolutely continuous coordinates, staying in a compact convex set inside its domain. -/
lemma acPair.comp2 {Φ Φ₁ Φ₂ : ℝ × ℝ → ℝ} {O K : Set (ℝ × ℝ)} {m m' q q' : ℝ → ℝ} (hO : IsOpen O)
    (hΦ : ContDiffOn ℝ 1 Φ O) (h1 : ∀ z ∈ O, HasDerivAt (fun a => Φ (a, z.2)) (Φ₁ z) z.1)
    (h2 : ∀ z ∈ O, HasDerivAt (fun b => Φ (z.1, b)) (Φ₂ z) z.2) (hK : IsCompact K) (hc : Convex ℝ K)
    (hKO : K ⊆ O) (hr : ∀ t ∈ Icc (0 : ℝ) 1, (m t, q t) ∈ K) (hm : acPair m m') (hq : acPair q q') :
    acPair (fun t => Φ (m t, q t)) (fun t => Φ₁ (m t, q t) * m' t + Φ₂ (m t, q t) * q' t) := by
  obtain ⟨L, hL⟩ := (hΦ.mono hKO).exists_lipschitzOnWith one_ne_zero hc hK
  refine acPair.of_hasDerivAt (hL.comp_absolutelyContinuousOnInterval (g := fun t => (m t, q t))
    (fun t ht => hr t (by rwa [uIcc_of_le zero_le_one] at ht)) (AbsolutelyContinuousOnInterval.prodMk hm.1 hq.1)) ?_
  filter_upwards [hm.hasDerivAt, hq.hasDerivAt, ae_restrict_mem measurableSet_Ioc] with t ht1 ht2 ht3
  have hzO := hKO (hr t (Ioc_subset_Icc_self ht3))
  have hd := ((hΦ.differentiableOn one_ne_zero).differentiableAt (hO.mem_nhds hzO)).hasFDerivAt
  have e1 : HasDerivAt (fun a => Φ (a, q t)) (fderiv ℝ Φ (m t, q t) (1, 0)) (m t) :=
    hd.comp_hasDerivAt (m t) ((hasDerivAt_id (m t)).prodMk (hasDerivAt_const (m t) (q t)))
  have e2 : HasDerivAt (fun b => Φ (m t, b)) (fderiv ℝ Φ (m t, q t) (0, 1)) (q t) :=
    hd.comp_hasDerivAt (q t) ((hasDerivAt_const (q t) (m t)).prodMk (hasDerivAt_id (q t)))
  have e3 : (m' t, q' t) = m' t • ((1 : ℝ), (0 : ℝ)) + q' t • ((0 : ℝ), (1 : ℝ)) := by
    ext <;> simp
  have hc : HasDerivAt (fun t => Φ (m t, q t)) (fderiv ℝ Φ (m t, q t) (m' t, q' t)) t :=
    hd.comp_hasDerivAt t (ht1.prodMk ht2)
  rwa [e3, map_add, map_smul, map_smul, e1.unique (h1 _ hzO), e2.unique (h2 _ hzO), smul_eq_mul, smul_eq_mul,
    mul_comm (m' t), mul_comm (q' t)] at hc

/-- A function with an integrable derivative on the interval is absolutely continuous with that derivative. -/
lemma primitive.acPair {f g : ℝ → ℝ} (h : primitive f g) : acPair f g := by
  have hi : IntervalIntegrable g volume 0 1 :=
    (intervalIntegrable_iff_integrableOn_Ioc_of_le zero_le_one).mpr h.1
  have hF := hi.absolutelyContinuousOnInterval_intervalIntegral (c := 0) (by simp)
  have he : ∀ t ∈ Icc (0 : ℝ) 1, f t = f 0 + ∫ v in (0 : ℝ)..t, g v := fun t ht => by
    rw [intervalIntegral.integral_of_le ht.1, ← h.2 t ht]
    ring
  refine ⟨((LipschitzWith.const (f 0)).lipschitzOnWith.absolutelyContinuousOnInterval.add hF).congr
    fun t ht => by rw [uIcc_of_le zero_le_one] at ht; exact (he t ht).symm, ?_⟩
  have h1 : ∀ᵐ x ∂(volume : Measure ℝ), x ≠ 1 := by simp [ae_iff, measure_singleton]
  filter_upwards [ae_restrict_of_ae hi.ae_hasDerivAt_integral, ae_restrict_of_ae h1,
    ae_restrict_mem measurableSet_Ioc] with x hx hx1 hxm
  have hx0 := hx (by rw [uIcc_of_le zero_le_one]; exact Ioc_subset_Icc_self hxm) 0 (by simp)
  have hn : Ioo (0 : ℝ) 1 ∈ nhds x := Ioo_mem_nhds hxm.1 (lt_of_le_of_ne hxm.2 hx1)
  have := (hx0.const_add (f 0)).congr_of_eventuallyEq
    (Filter.eventually_of_mem hn fun t ht => he t (Ioo_subset_Icc_self ht))
  exact this.deriv.symm

/-- Differentiation under the integral sign for families of absolutely continuous sections. -/
lemma acPair.integral {H H' : ℝ → ℝ → ℝ} {E : ℝ → ℝ} (hm : Measurable (Function.uncurry H))
    (hm' : Measurable (Function.uncurry H')) (ha : ∀ y, acPair (H y) (H' y)) (hE : Integrable E)
    (hb : ∀ y, ∀ t ∈ Icc (0 : ℝ) 1, |H y t| ≤ E y) (hb' : ∀ y, ∀ t ∈ Icc (0 : ℝ) 1, |H' y t| ≤ E y) :
    acPair (fun t => ∫ y, H y t) (fun t => ∫ y, H' y t) := by
  have hint (t) (ht : t ∈ Icc (0 : ℝ) 1) : Integrable (fun y => H y t) :=
    hE.mono' (hm.comp (measurable_id.prodMk measurable_const)).aestronglyMeasurable
      (Eventually.of_forall fun y => (norm_eq_abs _).trans_le (hb y t ht))
  have hP (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) :
      Integrable (Function.uncurry H') (volume.prod (volume.restrict (Ioc 0 t))) := by
    refine (hE.comp_fst _).mono' hm'.aestronglyMeasurable ?_
    filter_upwards [Measure.quasiMeasurePreserving_snd.ae (ae_restrict_mem measurableSet_Ioc)] with z hz
    exact (norm_eq_abs _).trans_le (hb' _ _ ⟨hz.1.le, hz.2.trans ht.2⟩)
  refine primitive.acPair ⟨?_, fun t ht => ?_⟩
  · have := hP 1 ⟨zero_le_one, le_rfl⟩
    simpa using this.integral_prod_right
  · rw [← integral_sub (hint t ht) (hint 0 ⟨le_rfl, zero_le_one⟩)]
    have := integral_integral_swap (hP t ht)
    rw [← this]
    refine integral_congr_ae (Eventually.of_forall fun y => ?_)
    exact (ha y).primitive.2 t ht

end TensorEngine.DyckTracking
