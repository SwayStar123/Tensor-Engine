/- The Gaussian-smoothed law of the S7 1-D lemma (plan §2.2 (b)–(f)). For w ~ ν ∈ 𝒞(m) (`Univ.Std`, `Univ.InClass m`),
   Z ~ N(0,1) independent and σ > 0, Y = σZ + w has CDF F(y) = E Φ((y − w)/σ) (`mixCdf`). With s² = σ² + 1, the upper
   tail of Y/s is relatively close to the Gaussian one on [0, T₁], T₁ = √(c·log σ):
   |(1 − F(st))/Φ̄(t) − 1| ≤ B(log σ)²/σ³ (`mix_tail_rel`), through the density ratio of Y/s against φ, expanded to
   second order in w (the variance cancels exactly, the third moment leaves σ⁻³); P(Y > sT₁) ≤ σ^{−k} for
   T₁ = √(8k·log σ) (`mix_tail_abs`). Fang–Koike–Su (arXiv:2609.11557, Prop 2.1 at d = 1) give the sharp quantile
   rate C_p/(σ² + 1) without the log. -/
import TensorEngine.Proofs.ErfBridge.Erfc
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.Programs.Univ.Defs

open MeasureTheory ProbabilityTheory Set Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterNG.Swap

open Univ Ops Gelu

/-- F_{ν,σ}(y) = E Φ((y − w)/σ), the CDF of σZ + w (`cdf_mix`). -/
def mixCdf (ν : Measure ℝ) (σ y : ℝ) : ℝ := ∫ w, normCdf ((y - w) / σ) ∂ν

variable {ν : Measure ℝ} {σ : ℝ}

theorem cdf_mix [IsProbabilityMeasure ν] (hσ : 0 < σ) :
    ⇑(cdf (((gaussianReal 0 1).prod ν).map fun p => σ * p.1 + p.2)) = mixCdf ν σ := by
  ext y
  have hm : Measurable fun p : ℝ × ℝ => σ * p.1 + p.2 := by fun_prop
  have hpre : ∀ w, (fun z => (z, w)) ⁻¹' ((fun p : ℝ × ℝ => σ * p.1 + p.2) ⁻¹' Iic y) = Iic ((y - w) / σ) := by
    intro w
    ext z
    simp only [mem_preimage, mem_Iic, le_div_iff₀ hσ]
    constructor <;> intro h <;> linarith
  rw [cdf_eq_real, map_measureReal_apply hm measurableSet_Iic, measureReal_def,
    Measure.prod_apply_symm (measurableSet_Iic.preimage hm)]
  simp_rw [hpre, ← ofReal_cdf]
  show _ = ∫ w, cdf (gaussianReal 0 1) ((y - w) / σ) ∂ν
  rw [integral_eq_lintegral_of_nonneg_ae (ae_of_all _ fun _ => cdf_nonneg _ _)
    ((continuous_normCdf.comp (by fun_prop : Continuous fun w : ℝ => (y - w) / σ)).aestronglyMeasurable)]

theorem mixCdf_nonneg [IsProbabilityMeasure ν] (y : ℝ) : 0 ≤ mixCdf ν σ y :=
  integral_nonneg fun _ => normCdf_nonneg _

theorem mixCdf_le_one [IsProbabilityMeasure ν] (y : ℝ) : mixCdf ν σ y ≤ 1 := by
  have h := integral_mono_of_nonneg (ae_of_all ν fun w => normCdf_nonneg ((y - w) / σ)) (integrable_const (1 : ℝ))
    (ae_of_all _ fun w => normCdf_le_one ((y - w) / σ))
  rw [mixCdf]
  simpa using h

/-- Reflection: w ↦ −w turns F(y) into 1 − F(−y). -/
theorem mixCdf_map_neg [IsProbabilityMeasure ν] (y : ℝ) :
    mixCdf (ν.map fun x => -x) σ y = 1 - mixCdf ν σ (-y) := by
  have hc : Continuous fun w : ℝ => normCdf ((y - w) / σ) := continuous_normCdf.comp (by fun_prop)
  rw [mixCdf, integral_map (by fun_prop) hc.aestronglyMeasurable, mixCdf]
  have h : ∀ w, normCdf ((y - -w) / σ) = 1 - normCdf ((-y - w) / σ) := fun w => by
    rw [← normCdf_neg]
    congr 1
    ring
  simp_rw [h]
  have hc' : Continuous fun w : ℝ => normCdf ((-y - w) / σ) := continuous_normCdf.comp (by fun_prop)
  rw [integral_sub (integrable_const (1 : ℝ)) ((integrable_const (1 : ℝ)).mono hc'.aestronglyMeasurable
    (ae_of_all _ fun w => by simpa [abs_of_nonneg (normCdf_nonneg _)] using normCdf_le_one _))]
  simp

theorem std_map_neg {ν : Measure ℝ} (h : Std ν) : Std (ν.map fun x => -x) := by
  have := h.prob
  have hm : AEMeasurable (fun x : ℝ => -x) ν := by fun_prop
  refine ⟨inferInstance, ?_, ?_, ?_⟩
  · exact (integrable_map_measure (by fun_prop) hm).2 (by simpa [Function.comp_def] using h.int)
  · rw [integral_map hm (by fun_prop), integral_neg, h.mean, neg_zero]
  · rw [integral_map hm (by fun_prop)]
    simpa using h.var

theorem inClass_map_neg {m : ℕ → ℝ} {ν : Measure ℝ} (h : InClass m ν) : InClass m (ν.map fun x => -x) := by
  have := h.prob
  have hm : AEMeasurable (fun x : ℝ => -x) ν := by fun_prop
  refine ⟨inferInstance, ?_, ?_, fun k => ⟨?_, ?_⟩⟩
  · rw [integral_map hm (by fun_prop), integral_neg, h.mean, neg_zero]
  · rw [integral_map hm (by fun_prop)]
    simpa using h.var_le
  · exact (integrable_map_measure (by fun_prop) hm).2 (by simpa [Function.comp_def] using (h.mom k).1)
  · rw [integral_map hm (by fun_prop)]
    simpa using (h.mom k).2

/-! ### Second-order exponential bounds -/

theorem abs_exp_sub_quad_le {h : ℝ} (hh : |h| ≤ 1) : |Real.exp h - (1 + h + h ^ 2 / 2)| ≤ |h| ^ 3 := by
  have := Real.exp_bound hh (n := 3) (by norm_num)
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at this
  norm_num at this
  calc _ = |Real.exp h - (1 + h + h ^ 2 / 2)| := rfl
    _ ≤ |h| ^ 3 * (4 / 18) := by convert this using 2; ring
    _ ≤ |h| ^ 3 := by nlinarith [pow_nonneg (abs_nonneg h) 3]

/-- e^h ≥ 1 + h + h²/2 − |h|³ for every h. -/
theorem exp_ge_quad (h : ℝ) : 1 + h + h ^ 2 / 2 - |h| ^ 3 ≤ Real.exp h := by
  rcases le_total 0 h with hh | hh
  · nlinarith [Real.quadratic_le_exp_of_nonneg hh, pow_nonneg (abs_nonneg h) 3]
  rcases le_total (-1) h with h1 | h1
  · have := abs_exp_sub_quad_le (abs_le.2 ⟨h1, by linarith⟩)
    linarith [neg_abs_le (Real.exp h - (1 + h + h ^ 2 / 2))]
  · rw [abs_of_nonpos hh]
    nlinarith [Real.exp_pos h]

/-- e^h ≤ 1 + h + h²/2 + |h|³ for h ≤ 1. -/
theorem exp_le_quad {h : ℝ} (hh : h ≤ 1) : Real.exp h ≤ 1 + h + h ^ 2 / 2 + |h| ^ 3 := by
  rcases le_total (-1) h with h1 | h1
  · have := abs_exp_sub_quad_le (abs_le.2 ⟨h1, hh⟩)
    linarith [le_abs_self (Real.exp h - (1 + h + h ^ 2 / 2))]
  · rw [abs_of_nonpos (by linarith)]
    nlinarith [Real.exp_le_one_iff.2 (by linarith : h ≤ 0)]

/-- Pointwise: with h = aw − εw²/2, |e^h − (1 + h + h²/2)| ≤ |h|³ + e^E·|w|^r/K^r once |a|K ≤ 1 and h ≤ E. -/
theorem abs_exp_sub_quad_le_trunc {a ε K E w : ℝ} (hε : 0 ≤ ε) (hK : 0 < K) (haK : |a| * K ≤ 1)
    (hE : a * w - ε * w ^ 2 / 2 ≤ E) (r : ℕ) :
    |Real.exp (a * w - ε * w ^ 2 / 2) - (1 + (a * w - ε * w ^ 2 / 2) + (a * w - ε * w ^ 2 / 2) ^ 2 / 2)| ≤
      |a * w - ε * w ^ 2 / 2| ^ 3 + Real.exp E * (|w| ^ r / K ^ r) := by
  set h := a * w - ε * w ^ 2 / 2
  have hlo := exp_ge_quad h
  have hpos : 0 ≤ Real.exp E * (|w| ^ r / K ^ r) := by positivity
  rcases le_total |w| K with hw | hw
  · have hh : h ≤ 1 := by
      have : a * w ≤ |a| * K := (le_abs_self _).trans (by rw [abs_mul]; gcongr)
      have : 0 ≤ ε * w ^ 2 := mul_nonneg hε (sq_nonneg w)
      simp only [h]
      linarith
    rw [abs_le]
    constructor <;> linarith [exp_le_quad hh]
  · have h1 : 1 ≤ |w| ^ r / K ^ r := by
      rw [le_div_iff₀ (by positivity), one_mul]
      exact pow_le_pow_left₀ hK.le hw r
    have hq : 0 ≤ 1 + h + h ^ 2 / 2 := by nlinarith [sq_nonneg (h + 1)]
    rw [abs_le]
    constructor
    · linarith [pow_nonneg (abs_nonneg h) 3]
    · nlinarith [Real.exp_le_exp.2 hE, Real.exp_pos E, pow_nonneg (abs_nonneg h) 3]

theorem integrable_pow_of_inClass {m : ℕ → ℝ} (hc : InClass m ν) (k : ℕ) : Integrable (fun w => w ^ k) ν :=
  (hc.mom k).1.mono (by fun_prop) (ae_of_all _ fun w => by simp)

theorem abs_integral_pow_le {m : ℕ → ℝ} (hc : InClass m ν) (k : ℕ) : |∫ w, w ^ k ∂ν| ≤ m k :=
  (abs_integral_le_integral_abs).trans (by simpa using (hc.mom k).2)

/-- **Second-order expansion** of A(a) = E exp(aw − εw²/2) (plan §2.2 (c)): the mean and variance of w make it
    1 − ε/2 + a²/2 up to the third moment, the fourth-moment term and a truncated tail beyond |w| = K. -/
theorem integral_exp_quad {m : ℕ → ℝ} (hs : Std ν) (hc : InClass m ν) {a ε K E : ℝ} (hε : 0 ≤ ε) (hK : 0 < K)
    (haK : |a| * K ≤ 1) (hE : ∀ w, a * w - ε * w ^ 2 / 2 ≤ E) (r : ℕ) :
    |∫ w, Real.exp (a * w - ε * w ^ 2 / 2) ∂ν - (1 - ε / 2 + a ^ 2 / 2)| ≤
      |a| * ε / 2 * m 3 + ε ^ 2 / 8 * m 4 + (4 * |a| ^ 3 * m 3 + ε ^ 3 / 2 * m 6 + Real.exp E * (m r / K ^ r)) := by
  have := hc.prob
  set h : ℝ → ℝ := fun w => a * w - ε * w ^ 2 / 2
  have hP := integrable_pow_of_inClass hc
  have hexp : Integrable (fun w => Real.exp (h w)) ν :=
    (integrable_const (Real.exp E)).mono (by fun_prop) (ae_of_all _ fun w => by
      simp only [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
      exact Real.exp_le_exp.2 (hE w))
  -- the quadratic Taylor polynomial is a polynomial of degree 4 in w
  set c : Fin 5 → ℝ := ![1, a, (a ^ 2 - ε) / 2, -(a * ε / 2), ε ^ 2 / 8]
  have hpoly : ∀ w, 1 + h w + h w ^ 2 / 2 = ∑ k, c k * w ^ (k : ℕ) := fun w => by
    simp [c, h, Fin.sum_univ_five]
    ring
  have hpolyI : Integrable (fun w => 1 + h w + h w ^ 2 / 2) ν := by
    simp_rw [hpoly]
    exact integrable_finsetSum _ fun (k : Fin 5) _ => (hP k).const_mul (c k)
  have hI : ∫ w, (1 + h w + h w ^ 2 / 2) ∂ν = 1 - ε / 2 + a ^ 2 / 2 + (-(a * ε / 2) * ∫ w, w ^ 3 ∂ν +
      ε ^ 2 / 8 * ∫ w, w ^ 4 ∂ν) := by
    simp_rw [hpoly]
    rw [integral_finsetSum _ fun (k : Fin 5) _ => (hP k).const_mul (c k)]
    simp only [integral_const_mul, Fin.sum_univ_five]
    have h0 : ∫ w, w ^ 0 ∂ν = 1 := by simp
    have h1 : ∫ w, w ^ 1 ∂ν = 0 := by simpa using hs.mean
    simp only [Fin.val_zero, Fin.val_one, Fin.val_two, h0, h1, c]
    simp [hs.var]
    ring
  have hcub : ∀ w, |h w| ^ 3 ≤ 4 * |a| ^ 3 * |w| ^ 3 + ε ^ 3 / 2 * |w| ^ 6 := fun w => by
    have h1 : |h w| ≤ |a| * |w| + ε / 2 * |w| ^ 2 := by
      refine (abs_sub _ _).trans ?_
      rw [abs_mul, abs_div, abs_mul, abs_of_nonneg hε, abs_pow, abs_two]
      ring_nf
      rfl
    have key : ∀ x y : ℝ, 0 ≤ x → 0 ≤ y → (x + y) ^ 3 ≤ 4 * (x ^ 3 + y ^ 3) := fun x y hx hy => by
      nlinarith [mul_nonneg (add_nonneg hx hy) (sq_nonneg (x - y))]
    calc |h w| ^ 3 ≤ (|a| * |w| + ε / 2 * |w| ^ 2) ^ 3 := pow_le_pow_left₀ (abs_nonneg _) h1 3
      _ ≤ 4 * ((|a| * |w|) ^ 3 + (ε / 2 * |w| ^ 2) ^ 3) := key _ _ (by positivity) (by positivity)
      _ = _ := by ring
  have hmain : |∫ w, (Real.exp (h w) - (1 + h w + h w ^ 2 / 2)) ∂ν| ≤
      4 * |a| ^ 3 * m 3 + ε ^ 3 / 2 * m 6 + Real.exp E * (m r / K ^ r) := by
    refine (abs_integral_le_integral_abs).trans ?_
    have hb : Integrable (fun w => 4 * |a| ^ 3 * |w| ^ 3 + ε ^ 3 / 2 * |w| ^ 6 +
        Real.exp E * (|w| ^ r / K ^ r)) ν :=
      (((hc.mom 3).1.const_mul _).add ((hc.mom 6).1.const_mul _)).add (((hc.mom r).1.div_const _).const_mul _)
    refine (integral_mono_of_nonneg (ae_of_all _ fun _ => abs_nonneg _) hb (ae_of_all _ fun w =>
      (abs_exp_sub_quad_le_trunc hε hK haK (hE w) r).trans (by linarith [hcub w]))).trans ?_
    have h12 : Integrable (fun w => 4 * |a| ^ 3 * |w| ^ 3 + ε ^ 3 / 2 * |w| ^ 6) ν :=
      ((hc.mom 3).1.const_mul _).add ((hc.mom 6).1.const_mul _)
    rw [integral_add h12 (((hc.mom r).1.div_const _).const_mul _),
      integral_add ((hc.mom 3).1.const_mul _) ((hc.mom 6).1.const_mul _),
      integral_const_mul, integral_const_mul, integral_const_mul, integral_div]
    gcongr
    exacts [(hc.mom 3).2, (hc.mom 6).2, (hc.mom r).2]
  have hsplit : ∫ w, Real.exp (h w) ∂ν = ∫ w, (Real.exp (h w) - (1 + h w + h w ^ 2 / 2)) ∂ν +
      ∫ w, (1 + h w + h w ^ 2 / 2) ∂ν := by
    rw [integral_sub hexp hpolyI]
    ring
  have h3 : |-(a * ε / 2) * ∫ w, w ^ 3 ∂ν| ≤ |a| * ε / 2 * m 3 := by
    rw [abs_mul, abs_neg, abs_div, abs_mul, abs_of_nonneg hε, abs_two]
    gcongr
    exact abs_integral_pow_le hc 3
  have h4 : |ε ^ 2 / 8 * ∫ w, w ^ 4 ∂ν| ≤ ε ^ 2 / 8 * m 4 := by
    rw [abs_mul, abs_of_nonneg (by positivity)]
    gcongr
    exact abs_integral_pow_le hc 4
  show |∫ w, Real.exp (h w) ∂ν - _| ≤ _
  rw [hsplit, hI]
  calc _ = |∫ w, (Real.exp (h w) - (1 + h w + h w ^ 2 / 2)) ∂ν + (-(a * ε / 2) * ∫ w, w ^ 3 ∂ν) +
        ε ^ 2 / 8 * ∫ w, w ^ 4 ∂ν| := by ring_nf
    _ ≤ _ := by
      refine (abs_add_le _ _).trans ?_
      refine (add_le_add (abs_add_le _ _) h4).trans ?_
      linarith [hmain, h3]

/-! ### The density ratio of Y/s against φ -/

/-- The density ratio R(τ) of Y/s against φ (plan §2.2 (b)): (s/σ)·e^{−τ²/(2σ²)}·E exp(aw − εw²/2) with
    s = √(σ² + 1), a = sτ/σ², ε = 1/σ². -/
def mixRatio (ν : Measure ℝ) (σ τ : ℝ) : ℝ :=
  Real.sqrt (σ ^ 2 + 1) / σ * Real.exp (-(τ ^ 2 / (2 * σ ^ 2))) *
    ∫ w, Real.exp (Real.sqrt (σ ^ 2 + 1) * τ / σ ^ 2 * w - (σ ^ 2)⁻¹ * w ^ 2 / 2) ∂ν

theorem normPdf_le_one (x : ℝ) : normPdf x ≤ 1 := by
  have h1 : (Real.sqrt (2 * Real.pi))⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (by linarith [sqrt_two_pi_ge])
  have h2 : Real.exp (-x ^ 2 / 2) ≤ 1 := Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg x])
  unfold normPdf
  nlinarith [Real.exp_pos (-x ^ 2 / 2), inv_nonneg.2 (Real.sqrt_nonneg (2 * Real.pi))]

/-- (s/σ)·φ((sτ − w)/σ) = φ(τ)·(s/σ)·e^{−τ²/(2σ²)}·e^{aw − εw²/2}: the density of Y/s, factored. -/
theorem density_factor (hσ : σ ≠ 0) (τ w : ℝ) :
    Real.sqrt (σ ^ 2 + 1) / σ * normPdf ((Real.sqrt (σ ^ 2 + 1) * τ - w) / σ) =
      normPdf τ * (Real.sqrt (σ ^ 2 + 1) / σ * Real.exp (-(τ ^ 2 / (2 * σ ^ 2))) *
        Real.exp (Real.sqrt (σ ^ 2 + 1) * τ / σ ^ 2 * w - (σ ^ 2)⁻¹ * w ^ 2 / 2)) := by
  have hs : Real.sqrt (σ ^ 2 + 1) ^ 2 = σ ^ 2 + 1 := Real.sq_sqrt (by positivity)
  unfold normPdf
  have : Real.exp (-((Real.sqrt (σ ^ 2 + 1) * τ - w) / σ) ^ 2 / 2) = Real.exp (-τ ^ 2 / 2) *
      (Real.exp (-(τ ^ 2 / (2 * σ ^ 2))) * Real.exp (Real.sqrt (σ ^ 2 + 1) * τ / σ ^ 2 * w -
        (σ ^ 2)⁻¹ * w ^ 2 / 2)) := by
    rw [← Real.exp_add, ← Real.exp_add]
    congr 1
    field_simp
    linear_combination (-τ ^ 2) * hs
  rw [this]
  ring

/-- The density of Y/s at τ, before integrating over w: (s/σ)·φ((sτ − w)/σ). -/
def mixKernel (σ τ w : ℝ) : ℝ := Real.sqrt (σ ^ 2 + 1) / σ * normPdf ((Real.sqrt (σ ^ 2 + 1) * τ - w) / σ)

theorem continuous_mixKernel (σ : ℝ) : Continuous (Function.uncurry (mixKernel σ)) :=
  continuous_const.mul (continuous_normPdf.comp (by fun_prop))

theorem integrable_mixKernel [IsProbabilityMeasure ν] (hσ : 0 < σ) (t T : ℝ) :
    Integrable (Function.uncurry (mixKernel σ)) ((volume.restrict (Set.uIoc t T)).prod ν) := by
  have : IsFiniteMeasure (volume.restrict (Set.uIoc t T)) :=
    ⟨by rw [Measure.restrict_apply_univ]; exact measure_Ioc_lt_top⟩
  have h0 : 0 ≤ Real.sqrt (σ ^ 2 + 1) / σ := by positivity
  exact Integrable.of_bound (continuous_mixKernel σ).aestronglyMeasurable _ (ae_of_all _ fun p => by
    simp only [Function.uncurry, mixKernel, Real.norm_eq_abs, abs_mul, abs_of_nonneg h0,
      abs_of_nonneg (normPdf_nonneg _)]
    exact mul_le_of_le_one_right h0 (normPdf_le_one _))

theorem integral_mixKernel (hσ : 0 < σ) (τ : ℝ) : ∫ w, mixKernel σ τ w ∂ν = normPdf τ * mixRatio ν σ τ := by
  simp_rw [mixKernel, density_factor hσ.ne' τ]
  rw [integral_const_mul, integral_const_mul, mixRatio]

theorem intervalIntegrable_mixDensity [IsProbabilityMeasure ν] (hσ : 0 < σ) (t T : ℝ) :
    IntervalIntegrable (fun τ => normPdf τ * mixRatio ν σ τ) volume t T := by
  rw [intervalIntegrable_iff]
  have h := (integrable_mixKernel (ν := ν) hσ t T).integral_prod_left
  simp only [Function.uncurry_apply_pair, integral_mixKernel hσ] at h
  exact h

/-- Y/s has density φ·R: F(sT) − F(st) = ∫_t^T φ(τ)R(τ) dτ (Fubini on the Gaussian factor). -/
theorem mixCdf_sub [IsProbabilityMeasure ν] (hσ : 0 < σ) (t T : ℝ) :
    mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * T) - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * t) =
      ∫ τ in t..T, normPdf τ * mixRatio ν σ τ := by
  set s := Real.sqrt (σ ^ 2 + 1)
  have hΦ : ∀ y, Continuous fun w : ℝ => normCdf ((y - w) / σ) := fun y => continuous_normCdf.comp (by fun_prop)
  have hΦI : ∀ y, Integrable (fun w : ℝ => normCdf ((y - w) / σ)) ν := fun y =>
    (integrable_const (1 : ℝ)).mono (hΦ y).aestronglyMeasurable
      (ae_of_all _ fun w => by simpa [abs_of_nonneg (normCdf_nonneg _)] using normCdf_le_one _)
  have hftc : ∀ w, normCdf ((s * T - w) / σ) - normCdf ((s * t - w) / σ) = ∫ τ in t..T, mixKernel σ τ w :=
    fun w => by
    refine (intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun τ => normCdf ((s * τ - w) / σ))
      (fun τ _ => ?_) (((continuous_mixKernel σ).comp (by fun_prop : Continuous fun τ : ℝ => (τ, w))
        ).intervalIntegrable _ _)).symm
    have := (hasDerivAt_normCdf ((s * τ - w) / σ)).comp τ
      ((((hasDerivAt_id τ).const_mul s).sub_const w).div_const σ)
    convert this using 1
    · rfl
    · show s / σ * normPdf ((s * τ - w) / σ) = _
      ring
  rw [mixCdf, mixCdf, ← integral_sub (hΦI _) (hΦI _)]
  simp_rw [hftc]
  rw [← intervalIntegral_integral_swap (integrable_mixKernel (ν := ν) hσ t T)]
  exact intervalIntegral.integral_congr fun τ _ => integral_mixKernel hσ τ

/-- |log(1 + y) − y| ≤ 2y² for |y| ≤ 1/2. -/
theorem abs_log_one_add_sub_le {y : ℝ} (hy : |y| ≤ 1 / 2) : |Real.log (1 + y) - y| ≤ 2 * y ^ 2 := by
  have h := Real.abs_log_sub_add_sum_range_le (x := -y) (by rw [abs_neg]; linarith) 1
  simp only [Finset.sum_range_one, zero_add, pow_one, Nat.cast_zero, div_one, sub_neg_eq_add, abs_neg] at h
  rw [show Real.log (1 + y) - y = -y + Real.log (1 + y) by ring]
  refine h.trans ?_
  rw [div_le_iff₀ (by linarith), sq_abs]
  nlinarith [sq_nonneg y]

theorem moment_nonneg {m : ℕ → ℝ} (hc : InClass m ν) (k : ℕ) : 0 ≤ m k :=
  (integral_nonneg fun _ => by positivity).trans (hc.mom k).2

/-- Algebraic core of `abs_mixRatio_sub_one_le`: with S² = 1 + u², x ≤ P²u²/2 and I = 1 − u²/2 + (1 + u²)x up to
    E₁ ≤ MP³u³, the logarithm of S·e^{−x}·I is O(u³). -/
theorem ratio_core {u S x I E₁ M P : ℝ} (hu : 0 < u) (hS0 : 0 < S) (hS : S ^ 2 = 1 + u ^ 2) (hx0 : 0 ≤ x)
    (hx : x ≤ P ^ 2 * u ^ 2 / 2) (hI : |I - (1 - u ^ 2 / 2 + x + x * u ^ 2)| ≤ E₁) (hE : E₁ ≤ M * P ^ 3 * u ^ 3)
    (hM : 0 ≤ M) (hP : 1 ≤ P) (hMu : 4 * (1 + M) * u ≤ 1) (hPu : P ^ 4 * u ≤ 1) :
    |S * Real.exp (-x) * I - 1| ≤ 20 * (1 + M) ^ 2 * P ^ 4 * u ^ 3 := by
  have hu1 : u ≤ 1 / 4 := by linarith [mul_nonneg hM hu.le]
  have hu2 : 0 < u ^ 2 := by positivity
  have hu3 : 0 < u ^ 3 := by positivity
  have hu16 : u ^ 2 ≤ 1 / 16 := by nlinarith
  have hP23 : P ^ 2 ≤ P ^ 3 := pow_le_pow_right₀ hP (by norm_num)
  have hP34 : P ^ 3 ≤ P ^ 4 := pow_le_pow_right₀ hP (by norm_num)
  have hP3u : P ^ 3 * u ≤ 1 := le_trans (mul_le_mul_of_nonneg_right hP34 hu.le) hPu
  have hP2u : P ^ 2 * u ≤ 1 := le_trans (mul_le_mul_of_nonneg_right (hP23.trans hP34) hu.le) hPu
  have hA : 0 ≤ P ^ 3 * u ^ 2 := by positivity
  have hW : u ^ 3 ≤ P ^ 4 * u ^ 3 := le_mul_of_one_le_left hu3.le (one_le_pow₀ hP)
  have hEA : E₁ ≤ M * (P ^ 3 * u ^ 2) := hE.trans (by
    have := mul_le_mul_of_nonneg_left (pow_le_pow_of_le_one hu.le (by linarith) (by norm_num) : u ^ 3 ≤ u ^ 2)
      (by positivity : 0 ≤ M * P ^ 3)
    linarith)
  obtain ⟨y, hy_def⟩ : ∃ y, y = I - 1 := ⟨_, rfl⟩
  have hxu : x * u ^ 2 ≤ x / 16 := by linarith [mul_le_mul_of_nonneg_left hu16 hx0]
  have hy : |y| ≤ 2 * (1 + M) * (P ^ 3 * u ^ 2) := by
    have h1 : u ^ 2 ≤ P ^ 3 * u ^ 2 := le_mul_of_one_le_left hu2.le (one_le_pow₀ hP)
    have h2 : x ≤ P ^ 3 * u ^ 2 / 2 := hx.trans (by linarith [mul_le_mul_of_nonneg_right hP23 hu2.le])
    have h3 : 0 ≤ M * (P ^ 3 * u ^ 2) := mul_nonneg hM hA
    have h4 : 0 ≤ x * u ^ 2 := mul_nonneg hx0 hu2.le
    obtain ⟨hI1, hI2⟩ := abs_le.1 hI
    rw [abs_le]
    constructor <;> linarith
  have hy2 : |y| ≤ 1 / 2 := by
    have h := mul_le_mul (show (1 + M) * u ≤ 1 / 4 by linarith) hP3u (by positivity) (by norm_num)
    have : 2 * (1 + M) * (P ^ 3 * u ^ 2) = 2 * ((1 + M) * u * (P ^ 3 * u)) := by ring
    linarith
  have hyy : y ^ 2 ≤ 4 * (1 + M) ^ 2 * P ^ 4 * u ^ 3 := by
    have h := pow_le_pow_left₀ (abs_nonneg y) hy 2
    rw [sq_abs] at h
    have h2 := mul_le_mul_of_nonneg_left hP2u (by positivity : 0 ≤ 4 * (1 + M) ^ 2 * P ^ 4 * u ^ 3)
    calc y ^ 2 ≤ _ := h
      _ = 4 * (1 + M) ^ 2 * P ^ 4 * u ^ 3 * (P ^ 2 * u) := by ring
      _ ≤ _ := by linarith
  -- log S = ½ log(1 + u²) = u²/2 + O(u⁴)
  have hlogS : |Real.log S - u ^ 2 / 2| ≤ u ^ 4 := by
    have h := abs_log_one_add_sub_le (y := u ^ 2) (by rw [abs_of_pos hu2]; linarith)
    rw [← hS, Real.log_pow] at h
    push_cast at h
    rw [show Real.log S - u ^ 2 / 2 = (2 * Real.log S - u ^ 2) / 2 by ring, abs_div, abs_two,
      div_le_iff₀ two_pos]
    linarith
  have h1y : 0 < 1 + y := by linarith [(abs_le.1 hy2).1]
  have hexpL : Real.exp (Real.log S - x + Real.log (1 + y)) = S * Real.exp (-x) * I := by
    rw [Real.exp_add, Real.exp_sub, Real.exp_log hS0, Real.exp_log h1y, Real.exp_neg, hy_def]
    ring
  have hL : |Real.log S - x + Real.log (1 + y)| ≤ 10 * (1 + M) ^ 2 * P ^ 4 * u ^ 3 := by
    have hly := abs_log_one_add_sub_le hy2
    have hsplit : Real.log S - x + Real.log (1 + y) = (Real.log S - u ^ 2 / 2) + (Real.log (1 + y) - y) +
        ((I - (1 - u ^ 2 / 2 + x + x * u ^ 2)) + x * u ^ 2) := by
      rw [hy_def]
      ring
    have hu4 : u ^ 4 ≤ P ^ 4 * u ^ 3 / 4 := by
      have : u ^ 4 = u * u ^ 3 := by ring
      linarith [mul_le_mul_of_nonneg_right hu1 hu3.le]
    have hxu2 : x * u ^ 2 ≤ P ^ 4 * u ^ 3 / 2 := by
      have := mul_le_mul_of_nonneg_right hx hu2.le
      have := mul_le_mul_of_nonneg_right hP2u hu3.le
      linarith
    have hEb : E₁ ≤ M * (P ^ 4 * u ^ 3) := hE.trans (by
      have := mul_le_mul_of_nonneg_right hP34 (by positivity : 0 ≤ M * u ^ 3)
      linarith)
    have hQ1 : 1 ≤ (1 + M) ^ 2 := one_le_pow₀ (by linarith)
    have hQM : M ≤ (1 + M) ^ 2 := by nlinarith
    have hW0 : 0 ≤ P ^ 4 * u ^ 3 := by positivity
    have hM2 := mul_le_mul_of_nonneg_right hQM hW0
    have h1 := mul_le_mul_of_nonneg_right hQ1 hW0
    have hxa : |x * u ^ 2| = x * u ^ 2 := abs_of_nonneg (by positivity)
    rw [hsplit]
    refine (abs_add_le _ _).trans ?_
    refine (add_le_add (abs_add_le _ _) ((abs_add_le _ _).trans (add_le_add hI hxa.le))).trans ?_
    linarith
  have hL1 : |Real.log S - x + Real.log (1 + y)| ≤ 1 := hL.trans (by
    have h1 : ((1 + M) * u) ^ 2 ≤ (1 / 4) ^ 2 := pow_le_pow_left₀ (by positivity) (by linarith) 2
    have h2 := mul_le_mul h1 hPu (by positivity) (by norm_num)
    have : 10 * (1 + M) ^ 2 * P ^ 4 * u ^ 3 = 10 * (((1 + M) * u) ^ 2 * (P ^ 4 * u)) := by ring
    linarith)
  rw [← hexpL]
  exact (Real.abs_exp_sub_one_le hL1).trans (by linarith)

/-- **Density-ratio bound** (plan §2.2 (c)–(d)): |R(τ) − 1| ≤ 20(1+M)²(1+T)⁴/σ³ on [0, T], M = 33m₃ + m₄ + m₆ + m_r,
    once σ ≥ 4(1+M), 2T ≤ √σ, e^{T²}σ³ ≤ √σ^r (the moment of order r pays for the tail |w| > √σ) and (1+T)⁴ ≤ σ. -/
theorem abs_mixRatio_sub_one_le {m : ℕ → ℝ} (hs : Std ν) (hc : InClass m ν) (r : ℕ) {σ T τ : ℝ}
    (hσ : 4 * (1 + (33 * m 3 + m 4 + m 6 + m r)) ≤ σ) (hT : 2 * T ≤ Real.sqrt σ)
    (hTr : Real.exp (T ^ 2) * σ ^ 3 ≤ Real.sqrt σ ^ r) (hT4 : (1 + T) ^ 4 ≤ σ) (hτ : τ ∈ Icc 0 T) :
    |mixRatio ν σ τ - 1| ≤ 20 * (1 + (33 * m 3 + m 4 + m 6 + m r)) ^ 2 * (1 + T) ^ 4 / σ ^ 3 := by
  obtain ⟨hτ0, hτT⟩ := hτ
  have hm3 := moment_nonneg hc 3
  have hm4 := moment_nonneg hc 4
  have hm6 := moment_nonneg hc 6
  have hmr := moment_nonneg hc r
  obtain ⟨M, hMdef⟩ : ∃ M, M = 33 * m 3 + m 4 + m 6 + m r := ⟨_, rfl⟩
  rw [← hMdef] at hσ ⊢
  have hM : 0 ≤ M := by rw [hMdef]; positivity
  obtain ⟨P, hP_def⟩ : ∃ P, P = 1 + T := ⟨_, rfl⟩
  rw [← hP_def] at hT4 ⊢
  have hT0 : 0 ≤ T := hτ0.trans hτT
  have hσ0 : 0 < σ := by linarith
  obtain ⟨u, hu_def⟩ : ∃ u, u = σ⁻¹ := ⟨_, rfl⟩
  have hu0 : 0 < u := hu_def ▸ inv_pos.2 hσ0
  have hσu : σ * u = 1 := hu_def ▸ mul_inv_cancel₀ hσ0.ne'
  have hu2 : 0 < u ^ 2 := by positivity
  have hu3 : 0 < u ^ 3 := by positivity
  have hMu : 4 * (1 + M) * u ≤ 1 := by linarith [mul_le_mul_of_nonneg_right hσ hu0.le]
  have hu1 : u ≤ 1 / 4 := by linarith [mul_nonneg hM hu0.le]
  have hu16 : u ^ 2 ≤ 1 / 16 := by nlinarith
  obtain ⟨S, hS_def⟩ : ∃ S, S = Real.sqrt (σ ^ 2 + 1) / σ := ⟨_, rfl⟩
  have hS0 : 0 < S := hS_def ▸ div_pos (Real.sqrt_pos.2 (by positivity)) hσ0
  have hS : S ^ 2 = 1 + u ^ 2 := by
    rw [hS_def, div_pow, Real.sq_sqrt (by positivity), hu_def]
    field_simp
  have hS2 : S ≤ 2 :=
    (pow_le_pow_iff_left₀ hS0.le zero_le_two two_ne_zero).1 (by rw [hS]; nlinarith)
  obtain ⟨a, ha_def⟩ : ∃ a, a = S * τ * u := ⟨_, rfl⟩
  obtain ⟨x, hx_def⟩ : ∃ x, x = τ ^ 2 * u ^ 2 / 2 := ⟨_, rfl⟩
  have hR : mixRatio ν σ τ = S * Real.exp (-x) * ∫ w, Real.exp (a * w - u ^ 2 * w ^ 2 / 2) ∂ν := by
    have h1 : Real.sqrt (σ ^ 2 + 1) * τ / σ ^ 2 = a := by
      rw [ha_def, hS_def, hu_def]
      field_simp
    have h2 : (σ ^ 2)⁻¹ = u ^ 2 := by rw [hu_def, inv_pow]
    have h3 : τ ^ 2 / (2 * σ ^ 2) = x := by
      rw [hx_def, hu_def]
      field_simp
    rw [mixRatio, h1, h2, h3, ← hS_def]
  have hsq := Real.sqrt_nonneg σ
  have hss : Real.sqrt σ * Real.sqrt σ = σ := Real.mul_self_sqrt hσ0.le
  have ha0 : 0 ≤ a := by rw [ha_def]; positivity
  have ha : a ≤ 2 * T * u := by
    rw [ha_def]
    exact mul_le_mul_of_nonneg_right (mul_le_mul hS2 hτT hτ0 zero_le_two) hu0.le
  have haK : |a| * Real.sqrt σ ≤ 1 := by
    rw [abs_of_nonneg ha0]
    have h0 : 0 ≤ u * Real.sqrt σ := by positivity
    calc a * Real.sqrt σ ≤ 2 * T * u * Real.sqrt σ := mul_le_mul_of_nonneg_right ha hsq
      _ = 2 * T * (u * Real.sqrt σ) := by ring
      _ ≤ Real.sqrt σ * (u * Real.sqrt σ) := mul_le_mul_of_nonneg_right hT h0
      _ = 1 := by rw [mul_comm u, ← mul_assoc, hss, hσu]
  have hτT2 : τ ^ 2 ≤ T ^ 2 := pow_le_pow_left₀ hτ0 hτT 2
  have hE : ∀ w, a * w - u ^ 2 * w ^ 2 / 2 ≤ T ^ 2 := fun w => by
    have h1 : a * w - u ^ 2 * w ^ 2 / 2 ≤ S ^ 2 * τ ^ 2 / 2 := by
      rw [ha_def]
      linarith [sq_nonneg (S * τ - u * w)]
    have h2 := mul_le_mul (show 1 + u ^ 2 ≤ 2 by linarith) hτT2 (sq_nonneg τ) zero_le_two
    rw [hS] at h1
    linarith
  have hq := integral_exp_quad hs hc (sq_nonneg u) (Real.sqrt_pos.2 hσ0) haK hE r
  rw [abs_of_nonneg ha0] at hq
  have ha2 : a ^ 2 / 2 = x + x * u ^ 2 := by
    rw [ha_def, hx_def, show (S * τ * u) ^ 2 = S ^ 2 * τ ^ 2 * u ^ 2 by ring, hS]
    ring
  rw [show 1 - u ^ 2 / 2 + a ^ 2 / 2 = 1 - u ^ 2 / 2 + x + x * u ^ 2 by rw [ha2]; ring] at hq
  have hP : 1 ≤ P := by linarith
  have hTP : T ≤ P := by linarith
  have hPu : P ^ 4 * u ≤ 1 := by linarith [mul_le_mul_of_nonneg_right hT4 hu0.le]
  -- each error term of `integral_exp_quad` is O(P³u³)
  have hP3 : 1 ≤ P ^ 3 := one_le_pow₀ hP
  have hTP3 : T ^ 3 ≤ P ^ 3 := pow_le_pow_left₀ hT0 hTP 3
  have hTP' : T ≤ P ^ 3 := hTP.trans (le_self_pow₀ hP (by norm_num))
  have hu3P : u ^ 3 ≤ P ^ 3 * u ^ 3 := le_mul_of_one_le_left hu3.le hP3
  have hu43 : u ^ 4 ≤ u ^ 3 := pow_le_pow_of_le_one hu0.le (by linarith) (by norm_num)
  have hu63 : u ^ 6 ≤ u ^ 3 := pow_le_pow_of_le_one hu0.le (by linarith) (by norm_num)
  have htail : Real.exp (T ^ 2) * (m r / Real.sqrt σ ^ r) ≤ m r * u ^ 3 := by
    have hr : 0 < Real.sqrt σ ^ r := pow_pos (Real.sqrt_pos.2 hσ0) r
    have h3 : σ ^ 3 * u ^ 3 = 1 := by rw [← mul_pow, hσu, one_pow]
    have h4 : Real.exp (T ^ 2) / Real.sqrt σ ^ r ≤ u ^ 3 := by
      rw [div_le_iff₀ hr]
      calc Real.exp (T ^ 2) = Real.exp (T ^ 2) * σ ^ 3 * u ^ 3 := by rw [mul_assoc, h3, mul_one]
        _ ≤ Real.sqrt σ ^ r * u ^ 3 := mul_le_mul_of_nonneg_right hTr hu3.le
        _ = _ := by ring
    calc _ = m r * (Real.exp (T ^ 2) / Real.sqrt σ ^ r) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left h4 hmr
  have hE₁ : a * u ^ 2 / 2 * m 3 + (u ^ 2) ^ 2 / 8 * m 4 +
      (4 * a ^ 3 * m 3 + (u ^ 2) ^ 3 / 2 * m 6 + Real.exp (T ^ 2) * (m r / Real.sqrt σ ^ r)) ≤
      M * P ^ 3 * u ^ 3 := by
    have t1 : a * u ^ 2 / 2 * m 3 ≤ P ^ 3 * u ^ 3 * m 3 := by
      refine mul_le_mul_of_nonneg_right ?_ hm3
      linarith [mul_le_mul_of_nonneg_right ha hu2.le, mul_le_mul_of_nonneg_right hTP' hu3.le]
    have t2 : (u ^ 2) ^ 2 / 8 * m 4 ≤ P ^ 3 * u ^ 3 * m 4 := by
      refine mul_le_mul_of_nonneg_right ?_ hm4
      linarith
    have t3 : 4 * a ^ 3 * m 3 ≤ 32 * (P ^ 3 * u ^ 3) * m 3 := by
      refine mul_le_mul_of_nonneg_right ?_ hm3
      linarith [pow_le_pow_left₀ ha0 ha 3, mul_le_mul_of_nonneg_right hTP3 hu3.le]
    have t4 : (u ^ 2) ^ 3 / 2 * m 6 ≤ P ^ 3 * u ^ 3 * m 6 := by
      refine mul_le_mul_of_nonneg_right ?_ hm6
      linarith
    have t5 : m r * u ^ 3 ≤ P ^ 3 * u ^ 3 * m r := by
      linarith [mul_le_mul_of_nonneg_right hu3P hmr]
    rw [hMdef]
    linarith
  have hx0 : 0 ≤ x := by rw [hx_def]; positivity
  have hx : x ≤ P ^ 2 * u ^ 2 / 2 := by
    rw [hx_def]
    linarith [mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hτ0 (hτT.trans hTP) 2) hu2.le]
  rw [hR]
  refine (ratio_core hu0 hS0 hS hx0 hx hq hE₁ hM hP hMu hPu).trans (le_of_eq ?_)
  rw [hu_def, inv_pow]
  ring

/-! ### Tails -/

/-- Chernoff: Φ̄(x) ≤ e^{−x²/2} for x ≥ 0. -/
theorem one_sub_normCdf_le_exp {x : ℝ} (hx : 0 ≤ x) : 1 - normCdf x ≤ Real.exp (-x ^ 2 / 2) := by
  have h := Stab.gaussian_tail (v := 1) (by simp) hx
  rw [normCdf, cdf_eq_real, ← probReal_compl_eq_one_sub measurableSet_Iic, compl_Iic]
  refine (measureReal_mono (s₂ := {y | x ≤ y}) fun y (hy : y ∈ Ioi x) => (le_of_lt hy : x ≤ y)).trans ?_
  rw [measureReal_def]
  exact ENNReal.toReal_le_of_le_ofReal (Real.exp_pos _).le h

/-- Φ̄(x) ≥ φ(x + 1) for x ≥ 0 (the mass of (x, x + 1]). -/
theorem normPdf_le_one_sub_normCdf {x : ℝ} (hx : 0 ≤ x) : normPdf (x + 1) ≤ 1 - normCdf x := by
  rw [ErfBridge.one_sub_normCdf_eq]
  refine le_trans ?_ (setIntegral_mono_set integrable_normPdf.integrableOn
    (ae_of_all _ fun _ => normPdf_nonneg _) (Ioc_subset_Ioi_self : Ioc x (x + 1) ⊆ Ioi x).eventuallyLE)
  have h := setIntegral_ge_of_const_le_real (c := normPdf (x + 1)) (μ := volume)
    (measurableSet_Ioc (a := x) (b := x + 1)) (by simp) (fun y hy => ?_) integrable_normPdf.integrableOn
  · rwa [Real.volume_real_Ioc_of_le (by linarith), add_sub_cancel_left, mul_one] at h
  · unfold normPdf
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (by positivity)
    have : y ^ 2 ≤ (x + 1) ^ 2 := pow_le_pow_left₀ (by linarith [hy.1]) hy.2 2
    linarith

/-- **Tail of Y/s** (plan §2.2 (e)): P(Y > sT) ≤ Φ̄(T − 1/√σ) + m_r/√σ^r for T ≥ 0 (split on w ≤ √σ). -/
theorem one_sub_mixCdf_le {m : ℕ → ℝ} (hc : InClass m ν) (r : ℕ) (hσ : 0 < σ) {T : ℝ} (hT : 0 ≤ T) :
    1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * T) ≤ 1 - normCdf (T - (Real.sqrt σ)⁻¹) + m r / Real.sqrt σ ^ r := by
  have := hc.prob
  set s := Real.sqrt (σ ^ 2 + 1)
  have hK : 0 < Real.sqrt σ := Real.sqrt_pos.2 hσ
  have hΦI : Integrable (fun w : ℝ => normCdf ((s * T - w) / σ)) ν :=
    (integrable_const (1 : ℝ)).mono (continuous_normCdf.comp (by fun_prop)).aestronglyMeasurable
      (ae_of_all _ fun w => by simpa [abs_of_nonneg (normCdf_nonneg _)] using normCdf_le_one _)
  have hsσ : σ ≤ s := (Real.le_sqrt hσ.le (by positivity)).2 (by linarith)
  have hKσ : (Real.sqrt σ)⁻¹ * σ = Real.sqrt σ := by
    rw [inv_mul_eq_div, div_eq_iff hK.ne']
    exact (Real.mul_self_sqrt hσ.le).symm
  have hpt : ∀ w, 1 - normCdf ((s * T - w) / σ) ≤
      1 - normCdf (T - (Real.sqrt σ)⁻¹) + |w| ^ r / Real.sqrt σ ^ r := by
    intro w
    have h0 : 0 ≤ |w| ^ r / Real.sqrt σ ^ r := by positivity
    rcases le_or_gt w (Real.sqrt σ) with hw | hw
    · have : T - (Real.sqrt σ)⁻¹ ≤ (s * T - w) / σ := by
        rw [le_div_iff₀ hσ]
        linarith [mul_le_mul_of_nonneg_right hsσ hT]
      linarith [strictMono_normCdf.monotone this]
    · have h1 : 1 ≤ |w| ^ r / Real.sqrt σ ^ r := by
        rw [le_div_iff₀ (pow_pos hK r), one_mul]
        exact pow_le_pow_left₀ hK.le (hw.le.trans (le_abs_self w)) r
      linarith [normCdf_nonneg ((s * T - w) / σ), normCdf_le_one (T - (Real.sqrt σ)⁻¹)]
  have hmr := (hc.mom r).1.div_const (Real.sqrt σ ^ r)
  calc 1 - mixCdf ν σ (s * T) = ∫ w, (1 - normCdf ((s * T - w) / σ)) ∂ν := by
        rw [mixCdf, integral_sub (integrable_const _) hΦI]
        simp
    _ ≤ ∫ w, (1 - normCdf (T - (Real.sqrt σ)⁻¹) + |w| ^ r / Real.sqrt σ ^ r) ∂ν :=
        integral_mono ((integrable_const _).sub hΦI) ((integrable_const _).add hmr) hpt
    _ ≤ _ := by
        rw [integral_add (integrable_const _) hmr, integral_div]
        simp only [integral_const, probReal_univ, one_smul]
        gcongr
        exact (hc.mom r).2

/-- Relative tail error on [0, T₀] from a ratio bound |R − 1| ≤ η there:
    |F̄(st) − Φ̄(t)| ≤ η·Φ̄(t) + |F̄(sT₀) − Φ̄(T₀)|. -/
theorem abs_mixTail_sub_le [IsProbabilityMeasure ν] (hσ : 0 < σ) {t T₀ η : ℝ} (ht : 0 ≤ t) (htT : t ≤ T₀)
    (hR : ∀ τ ∈ Icc 0 T₀, |mixRatio ν σ τ - 1| ≤ η) :
    |(1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * t)) - (1 - normCdf t)| ≤
      η * (1 - normCdf t) + |(1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * T₀)) - (1 - normCdf T₀)| := by
  have hη : 0 ≤ η := (abs_nonneg _).trans (hR 0 ⟨le_rfl, ht.trans htT⟩)
  have hφI : ∀ a b : ℝ, IntervalIntegrable normPdf volume a b := fun a b =>
    continuous_normPdf.intervalIntegrable a b
  have hφ : ∫ τ in t..T₀, normPdf τ = normCdf T₀ - normCdf t :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hasDerivAt_normCdf x) (hφI _ _)
  have hsplit : (1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * t)) - (1 - normCdf t) =
      ((1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * T₀)) - (1 - normCdf T₀)) +
        ∫ τ in t..T₀, (normPdf τ * mixRatio ν σ τ - normPdf τ) := by
    rw [intervalIntegral.integral_sub (intervalIntegrable_mixDensity hσ t T₀) (hφI _ _), ← mixCdf_sub hσ, hφ]
    ring
  have hint : |∫ τ in t..T₀, (normPdf τ * mixRatio ν σ τ - normPdf τ)| ≤ η * (1 - normCdf t) := by
    have h := intervalIntegral.norm_integral_le_of_norm_le htT
      (f := fun τ => normPdf τ * mixRatio ν σ τ - normPdf τ) (g := fun τ => η * normPdf τ)
      (ae_of_all _ fun τ hτ => by
        rw [Real.norm_eq_abs, show normPdf τ * mixRatio ν σ τ - normPdf τ = normPdf τ * (mixRatio ν σ τ - 1) by
          ring, abs_mul, abs_of_nonneg (normPdf_nonneg τ), mul_comm η]
        exact mul_le_mul_of_nonneg_left (hR τ ⟨ht.trans hτ.1.le, hτ.2⟩) (normPdf_nonneg τ))
      ((hφI t T₀).const_mul η)
    rw [Real.norm_eq_abs, intervalIntegral.integral_const_mul, hφ] at h
    refine h.trans (mul_le_mul_of_nonneg_left ?_ hη)
    linarith [normCdf_le_one T₀]
  rw [hsplit]
  exact (abs_add_le _ _).trans (by linarith)

/-! ### Relative closeness on [0, T₁] -/

/-- T₁ = √(c·log σ), the cut of the 1-D lemma. -/
def tcut (c σ : ℝ) : ℝ := Real.sqrt (c * Real.log σ)

/-- Relative tail closeness at one σ (plan §2.2 (f)), with the moment order r = 8c + 6: the ratio bound at
    T₀ = 2T₁ plus the end term at T₀, which the Gaussian tails at T₁ ≥ 6 make O(σ⁻³). -/
theorem abs_mixTail_div_sub_le {m : ℕ → ℝ} (hs : Std ν) (hc : InClass m ν) {c : ℕ} (hc3 : 3 ≤ c) {σ t : ℝ}
    (h1 : 4 * (1 + (33 * m 3 + m 4 + m 6 + m (8 * c + 6))) ≤ σ) (h2 : 16 * c * Real.log σ ≤ σ)
    (h3 : 16 + 256 * c ^ 2 * Real.log σ ^ 2 ≤ σ) (h4 : 36 ≤ Real.log σ) (ht : t ∈ Icc 0 (tcut c σ)) :
    |(1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * t)) / (1 - normCdf t) - 1| ≤
      (2720 * c ^ 2 * (1 + (33 * m 3 + m 4 + m 6 + m (8 * c + 6))) ^ 2 + 6 + 3 * m (8 * c + 6)) *
        Real.log σ ^ 2 / σ ^ 3 := by
  have := hc.prob
  obtain ⟨ht0, ht1⟩ := ht
  have hmr := moment_nonneg hc (8 * c + 6)
  obtain ⟨r, hr⟩ : ∃ r, r = 8 * c + 6 := ⟨_, rfl⟩
  rw [← hr] at h1 hmr ⊢
  obtain ⟨M, hMdef⟩ : ∃ M, M = 33 * m 3 + m 4 + m 6 + m r := ⟨_, rfl⟩
  rw [← hMdef] at h1 ⊢
  obtain ⟨L, hLdef⟩ : ∃ L, L = Real.log σ := ⟨_, rfl⟩
  rw [← hLdef] at h2 h3 h4 ⊢
  have hσ1 : 1 ≤ σ := by nlinarith [sq_nonneg (c * L)]
  have hσ0 : 0 < σ := by linarith
  have hc3' : (3 : ℝ) ≤ c := by exact_mod_cast hc3
  obtain ⟨T₁, hT₁⟩ : ∃ T₁, T₁ = tcut c σ := ⟨_, rfl⟩
  rw [← hT₁] at ht1
  have hT₁0 : 0 ≤ T₁ := hT₁ ▸ Real.sqrt_nonneg _
  have hT₁sq : T₁ ^ 2 = c * L := by rw [hT₁, tcut, ← hLdef, Real.sq_sqrt (by positivity)]
  have hT₁6 : 6 ≤ T₁ := by nlinarith
  have hE : Real.exp (T₁ ^ 2) = σ ^ c := by rw [hT₁sq, Real.exp_nat_mul, hLdef, Real.exp_log hσ0]
  obtain ⟨T₀, hT₀⟩ : ∃ T₀, T₀ = 2 * T₁ := ⟨_, rfl⟩
  have hT₀0 : 0 ≤ T₀ := by linarith
  have hsq : Real.sqrt σ ^ 2 = σ := Real.sq_sqrt hσ0.le
  have hpow : Real.sqrt σ ^ r = σ ^ (4 * c + 3) := by
    rw [hr, show 8 * c + 6 = 2 * (4 * c + 3) by ring, pow_mul, hsq]
  -- the ratio bound at T₀
  have hA2 : 2 * T₀ ≤ Real.sqrt σ := (Real.le_sqrt (by positivity) hσ0.le).2 (by rw [hT₀]; nlinarith)
  have hA3 : Real.exp (T₀ ^ 2) * σ ^ 3 ≤ Real.sqrt σ ^ r := by
    have : Real.exp (T₀ ^ 2) = σ ^ (4 * c) := by
      rw [show T₀ ^ 2 = ((4 * c : ℕ) : ℝ) * L by push_cast; rw [hT₀]; linear_combination 4 * hT₁sq,
        Real.exp_nat_mul, hLdef, Real.exp_log hσ0]
    rw [this, ← pow_add, hpow]
  have hT₀4 : (1 + T₀) ^ 4 ≤ 8 + 128 * c ^ 2 * L ^ 2 := by
    have hq : 0 ≤ 7 * T₀ ^ 2 + 10 * T₀ + 7 := by nlinarith [sq_nonneg T₀]
    have h44 : T₀ ^ 4 = 16 * c ^ 2 * L ^ 2 := by
      rw [hT₀, show (2 * T₁) ^ 4 = 16 * (T₁ ^ 2) ^ 2 by ring, hT₁sq]
      ring
    nlinarith [mul_nonneg (sq_nonneg (T₀ - 1)) hq]
  have hA4 : (1 + T₀) ^ 4 ≤ σ := by nlinarith [sq_nonneg (c * L)]
  have hR : ∀ τ ∈ Icc 0 T₀, |mixRatio ν σ τ - 1| ≤ 20 * (1 + M) ^ 2 * (1 + T₀) ^ 4 / σ ^ 3 := fun τ hτ => by
    have h := abs_mixRatio_sub_one_le hs hc r (by rw [← hMdef]; exact h1) hA2 hA3 hA4 hτ
    rwa [← hMdef] at h
  have hmain := abs_mixTail_sub_le hσ0 ht0 (by linarith : t ≤ T₀) hR
  -- the end term at T₀ against the Gaussian tail at T₁
  obtain ⟨e₁, he₁⟩ : ∃ e₁, e₁ = Real.exp (-(T₁ + 1) ^ 2 / 2) := ⟨_, rfl⟩
  have hσc : 0 < σ ^ c := by positivity
  have hT₁T : 0 ≤ T₁ * (T₁ - 6) := mul_nonneg hT₁0 (by linarith)
  have hG : e₁ / 3 ≤ 1 - normCdf t := by
    have h2pi : Real.sqrt (2 * Real.pi) ≤ 3 :=
      Real.sqrt_le_iff.2 ⟨by norm_num, by nlinarith [Real.pi_lt_d2]⟩
    have hφ : e₁ / 3 ≤ normPdf (T₁ + 1) := by
      rw [normPdf, ← he₁, div_eq_inv_mul]
      exact mul_le_mul_of_nonneg_right (inv_anti₀ (Real.sqrt_pos.2 (by positivity)) h2pi)
        (he₁ ▸ (Real.exp_pos _).le)
    exact hφ.trans ((normPdf_le_one_sub_normCdf hT₁0).trans (by linarith [strictMono_normCdf.monotone ht1]))
  have hend : |(1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * T₀)) - (1 - normCdf T₀)| ≤
      (6 + 3 * m r) / σ ^ 3 * (e₁ / 3) := by
    have e1 := one_sub_mixCdf_le hc r hσ0 hT₀0
    rw [hpow] at e1
    have hF0 : 0 ≤ 1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * T₀) := by
      linarith [mixCdf_le_one (ν := ν) (σ := σ) (Real.sqrt (σ ^ 2 + 1) * T₀)]
    have hG0 : 0 ≤ 1 - normCdf T₀ := by linarith [normCdf_le_one T₀]
    have hK : (Real.sqrt σ)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (Real.one_le_sqrt.2 hσ1)
    have hKpos : 0 ≤ (Real.sqrt σ)⁻¹ := inv_nonneg.2 (Real.sqrt_nonneg σ)
    have hGT : 1 - normCdf T₀ ≤ 1 - normCdf (T₀ - (Real.sqrt σ)⁻¹) := by
      linarith [strictMono_normCdf.monotone (by linarith : T₀ - (Real.sqrt σ)⁻¹ ≤ T₀)]
    -- Φ̄(T₀ − 1/√σ) ≤ e^{−(2T₁−1)²/2} ≤ e^{−T₁²}·e₁ ≤ e₁/σ³
    have hx : 1 - normCdf (T₀ - (Real.sqrt σ)⁻¹) ≤ e₁ / σ ^ 3 := by
      refine (one_sub_normCdf_le_exp (by linarith)).trans ?_
      have hsq' : (2 * T₁ - 1) ^ 2 ≤ (T₀ - (Real.sqrt σ)⁻¹) ^ 2 :=
        pow_le_pow_left₀ (by linarith) (by linarith) 2
      have hexp : Real.exp (-(T₀ - (Real.sqrt σ)⁻¹) ^ 2 / 2) ≤ Real.exp (-T₁ ^ 2) * e₁ := by
        rw [he₁, ← Real.exp_add]
        exact Real.exp_le_exp.2 (by linarith)
      refine hexp.trans ?_
      rw [Real.exp_neg, hE, inv_mul_eq_div]
      exact div_le_div_of_nonneg_left (he₁ ▸ (Real.exp_pos _).le) (by positivity)
        (pow_le_pow_right₀ hσ1 hc3)
    -- m_r/σ^{4c+3} ≤ m_r·e₁/σ³, as e₁ ≥ e^{−T₁²} = σ^{−c}
    have hy : m r / σ ^ (4 * c + 3) ≤ m r * e₁ / σ ^ 3 := by
      have he : (σ ^ c)⁻¹ ≤ e₁ := by
        rw [← hE, ← Real.exp_neg, he₁]
        exact Real.exp_le_exp.2 (by linarith)
      have h43 : σ ^ (4 * c + 3) = σ ^ c * (σ ^ (3 * c) * σ ^ 3) := by rw [← pow_add, ← pow_add]; ring_nf
      rw [h43, div_le_div_iff₀ (by positivity) (by positivity)]
      have h1c : 1 ≤ σ ^ (3 * c) := one_le_pow₀ hσ1
      have : 1 ≤ e₁ * σ ^ c := by
        have h := mul_le_mul_of_nonneg_right he hσc.le
        rwa [inv_mul_cancel₀ hσc.ne'] at h
      have hσ3 : 0 < σ ^ 3 := by positivity
      calc m r * σ ^ 3 = m r * σ ^ 3 * 1 * 1 := by ring
        _ ≤ m r * σ ^ 3 * (e₁ * σ ^ c) * σ ^ (3 * c) := by gcongr
        _ = _ := by ring
    have hsplit : (6 + 3 * m r) / σ ^ 3 * (e₁ / 3) = 2 * (e₁ / σ ^ 3) + m r * e₁ / σ ^ 3 := by ring
    have he0 : 0 ≤ e₁ / σ ^ 3 := div_nonneg (he₁ ▸ (Real.exp_pos _).le) (by positivity)
    have hme0 : 0 ≤ m r * e₁ / σ ^ 3 := div_nonneg (mul_nonneg hmr (he₁ ▸ (Real.exp_pos _).le)) (by positivity)
    rw [abs_le, hsplit]
    constructor <;> linarith
  have hGpos : 0 < 1 - normCdf t := lt_of_lt_of_le (by rw [he₁]; positivity) hG
  rw [div_sub_one hGpos.ne', abs_div, abs_of_pos hGpos, div_le_iff₀ hGpos]
  have hδ : |(1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * T₀)) - (1 - normCdf T₀)| ≤
      (6 + 3 * m r) / σ ^ 3 * (1 - normCdf t) :=
    hend.trans (mul_le_mul_of_nonneg_left hG (by positivity))
  refine hmain.trans ((add_le_add_right hδ _).trans ?_)
  rw [← add_mul]
  refine mul_le_mul_of_nonneg_right ?_ hGpos.le
  rw [← add_div]
  refine div_le_div_of_nonneg_right ?_ (by positivity)
  have hL2 : 1 ≤ L ^ 2 := one_le_pow₀ (by linarith)
  have hcL : 1 ≤ (c : ℝ) ^ 2 * L ^ 2 := one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by linarith)) hL2
  have hT : (1 + T₀) ^ 4 ≤ 136 * c ^ 2 * L ^ 2 := by linarith
  have h20 := mul_le_mul_of_nonneg_left hT (by positivity : (0 : ℝ) ≤ 20 * (1 + M) ^ 2)
  have h6 := mul_le_mul_of_nonneg_left hL2 (by linarith : 0 ≤ 6 + 3 * m r)
  linarith

/-- The σ-largeness conditions of `abs_mixTail_div_sub_le` hold eventually. -/
theorem eventually_tail_conds (m : ℕ → ℝ) (c : ℕ) : ∀ᶠ σ in atTop,
    4 * (1 + (33 * m 3 + m 4 + m 6 + m (8 * c + 6))) ≤ σ ∧ 16 * c * Real.log σ ≤ σ ∧
      16 + 256 * c ^ 2 * Real.log σ ^ 2 ≤ σ ∧ 36 ≤ Real.log σ := by
  have hc1 : (0 : ℝ) < 16 * c + 1 := by positivity
  have hc2 : (0 : ℝ) < 512 * c ^ 2 + 1 := by positivity
  filter_upwards [Real.isLittleO_log_id_atTop.bound (inv_pos.2 hc1),
    (Real.isLittleO_pow_log_id_atTop (n := 2)).bound (inv_pos.2 hc2), Real.tendsto_log_atTop.eventually_ge_atTop 36,
    eventually_ge_atTop (max (4 * (1 + (33 * m 3 + m 4 + m 6 + m (8 * c + 6)))) 32)] with σ e1 e2 e3 e4
  have hσ : 32 ≤ σ := (le_max_right _ _).trans e4
  rw [Real.norm_eq_abs, Real.norm_eq_abs, id, abs_of_pos (by linarith), abs_of_pos (by linarith), inv_mul_eq_div,
    le_div_iff₀ hc1] at e1
  rw [Real.norm_eq_abs, Real.norm_eq_abs, id, abs_of_pos (by positivity), abs_of_pos (by linarith), inv_mul_eq_div,
    le_div_iff₀ hc2] at e2
  refine ⟨(le_max_left _ _).trans e4, by nlinarith, by nlinarith, e3⟩

/-- **Relative tail closeness** (plan §2.2 (f)): uniformly over 𝒞(m), the upper tail of Y/s is within a relative
    B(log σ)²/σ³ of Φ̄ on [0, T₁], T₁ = √(c·log σ). -/
theorem mix_tail_rel (m : ℕ → ℝ) {c : ℕ} (hc : 3 ≤ c) : ∃ σ₀ B : ℝ, ∀ ν : Measure ℝ, Std ν → InClass m ν →
    ∀ σ, σ₀ ≤ σ → ∀ t ∈ Icc 0 (tcut c σ),
      |(1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * t)) / (1 - normCdf t) - 1| ≤ B * Real.log σ ^ 2 / σ ^ 3 := by
  obtain ⟨σ₀, h⟩ := eventually_atTop.1 (eventually_tail_conds m c)
  exact ⟨σ₀, _, fun ν hs hm σ hσ t ht =>
    abs_mixTail_div_sub_le hs hm hc (h σ hσ).1 (h σ hσ).2.1 (h σ hσ).2.2.1 (h σ hσ).2.2.2 ht⟩

/-- **Tail of Y/s at the cut** (plan §2.2 (e)): with T₁ = √(8k·log σ), P(Y > sT₁) ≤ σ^{−k} uniformly over 𝒞(m). -/
theorem mix_tail_abs (m : ℕ → ℝ) {k : ℕ} (hk : 1 ≤ k) : ∃ σ₀ : ℝ, ∀ ν : Measure ℝ, InClass m ν → ∀ σ, σ₀ ≤ σ →
    1 - mixCdf ν σ (Real.sqrt (σ ^ 2 + 1) * tcut (8 * k) σ) ≤ (σ ^ k)⁻¹ := by
  obtain ⟨σ₀, h⟩ := eventually_atTop.1 ((Real.tendsto_log_atTop.eventually_ge_atTop 2).and
    (((tendsto_pow_atTop (by omega : k ≠ 0)).eventually_ge_atTop (1 + m (4 * k))).and (eventually_ge_atTop 1)))
  refine ⟨σ₀, fun ν hm σ hσ => ?_⟩
  obtain ⟨hL, hσk, hσ1⟩ := h σ hσ
  have hσ0 : 0 < σ := by linarith
  have hk' : (1 : ℝ) ≤ k := by exact_mod_cast hk
  obtain ⟨T₁, hT₁⟩ : ∃ T₁, T₁ = tcut (8 * k) σ := ⟨_, rfl⟩
  rw [← hT₁]
  have hT₁sq : T₁ ^ 2 = 8 * k * Real.log σ := by
    rw [hT₁, tcut, Real.sq_sqrt (by positivity)]
  have hT₁0 : 0 ≤ T₁ := hT₁ ▸ Real.sqrt_nonneg _
  have hT₁4 : 4 ≤ T₁ := by nlinarith
  have hK : (Real.sqrt σ)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (Real.one_le_sqrt.2 hσ1)
  have hKpos : 0 ≤ (Real.sqrt σ)⁻¹ := inv_nonneg.2 (Real.sqrt_nonneg σ)
  have hσ2k : 0 < σ ^ (2 * k) := by positivity
  -- Φ̄(T₁ − 1/√σ) ≤ e^{−(T₁−1)²/2} ≤ e^{−T₁²/4} = σ^{−2k}
  have hG : 1 - normCdf (T₁ - (Real.sqrt σ)⁻¹) ≤ (σ ^ (2 * k))⁻¹ := by
    refine (one_sub_normCdf_le_exp (by linarith)).trans ?_
    have hsq : (T₁ - 1) ^ 2 ≤ (T₁ - (Real.sqrt σ)⁻¹) ^ 2 := pow_le_pow_left₀ (by linarith) (by linarith) 2
    have h4 : -(T₁ - (Real.sqrt σ)⁻¹) ^ 2 / 2 ≤ -(((2 * k : ℕ) : ℝ) * Real.log σ) := by
      push_cast
      nlinarith [mul_nonneg hT₁0 (by linarith : 0 ≤ T₁ - 4)]
    refine (Real.exp_le_exp.2 h4).trans (le_of_eq ?_)
    rw [Real.exp_neg, Real.exp_nat_mul, Real.exp_log hσ0]
  have hpow : Real.sqrt σ ^ (4 * k) = σ ^ (2 * k) := by
    rw [show 4 * k = 2 * (2 * k) by ring, pow_mul, Real.sq_sqrt hσ0.le]
  have h := one_sub_mixCdf_le hm (4 * k) hσ0 hT₁0
  rw [hpow] at h
  have hfin : (σ ^ (2 * k))⁻¹ + m (4 * k) / σ ^ (2 * k) ≤ (σ ^ k)⁻¹ := by
    rw [inv_eq_one_div, ← add_div, div_le_iff₀ hσ2k, show 2 * k = k + k by ring, pow_add, ← mul_assoc,
      inv_mul_cancel₀ (by positivity), one_mul]
    linarith
  linarith

end TensorEngine.Programs.OuterNG.Swap
