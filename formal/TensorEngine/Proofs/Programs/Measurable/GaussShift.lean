/- Lipschitz dependence of E g(m + sN) on (m, s) for a merely Borel g (P76 (4.16)–(4.17), integrated; gap G5a).

   Along m_t = m + tΔm, s_t = s + tΔs the N(m_t, s_t²) density p_t has ∂_t p_t(y) = p_t(y)(wΔm + (w² − 1)Δs)/s_t with
   w = (y − m_t)/s_t (`hasDerivAt_gaussDens`). Integrating in t and swapping (Tonelli) bounds the change of E g(m + sN)
   by sup_t E|g(m_t + s_t N)(NΔm + (N² − 1)Δs)/s_t| (`abs_gauss_affine_sub_le`); g itself is never differentiated. -/
import Mathlib.Probability.Distributions.Gaussian.Real

open MeasureTheory ProbabilityTheory Real Set
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- The density of N(m, s²). -/
def gaussDens (m s y : ℝ) : ℝ := (√(2 * π) * s)⁻¹ * exp (-(y - m) ^ 2 / (2 * s ^ 2))

lemma gaussDens_nonneg {s : ℝ} (hs : 0 ≤ s) (m y : ℝ) : 0 ≤ gaussDens m s y := by
  unfold gaussDens
  positivity

lemma measurable_gaussDens (m s : ℝ) : Measurable (gaussDens m s) := by
  unfold gaussDens
  fun_prop

/-- N(0, 1) pushed forward by x ↦ m + sx is N(m, s²). -/
lemma map_affine_gaussianReal (m s : ℝ) :
    (gaussianReal 0 1).map (fun x => m + s * x) = gaussianReal m (s ^ 2).toNNReal := by
  have hcomp : (fun x : ℝ => m + s * x) = (m + ·) ∘ (s * ·) := rfl
  rw [hcomp, ← Measure.map_map (measurable_const_add m) (measurable_const_mul s), gaussianReal_map_const_mul,
    gaussianReal_map_const_add]
  congr 1
  · ring
  · ext
    simp [sq_nonneg]

lemma gaussianPDFReal_eq_gaussDens {s : ℝ} (hs : 0 < s) (m : ℝ) :
    gaussianPDFReal m (s ^ 2).toNNReal = gaussDens m s := by
  funext y
  rw [gaussianPDFReal_def, gaussDens, Real.coe_toNNReal _ (sq_nonneg s), Real.sqrt_mul' _ (sq_nonneg s),
    Real.sqrt_sq hs.le]

lemma gaussianReal_sq_eq_withDensity {s : ℝ} (hs : 0 < s) (m : ℝ) :
    gaussianReal m (s ^ 2).toNNReal = volume.withDensity (fun y => ENNReal.ofReal (gaussDens m s y)) := by
  rw [gaussianReal_of_var_ne_zero _ (by simp [hs.ne']), gaussianPDF_def,
    gaussianPDFReal_eq_gaussDens hs]

lemma lintegral_affine_gaussianReal {s : ℝ} (hs : 0 < s) (m : ℝ) {h : ℝ → ℝ≥0∞} (hh : Measurable h) :
    ∫⁻ x, h (m + s * x) ∂gaussianReal 0 1 = ∫⁻ y, ENNReal.ofReal (gaussDens m s y) * h y := by
  rw [← lintegral_map hh (by fun_prop), map_affine_gaussianReal m s, gaussianReal_sq_eq_withDensity hs,
    lintegral_withDensity_eq_lintegral_mul _ (measurable_gaussDens m s).ennreal_ofReal hh]
  rfl

lemma integral_affine_gaussianReal {s : ℝ} (hs : 0 < s) (m : ℝ) {g : ℝ → ℝ} (hg : Measurable g) :
    ∫ x, g (m + s * x) ∂gaussianReal 0 1 = ∫ y, gaussDens m s y * g y := by
  rw [← integral_map (by fun_prop) hg.aestronglyMeasurable, map_affine_gaussianReal m s,
    integral_gaussianReal_eq_integral_smul (by simp [hs.ne']),
    gaussianPDFReal_eq_gaussDens hs]
  rfl

lemma integrable_gaussDens_mul {s : ℝ} (hs : 0 < s) (m : ℝ) {g : ℝ → ℝ} (hg : Measurable g)
    (hi : Integrable (fun x => g (m + s * x)) (gaussianReal 0 1)) :
    Integrable (fun y => gaussDens m s y * g y) := by
  have hi' : Integrable g ((gaussianReal 0 1).map (fun x => m + s * x)) :=
    (integrable_map_measure hg.aestronglyMeasurable (by fun_prop)).2 hi
  rw [map_affine_gaussianReal m s, gaussianReal_sq_eq_withDensity hs, integrable_withDensity_iff_integrable_smul'
    (measurable_gaussDens m s).ennreal_ofReal (ae_of_all _ fun _ => ENNReal.ofReal_lt_top)] at hi'
  simpa [ENNReal.toReal_ofReal (gaussDens_nonneg hs.le m _)] using hi'

/-- ∂_t of the N(m + tΔm, (s + tΔs)²) density at y. -/
lemma hasDerivAt_gaussDens {m dm s ds y t : ℝ} (ht : 0 < s + t * ds) :
    HasDerivAt (fun t => gaussDens (m + t * dm) (s + t * ds) y)
      (gaussDens (m + t * dm) (s + t * ds) y * (((y - (m + t * dm)) / (s + t * ds)) * dm +
        (((y - (m + t * dm)) / (s + t * ds)) ^ 2 - 1) * ds) / (s + t * ds)) t := by
  have hμ : HasDerivAt (fun t => m + t * dm) dm t := by
    simpa using ((hasDerivAt_id t).mul_const dm).const_add m
  have hσ : HasDerivAt (fun t => s + t * ds) ds t := by
    simpa using ((hasDerivAt_id t).mul_const ds).const_add s
  have hc : 0 < √(2 * π) := Real.sqrt_pos.2 (by positivity)
  have h1 := (hσ.const_mul √(2 * π)).fun_inv (mul_pos hc ht).ne'
  have h2 := ((((hμ.const_sub y).fun_pow 2).fun_neg).fun_div ((hσ.fun_pow 2).const_mul 2)
    (by positivity)).exp
  convert h1.fun_mul h2 using 1
  · rfl
  have hσ0 := ht.ne'
  unfold gaussDens
  push_cast
  field_simp
  ring

/-- |E g(m + Δm + (s + Δs)N) − E g(m + sN)| ≤ M when E|g(m_t + s_t N)(NΔm + (N² − 1)Δs)/s_t| ≤ M for t ∈ [0, 1]. -/
theorem abs_gauss_affine_sub_le {g : ℝ → ℝ} (hg : Measurable g) {m dm s ds M : ℝ} (hs : 0 < s)
    (hs1 : 0 < s + ds) (hM0 : 0 ≤ M)
    (hi0 : Integrable (fun x => g (m + s * x)) (gaussianReal 0 1))
    (hi1 : Integrable (fun x => g (m + dm + (s + ds) * x)) (gaussianReal 0 1))
    (hM : ∀ t ∈ Icc (0 : ℝ) 1, ∫⁻ x, ‖g (m + t * dm + (s + t * ds) * x) *
      ((x * dm + (x ^ 2 - 1) * ds) / (s + t * ds))‖ₑ ∂gaussianReal 0 1 ≤ ENNReal.ofReal M) :
    |∫ x, g (m + dm + (s + ds) * x) ∂gaussianReal 0 1 - ∫ x, g (m + s * x) ∂gaussianReal 0 1| ≤ M := by
  set μ : ℝ → ℝ := fun t => m + t * dm
  set σ : ℝ → ℝ := fun t => s + t * ds
  have hσ : ∀ t ∈ Icc (0 : ℝ) 1, 0 < σ t := fun t ht => by
    have h : σ t = (1 - t) * s + t * (s + ds) := by
      simp only [σ]
      ring
    rw [h]
    rcases eq_or_lt_of_le ht.1 with h0 | h0
    · simp [← h0, hs]
    · nlinarith [ht.2]
  set D : ℝ → ℝ → ℝ := fun t y => gaussDens (μ t) (σ t) y * (((y - μ t) / σ t) * dm +
    (((y - μ t) / σ t) ^ 2 - 1) * ds) / σ t
  have hD : Measurable (Function.uncurry D) := by
    simp only [D, μ, σ, gaussDens]
    fun_prop
  have hD' : Measurable fun p : ℝ × ℝ => D p.2 p.1 := hD.comp measurable_swap
  have hftc : ∀ y, gaussDens (m + dm) (s + ds) y - gaussDens m s y = ∫ t in (0 : ℝ)..1, D t y := fun y => by
    have hcont : ContinuousOn (fun t => D t y) (uIcc 0 1) := by
      rw [uIcc_of_le zero_le_one]
      have hne : ∀ t ∈ Icc (0 : ℝ) 1, σ t ≠ 0 := fun t ht => (hσ t ht).ne'
      have hne' : ∀ t ∈ Icc (0 : ℝ) 1, √(2 * π) * σ t ≠ 0 := fun t ht =>
        mul_ne_zero (Real.sqrt_pos.2 (by positivity)).ne' (hne t ht)
      have hne2 : ∀ t ∈ Icc (0 : ℝ) 1, 2 * σ t ^ 2 ≠ 0 := fun t ht => by positivity [hne t ht]
      simp only [D, gaussDens]
      fun_prop (disch := assumption)
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t ht => hasDerivAt_gaussDens
      (hσ t (by rwa [uIcc_of_le zero_le_one] at ht))) (hcont.intervalIntegrable)]
    simp
  have hinner : ∀ t ∈ Ioc (0 : ℝ) 1, ∫⁻ y, ‖D t y‖ₑ * ‖g y‖ₑ ≤ ENNReal.ofReal M := fun t ht => by
    have ht' : t ∈ Icc (0 : ℝ) 1 := Ioc_subset_Icc_self ht
    have hσt := hσ t ht'
    have hpt : ∀ y, ‖D t y‖ₑ * ‖g y‖ₑ = ENNReal.ofReal (gaussDens (μ t) (σ t) y) *
        ‖g y * ((((y - μ t) / σ t) * dm + (((y - μ t) / σ t) ^ 2 - 1) * ds) / σ t)‖ₑ := fun y => by
      simp only [D, mul_div_assoc, enorm_mul, Real.enorm_of_nonneg (gaussDens_nonneg hσt.le _ _)]
      ring
    simp_rw [hpt]
    rw [← lintegral_affine_gaussianReal hσt (μ t) (by fun_prop)]
    refine (le_of_eq (lintegral_congr fun x => ?_)).trans (hM t ht')
    have hx : (μ t + σ t * x - μ t) / σ t = x := by
      field_simp
      ring
    rw [hx]
  have hlin : ∫⁻ y, ‖(gaussDens (m + dm) (s + ds) y - gaussDens m s y) * g y‖ₑ ≤ ENNReal.ofReal M := by
    calc ∫⁻ y, ‖(gaussDens (m + dm) (s + ds) y - gaussDens m s y) * g y‖ₑ
        ≤ ∫⁻ y, ∫⁻ t in Ioc (0 : ℝ) 1, ‖D t y‖ₑ * ‖g y‖ₑ := lintegral_mono fun y => by
          rw [hftc, enorm_mul, intervalIntegral.integral_of_le zero_le_one,
            lintegral_mul_const' _ _ enorm_ne_top]
          gcongr
          exact enorm_integral_le_lintegral_enorm _
      _ = ∫⁻ t in Ioc (0 : ℝ) 1, ∫⁻ y, ‖D t y‖ₑ * ‖g y‖ₑ :=
          lintegral_lintegral_swap (Measurable.aemeasurable (by fun_prop))
      _ ≤ ∫⁻ _ in Ioc (0 : ℝ) 1, ENNReal.ofReal M := setLIntegral_mono measurable_const hinner
      _ = ENNReal.ofReal M := by simp
  have hi0' := integrable_gaussDens_mul hs m hg hi0
  have hi1' := integrable_gaussDens_mul hs1 (m + dm) hg hi1
  rw [integral_affine_gaussianReal hs1 _ hg, integral_affine_gaussianReal hs _ hg, ← integral_sub hi1' hi0',
    ← Real.norm_eq_abs]
  simp_rw [← sub_mul]
  exact (norm_integral_le_lintegral_norm _).trans (ENNReal.toReal_le_of_le_ofReal hM0
    ((lintegral_congr fun y => (ofReal_norm _)).trans_le hlin))

end TensorEngine.Programs.Measurable
