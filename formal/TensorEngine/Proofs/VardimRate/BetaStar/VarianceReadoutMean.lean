-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.GaussianMatrixRows
import Mathlib.MeasureTheory.Integral.DominatedConvergence

open MeasureTheory ProbabilityTheory Filter Set
open scoped Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- The clipped-absolute test used by the variance witnesses. -/
def absClip (x : ℝ) : ℝ := min |x| 1

/-- The signed clipping gate before the final fresh matrix at odd depth. -/
def clipUnit (x : ℝ) : ℝ := max (-1) (min 1 x)

theorem abs_clipUnit (x : ℝ) : |clipUnit x| = absClip x := by
  rcases le_total x 0 with h|h
  · rcases le_total x (-1) with h'|h'
    · simp [clipUnit,absClip,min_eq_right (h.trans zero_le_one),max_eq_left h',
        abs_of_nonpos h,min_eq_right (by linarith : 1 ≤ -x)]
    · simp [clipUnit,absClip,min_eq_right (h.trans zero_le_one),max_eq_right h',
        abs_of_nonpos h,min_eq_left (by linarith : -x ≤ 1)]
  · rcases le_total x 1 with h'|h'
    · simp [clipUnit,absClip,min_eq_right h',abs_of_nonneg h,max_eq_right (by linarith : -1 ≤ x),
        min_eq_left h']
    · norm_num [clipUnit,absClip,min_eq_left h',abs_of_nonneg h,min_eq_right h']

theorem absClip_nonneg (x : ℝ) : 0 ≤ absClip x := le_min (abs_nonneg _) zero_le_one

theorem absClip_le_one (x : ℝ) : absClip x ≤ 1 := min_le_right _ _

theorem absClip_continuous : Continuous absClip := continuous_abs.min continuous_const

/-- Positive standard Gaussians give strict expectation inequalities for continuous functions. -/
private theorem stdGaussian_integral_lt {f g : ℝ → ℝ} (hf : Continuous f) (hg : Continuous g)
    (hfI : Integrable f (gaussianReal 0 1)) (hgI : Integrable g (gaussianReal 0 1))
    (h : ∀ x, f x ≤ g x) (x : ℝ) (hx : f x < g x) :
    (∫ x, f x ∂gaussianReal 0 1) < ∫ x, g x ∂gaussianReal 0 1 := by
  letI : (gaussianReal 0 1).IsOpenPosMeasure :=
    ⟨fun V hV hne h0 => (hV.measure_ne_zero volume hne) (gaussianReal_absolutelyContinuous' 0 one_ne_zero h0)⟩
  let d (x : ℝ) := g x-f x
  have hU : 0 < gaussianReal 0 1 {x | 0 < d x} :=
    (isOpen_Ioi.preimage (hg.sub hf)).measure_pos _ ⟨x,sub_pos.mpr hx⟩
  have hS : 0 < gaussianReal 0 1 (Function.support d) :=
    hU.trans_le (measure_mono fun x hx => ne_of_gt hx)
  have hh := (integral_pos_iff_support_of_nonneg (fun x => sub_nonneg.mpr (h x)) (hgI.sub hfI)).2 hS
  change 0 < ∫ x, g x-f x ∂gaussianReal 0 1 at hh
  rw [integral_sub hgI hfI] at hh
  exact sub_pos.mp hh

private theorem bounded_stdGauss_integrable {g : ℝ → ℝ} (hg : Continuous g)
    (hg₀ : ∀ x, 0 ≤ g x) (hg₁ : ∀ x, g x ≤ 1) : Integrable g (gaussianReal 0 1) :=
  (integrable_const (1:ℝ)).mono' hg.aestronglyMeasurable (ae_of_all _ fun x => by
    rw [Real.norm_eq_abs,abs_of_nonneg (hg₀ x)]
    exact hg₁ x)

/-- Mean of a clipped Gaussian readout at a specified nonnegative variance. -/
def gainMean (k : ℕ) (v : ℝ) : ℝ :=
  ∫ z : ℝ, absClip (Real.sqrt v*z)^k ∂gaussianReal 0 1

theorem gainMean_nonneg (k : ℕ) (v : ℝ) : 0 ≤ gainMean k v :=
  integral_nonneg (fun _ => pow_nonneg (absClip_nonneg _) _)

theorem gainMean_le_one (k : ℕ) (v : ℝ) : gainMean k v ≤ 1 := by
  let g (z : ℝ) := absClip (Real.sqrt v*z)^k
  have h0 (z : ℝ) : 0 ≤ g z := pow_nonneg (absClip_nonneg _) _
  have h1 (z : ℝ) : g z ≤ 1 := pow_le_one₀ (absClip_nonneg _) (absClip_le_one _)
  have hc : Continuous g := (absClip_continuous.comp (continuous_const.mul continuous_id)).pow k
  have hg : Integrable g (gaussianReal 0 1) := bounded_stdGauss_integrable hc h0 h1
  simpa only [gainMean,g,integral_const,probReal_univ,one_smul] using integral_mono hg (integrable_const (1:ℝ)) h1

theorem gainMean_strictMono (k : ℕ) (hk : 0 < k) {v w : ℝ} (hv : 0 ≤ v) (hvw : v < w) :
    gainMean k v < gainMean k w := by
  let f (s : ℝ) (z : ℝ) := absClip (Real.sqrt s*z)^k
  have hc (s : ℝ) : Continuous (f s) :=
    (absClip_continuous.comp (continuous_const.mul continuous_id)).pow k
  have hi (s : ℝ) : Integrable (f s) (gaussianReal 0 1) :=
    bounded_stdGauss_integrable (hc s) ((fun _ => pow_nonneg (absClip_nonneg _) _))
      (fun _ => pow_le_one₀ (absClip_nonneg _) (absClip_le_one _))
  have hle (z : ℝ) : absClip (Real.sqrt v*z) ≤ absClip (Real.sqrt w*z) := by
    unfold absClip
    simp only [abs_mul,abs_of_nonneg (Real.sqrt_nonneg _)]
    exact min_le_min_right _ (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hvw.le) (abs_nonneg _))
  let x := (2*Real.sqrt w)⁻¹
  have hX : 0 < x := inv_pos.mpr (mul_pos zero_lt_two (Real.sqrt_pos.2 (hv.trans_lt hvw)))
  have hw : Real.sqrt w*x = 1/2 := by unfold x; field_simp [ne_of_gt (Real.sqrt_pos.2 (hv.trans_lt hvw))]
  have hx : absClip (Real.sqrt v*x) < absClip (Real.sqrt w*x) := by
    unfold absClip
    rw [abs_of_nonneg (mul_nonneg (Real.sqrt_nonneg _) hX.le),abs_of_nonneg
      (mul_nonneg (Real.sqrt_nonneg _) hX.le),hw,min_eq_left (by norm_num : (1:ℝ)/2 ≤ 1)]
    exact (min_le_left _ _).trans_lt (by rw [← hw]; exact mul_lt_mul_of_pos_right (Real.sqrt_lt_sqrt hv hvw) hX)
  exact stdGaussian_integral_lt (hc v) (hc w) (hi v) (hi w)
    (fun z => pow_le_pow_left₀ (absClip_nonneg _) (hle z) k) x
    (pow_lt_pow_left₀ hx (absClip_nonneg _) hk.ne')

theorem gainMean_lt_one (k : ℕ) (hk : 0 < k) (v : ℝ) : gainMean k v < 1 := by
  let g (z : ℝ) := absClip (Real.sqrt v*z)^k
  have hc : Continuous g := (absClip_continuous.comp (continuous_const.mul continuous_id)).pow k
  have h0 (z : ℝ) : 0 ≤ g z := pow_nonneg (absClip_nonneg _) _
  have h1 (z : ℝ) : g z ≤ 1 := pow_le_one₀ (absClip_nonneg _) (absClip_le_one _)
  have hlt : g 0 < 1 := by simp [g,absClip,zero_pow hk.ne']
  have hh := stdGaussian_integral_lt hc continuous_const (bounded_stdGauss_integrable hc h0 h1)
    (integrable_const (1:ℝ)) h1 0 hlt
  simpa only [g,gainMean,integral_const,probReal_univ,one_smul] using hh

theorem gainMean_continuous (k : ℕ) : Continuous (gainMean k) := by
  rw [continuous_iff_continuousAt]
  intro v
  apply tendsto_integral_filter_of_dominated_convergence (bound := fun _ : ℝ => (1:ℝ))
  · exact Eventually.of_forall fun y =>
      ((absClip_continuous.comp (continuous_const.mul continuous_id)).pow k).aestronglyMeasurable
  · exact Eventually.of_forall fun y => ae_of_all _ fun z => by
      rw [Real.norm_eq_abs,abs_of_nonneg (pow_nonneg (absClip_nonneg _) _)]
      exact pow_le_one₀ (absClip_nonneg _) (absClip_le_one _)
  · exact integrable_const _
  · exact ae_of_all _ fun z =>
      ((absClip_continuous.comp (Real.continuous_sqrt.mul continuous_const)).pow k).tendsto v

theorem gainMean_atTop (k : ℕ) : Tendsto (gainMean k) atTop (𝓝 1) := by
  have he : (∫ _ : ℝ, (1:ℝ) ∂gaussianReal 0 1) = 1 := by simp
  rw [← he]
  apply tendsto_integral_filter_of_dominated_convergence (bound := fun _ : ℝ => (1:ℝ))
  · exact Eventually.of_forall fun y =>
      ((absClip_continuous.comp (continuous_const.mul continuous_id)).pow k).aestronglyMeasurable
  · exact Eventually.of_forall fun y => ae_of_all _ fun z => by
      rw [Real.norm_eq_abs,abs_of_nonneg (pow_nonneg (absClip_nonneg _) _)]
      exact pow_le_one₀ (absClip_nonneg _) (absClip_le_one _)
  · exact integrable_const _
  · have hz : ∀ᵐ z : ℝ ∂gaussianReal 0 1, z ≠ 0 := by
      haveI := nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
      simpa only [Set.mem_singleton_iff] using
        (measure_eq_zero_iff_ae_notMem.mp (measure_singleton (μ := gaussianReal 0 1) (0:ℝ)))
    filter_upwards [hz] with z hz
    refine tendsto_const_nhds.congr' ?_
    have ht := ((tendsto_mul_const_atTop_of_pos (abs_pos.mpr hz)).2 Real.tendsto_sqrt_atTop).eventually
      (eventually_ge_atTop (1:ℝ))
    filter_upwards [ht] with v hv
    simp only [absClip,abs_mul,abs_of_nonneg (Real.sqrt_nonneg _),min_eq_right hv,one_pow]

/-- Gaussian readout means can be computed either by scaling standard normals or by changing the variance. -/
theorem gainMean_gaussian (k : ℕ) (v : ℝ) (hv : 0 ≤ v) :
    (∫ z, absClip z^k ∂gaussianReal 0 v.toNNReal) = gainMean k v := by
  let f (z : ℝ) := Real.sqrt v*z
  have hf : Measurable f := measurable_const.mul measurable_id
  have hmap : (gaussianReal 0 1).map f = gaussianReal 0 v.toNNReal := by
    unfold f
    rw [gaussianReal_map_const_mul,mul_zero,mul_one]
    apply congrArg (gaussianReal 0)
    apply NNReal.eq
    simp only [NNReal.coe_mk,Real.sq_sqrt hv,Real.coe_toNNReal _ hv]
  rw [← hmap]
  have hm : AEStronglyMeasurable (fun z : ℝ => absClip z ^ k) ((gaussianReal 0 1).map f) :=
    (absClip_continuous.pow k).aestronglyMeasurable
  exact integral_map hf.aemeasurable hm

end TensorEngine.VardimReal.BetaStar
