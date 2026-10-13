/- The exact norm mean of K independent N(0, sigma^2) inputs (`step_norm_mean`): E ||x|| = sigma sqrt 2 Gamma((K+1)/2) / Gamma(K/2).

   Proof: the joint law of K independent standard Gaussians has density (2 pi)^(-K/2) exp(-||x||^2/2) against Lebesgue
   measure (`pi_gaussian_withDensity`); in polar coordinates (Mathlib's `integral_fun_norm_addHaar`) the mean of h(||x||) is
   a constant C times the radial integral of y^(K-1) h(y) exp(-y^2/2); the constant is fixed by total mass 1 (h = 1), and
   the two radial integrals are Gamma integrals (`integral_rpow_mul_exp_neg_mul_rpow`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Constructions.HaarToSphere
import Mathlib.MeasureTheory.Integral.Gamma
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamPositions.Defs

open MeasureTheory ProbabilityTheory ENNReal

namespace TensorEngine
namespace StepConstants

/-- K independent standard Gaussians have the product density against Lebesgue measure. -/
lemma pi_gaussian_withDensity (K : ℕ) :
    Measure.pi (fun _ : Fin K => gaussianReal 0 1) =
      (Measure.pi fun _ : Fin K => (volume : Measure ℝ)).withDensity (fun x => ∏ i, gaussianPDF 0 1 (x i)) := by
  refine Measure.pi_eq fun s hs => ?_
  have hmeas : Measurable (fun x : Fin K → ℝ => ∏ i, gaussianPDF 0 1 (x i)) :=
    Finset.measurable_prod _ fun i _ => (measurable_gaussianPDF 0 1).comp (measurable_pi_apply i)
  rw [withDensity_apply _ (MeasurableSet.univ_pi hs), ← lintegral_indicator (MeasurableSet.univ_pi hs)]
  have hpt : ∀ x : Fin K → ℝ, (Set.pi Set.univ s).indicator (fun x => ∏ i, gaussianPDF 0 1 (x i)) x =
      ENNReal.ofReal (∏ i, (s i).indicator (gaussianPDFReal 0 1) (x i)) := by
    intro x
    by_cases hx : x ∈ Set.pi Set.univ s
    · rw [Set.indicator_of_mem hx, ENNReal.ofReal_prod_of_nonneg
        (fun i _ => Set.indicator_nonneg (fun y _ => gaussianPDFReal_nonneg 0 1 y) _)]
      refine Finset.prod_congr rfl fun i _ => ?_
      rw [Set.indicator_of_mem (hx i (Set.mem_univ i)), gaussianPDF_def]
    · rw [Set.indicator_of_notMem hx]
      obtain ⟨i, hi⟩ : ∃ i, x i ∉ s i := by
        by_contra h
        exact hx fun i _ => by_contra fun hi => h ⟨i, hi⟩
      rw [Finset.prod_eq_zero (Finset.mem_univ i) (Set.indicator_of_notMem hi _)]
      simp
  simp_rw [hpt]
  have hint : ∀ i, Integrable ((s i).indicator (gaussianPDFReal 0 1)) :=
    fun i => (integrable_gaussianPDFReal 0 1).indicator (hs i)
  rw [← ofReal_integral_eq_lintegral_ofReal]
  · rw [integral_fintype_prod_eq_prod (fun i y => (s i).indicator (gaussianPDFReal 0 1) y),
      ENNReal.ofReal_prod_of_nonneg (fun i _ => integral_nonneg fun y =>
        Set.indicator_nonneg (fun z _ => gaussianPDFReal_nonneg 0 1 z) _)]
    refine Finset.prod_congr rfl fun i _ => ?_
    rw [integral_indicator (hs i), gaussianReal_apply_eq_integral 0 one_ne_zero (s i)]
  · exact Integrable.fintype_prod (fun i => hint i) |>.congr (ae_of_all _ fun x => rfl)
  · exact ae_of_all _ fun x => Finset.prod_nonneg fun i _ => Set.indicator_nonneg (fun y _ => gaussianPDFReal_nonneg 0 1 y) _

/-- In polar coordinates the mean of a radial function of K independent standard Gaussians is a constant C (not depending on
the function) times its radial integral against y^(K-1) exp(-y^2/2). -/
lemma radial_mean (K : ℕ) (hK : 0 < K) :
    ∃ C : ℝ, ∀ h : ℝ → ℝ, ∫ x : Fin K → ℝ, h (Real.sqrt (∑ i, x i ^ 2)) ∂(Measure.pi fun _ : Fin K => gaussianReal 0 1) =
      C * ∫ y in Set.Ioi (0 : ℝ), y ^ (K - 1) * (h y * Real.exp (-y ^ 2 / 2)) := by
  have : Nonempty (Fin K) := ⟨⟨0, hK⟩⟩
  refine ⟨((Real.sqrt (2 * Real.pi))⁻¹) ^ K * (K * (volume (Metric.ball (0 : EuclideanSpace ℝ (Fin K)) 1)).toReal),
    fun h => ?_⟩
  have hmeas : Measurable (fun x : Fin K → ℝ => ∏ i, gaussianPDF 0 1 (x i)) :=
    Finset.measurable_prod _ fun i _ => (measurable_gaussianPDF 0 1).comp (measurable_pi_apply i)
  rw [pi_gaussian_withDensity, integral_withDensity_eq_integral_toReal_smul hmeas
    (ae_of_all _ fun x => ENNReal.prod_lt_top fun i _ => by simp [gaussianPDF])]
  have hdens : ∀ x : Fin K → ℝ, (∏ i, gaussianPDF 0 1 (x i)).toReal =
      ((Real.sqrt (2 * Real.pi))⁻¹) ^ K * Real.exp (-(∑ i, x i ^ 2) / 2) := by
    intro x
    rw [ENNReal.toReal_prod]
    simp_rw [gaussianPDF_def, ENNReal.toReal_ofReal (gaussianPDFReal_nonneg _ _ _), gaussianPDFReal_def]
    simp only [NNReal.coe_one, mul_one, sub_zero, Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ,
      Fintype.card_fin, ← Real.exp_sum]
    congr 2
    rw [← Finset.sum_div, Finset.sum_neg_distrib]
  simp_rw [hdens, smul_eq_mul]
  have hG : ∀ x : Fin K → ℝ, ((Real.sqrt (2 * Real.pi))⁻¹) ^ K * Real.exp (-(∑ i, x i ^ 2) / 2) *
      h (Real.sqrt (∑ i, x i ^ 2)) = ((Real.sqrt (2 * Real.pi))⁻¹) ^ K *
        (fun r : ℝ => h r * Real.exp (-r ^ 2 / 2)) (Real.sqrt (∑ i, x i ^ 2)) := by
    intro x
    have hs : 0 ≤ ∑ i, x i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
    simp only [Real.sq_sqrt hs]
    ring
  simp_rw [hG]
  rw [integral_const_mul]
  have hpol : ∫ x : Fin K → ℝ, h ‖WithLp.toLp 2 x‖ * Real.exp (-‖WithLp.toLp 2 x‖ ^ 2 / 2) =
      ∫ y : EuclideanSpace ℝ (Fin K), h ‖y‖ * Real.exp (-‖y‖ ^ 2 / 2) :=
    (PiLp.volume_preserving_toLp (Fin K)).integral_comp (MeasurableEquiv.toLp 2 (Fin K → ℝ)).measurableEmbedding
      (fun y : EuclideanSpace ℝ (Fin K) => h ‖y‖ * Real.exp (-‖y‖ ^ 2 / 2))
  have hnorm : ∀ x : Fin K → ℝ, ‖WithLp.toLp 2 x‖ = Real.sqrt (∑ i, x i ^ 2) := by
    intro x
    simp [EuclideanSpace.norm_eq]
  have hmain : ∫ x : Fin K → ℝ, (fun r : ℝ => h r * Real.exp (-r ^ 2 / 2)) (Real.sqrt (∑ i, x i ^ 2)) =
      ∫ y : EuclideanSpace ℝ (Fin K), h ‖y‖ * Real.exp (-‖y‖ ^ 2 / 2) := by
    rw [← hpol]
    simp only [hnorm]
  have hpolar := integral_fun_norm_addHaar (volume : Measure (EuclideanSpace ℝ (Fin K)))
    (fun r : ℝ => h r * Real.exp (-r ^ 2 / 2))
  simp only [finrank_euclideanSpace_fin, nsmul_eq_mul, smul_eq_mul, measureReal_def] at hpolar
  have hvol : (Measure.pi fun _ : Fin K => (volume : Measure ℝ)) = (volume : Measure (Fin K → ℝ)) := rfl
  rw [hvol, hmain, hpolar]
  ring

/-- The radial Gamma integrals: ∫₀^∞ y^s exp(-y²/2) dy = (1/2)^(-(s+1)/2) (1/2) Γ((s+1)/2). -/
lemma radial_integral (s : ℕ) :
    ∫ y in Set.Ioi (0 : ℝ), y ^ s * Real.exp (-y ^ 2 / 2) =
      (1 / 2 : ℝ) ^ (-((s : ℝ) + 1) / 2) * (1 / 2) * Real.Gamma (((s : ℝ) + 1) / 2) := by
  have h := integral_rpow_mul_exp_neg_mul_rpow (p := 2) (q := (s : ℝ)) (b := 1 / 2) (by norm_num)
    (by linarith [Nat.cast_nonneg (α := ℝ) s]) (by norm_num)
  calc ∫ y in Set.Ioi (0 : ℝ), y ^ s * Real.exp (-y ^ 2 / 2)
      = ∫ y in Set.Ioi (0 : ℝ), y ^ (s : ℝ) * Real.exp (-(1 / 2) * y ^ (2 : ℝ)) :=
        setIntegral_congr_fun measurableSet_Ioi fun y _ => by
          simp only [Real.rpow_natCast, Real.rpow_two]
          ring_nf
    _ = _ := by simpa using h

lemma radial_integral_pos (s : ℕ) : 0 < ∫ y in Set.Ioi (0 : ℝ), y ^ s * Real.exp (-y ^ 2 / 2) := by
  rw [radial_integral]
  have : 0 < Real.Gamma (((s : ℝ) + 1) / 2) := Real.Gamma_pos_of_pos (by positivity)
  positivity

/-- The ratio of consecutive radial integrals: sqrt 2 Γ((n+2)/2) / Γ((n+1)/2). -/
lemma radial_ratio (n : ℕ) :
    (∫ y in Set.Ioi (0 : ℝ), y ^ (n + 1) * Real.exp (-y ^ 2 / 2)) /
        ∫ y in Set.Ioi (0 : ℝ), y ^ n * Real.exp (-y ^ 2 / 2) =
      Real.sqrt 2 * Real.Gamma (((n : ℝ) + 2) / 2) / Real.Gamma (((n : ℝ) + 1) / 2) := by
  rw [radial_integral, radial_integral]
  have hg1 : 0 < Real.Gamma (((n : ℝ) + 1) / 2) := Real.Gamma_pos_of_pos (by positivity)
  have hexp : (1 / 2 : ℝ) ^ (-(((n + 1 : ℕ) : ℝ) + 1) / 2) =
      (1 / 2 : ℝ) ^ (-((n : ℝ) + 1) / 2) * Real.sqrt 2 := by
    have : (1 / 2 : ℝ) ^ (-(((n + 1 : ℕ) : ℝ) + 1) / 2) =
        (1 / 2 : ℝ) ^ (-((n : ℝ) + 1) / 2) * (1 / 2 : ℝ) ^ (-(1 : ℝ) / 2) := by
      rw [← Real.rpow_add (by norm_num)]
      congr 1
      push_cast
      ring
    rw [this]
    congr 1
    rw [Real.sqrt_eq_rpow, neg_div, Real.rpow_neg (by norm_num), one_div, Real.inv_rpow (by norm_num), inv_inv]
  have hpos : 0 < (1 / 2 : ℝ) ^ (-((n : ℝ) + 1) / 2) := by positivity
  rw [hexp]
  push_cast
  have : ((n : ℝ) + 1 + 1) / 2 = ((n : ℝ) + 2) / 2 := by ring
  rw [this]
  field_simp

/-- **The exact norm mean of K independent standard Gaussians**: E ||Z|| = sqrt 2 Γ((K+1)/2) / Γ(K/2). -/
theorem norm_mean_std {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {K : ℕ} (hK : 0 < K)
    {Z : Fin K → Ω → ℝ} (hZ : AdamPositions.StdNoise Z) :
    ∫ ω, Real.sqrt (∑ u, Z u ω ^ 2) =
      Real.sqrt 2 * Real.Gamma (((K : ℝ) + 1) / 2) / Real.Gamma ((K : ℝ) / 2) := by
  obtain ⟨n, rfl⟩ : ∃ n, K = n + 1 := ⟨K - 1, by omega⟩
  have hmeas : AEMeasurable (fun ω (u : Fin (n + 1)) => Z u ω) volume :=
    aemeasurable_pi_iff.2 fun u => (hZ.law u).aemeasurable
  have hmap : (volume : Measure Ω).map (fun ω u => Z u ω) = Measure.pi (fun _ : Fin (n + 1) => gaussianReal 0 1) := by
    rw [(iIndepFun_iff_map_fun_eq_pi_map fun u => (hZ.law u).aemeasurable).1 hZ.indep]
    congr 1
    funext u
    exact (hZ.law u).map_eq
  have hint : ∫ ω, Real.sqrt (∑ u, Z u ω ^ 2) =
      ∫ x : Fin (n + 1) → ℝ, Real.sqrt (∑ i, x i ^ 2) ∂(Measure.pi fun _ : Fin (n + 1) => gaussianReal 0 1) := by
    rw [← hmap, integral_map hmeas]
    exact (by fun_prop : Continuous fun x : Fin (n + 1) → ℝ => Real.sqrt (∑ i, x i ^ 2)).aestronglyMeasurable
  obtain ⟨C, hC⟩ := radial_mean (n + 1) (Nat.succ_pos n)
  have h1 := hC fun _ => 1
  have h2 := hC id
  simp only [id, Nat.add_sub_cancel] at h1 h2
  have hmass : ∫ x : Fin (n + 1) → ℝ, (1 : ℝ) ∂(Measure.pi fun _ : Fin (n + 1) => gaussianReal 0 1) = 1 := by simp
  simp_rw [one_mul] at h1
  rw [hmass] at h1
  have hI := radial_integral_pos n
  have hCval : C = 1 / ∫ y in Set.Ioi (0 : ℝ), y ^ n * Real.exp (-y ^ 2 / 2) := by
    rw [eq_div_iff hI.ne']
    linarith
  have : ∀ y : ℝ, y ^ n * (y * Real.exp (-y ^ 2 / 2)) = y ^ (n + 1) * Real.exp (-y ^ 2 / 2) := fun y => by ring
  simp_rw [this] at h2
  rw [hint, h2, hCval, one_div, inv_mul_eq_div, radial_ratio]
  push_cast
  ring_nf

/-- **The exact norm mean** of K independent N(0, σ²) inputs: E ||x|| = |σ| sqrt 2 Γ((K+1)/2) / Γ(K/2). -/
theorem norm_mean_exact {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {K : ℕ} (hK : 0 < K)
    (σ : ℝ) (Z : Fin K → Ω → ℝ) (hZ : AdamPositions.StdNoise Z) :
    ∫ ω, Real.sqrt (∑ u, (σ * Z u ω) ^ 2) =
      |σ| * (Real.sqrt 2 * Real.Gamma (((K : ℝ) + 1) / 2) / Real.Gamma ((K : ℝ) / 2)) := by
  have : ∀ ω, Real.sqrt (∑ u, (σ * Z u ω) ^ 2) = |σ| * Real.sqrt (∑ u, Z u ω ^ 2) := fun ω => by
    simp_rw [mul_pow]
    rw [← Finset.mul_sum, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs]
  simp_rw [this]
  rw [integral_const_mul, norm_mean_std hK hZ]

end StepConstants
end TensorEngine
