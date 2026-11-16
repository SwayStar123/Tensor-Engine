/- Reductions for the Gaussian sign and orthant laws in `claims/sign_laws.py`. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Analysis.SpecialFunctions.PolarCoord
import Mathlib.Basic.Real.Sign
import Mathlib.MeasureTheory.Integral.Gamma
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace SignLaws

private lemma arcsine_measurable_sign : Measurable Real.sign := by
  unfold Real.sign
  exact Measurable.ite measurableSet_Iio measurable_const
    (Measurable.ite measurableSet_Ioi measurable_const measurable_const)

lemma arcsine_sign_integral_prod {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (Z1 Z2 : Ω → ℝ) (ρ : ℝ)
    (hInd : IndepFun Z1 Z2) (hZ1 : HasLaw Z1 (gaussianReal 0 1))
    (hZ2 : HasLaw Z2 (gaussianReal 0 1)) :
    (∫ ω, Real.sign (Z1 ω) *
      Real.sign (ρ * Z1 ω + Real.sqrt (1 - ρ ^ 2) * Z2 ω)) =
    ∫ p : ℝ × ℝ, Real.sign p.1 *
      Real.sign (ρ * p.1 + Real.sqrt (1 - ρ ^ 2) * p.2)
      ∂((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
  have hLinear : Measurable (fun p : ℝ × ℝ =>
      ρ * p.1 + Real.sqrt (1 - ρ ^ 2) * p.2) :=
    (measurable_fst.const_mul ρ).add
      (measurable_snd.const_mul (Real.sqrt (1 - ρ ^ 2)))
  have hSign : Measurable (fun p : ℝ × ℝ => Real.sign p.1 *
      Real.sign (ρ * p.1 + Real.sqrt (1 - ρ ^ 2) * p.2)) :=
    (arcsine_measurable_sign.comp measurable_fst).mul
      (arcsine_measurable_sign.comp hLinear)
  exact (hInd.hasLaw_prod hZ1 hZ2).integral_comp hSign.aestronglyMeasurable

lemma arcsine_orthant_measure_prod {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)] (Z1 Z2 : Ω → ℝ) (ρ : ℝ)
    (hInd : IndepFun Z1 Z2) (hZ1 : HasLaw Z1 (gaussianReal 0 1))
    (hZ2 : HasLaw Z2 (gaussianReal 0 1)) :
    volume {ω | 0 < Z1 ω ∧ 0 < ρ * Z1 ω + Real.sqrt (1 - ρ ^ 2) * Z2 ω} =
    ((gaussianReal 0 1).prod (gaussianReal 0 1))
      {p : ℝ × ℝ | 0 < p.1 ∧ 0 < ρ * p.1 + Real.sqrt (1 - ρ ^ 2) * p.2} := by
  have hLinear : Measurable (fun p : ℝ × ℝ =>
      ρ * p.1 + Real.sqrt (1 - ρ ^ 2) * p.2) :=
    (measurable_fst.const_mul ρ).add
      (measurable_snd.const_mul (Real.sqrt (1 - ρ ^ 2)))
  exact (hInd.hasLaw_prod hZ1 hZ2).measure_eq
    ((measurableSet_lt measurable_const measurable_fst).inter
      (measurableSet_lt measurable_const hLinear))

lemma arcsine_cos_sub (ρ θ : ℝ) (hρ : |ρ| ≤ 1) :
    Real.cos (θ - Real.arccos ρ) =
      ρ * Real.cos θ + Real.sqrt (1 - ρ ^ 2) * Real.sin θ := by
  rw [Real.cos_sub, Real.cos_arccos (abs_le.mp hρ).1 (abs_le.mp hρ).2,
    Real.sin_arccos]
  ring

lemma arcsine_linear_polar (ρ r θ : ℝ) (hρ : |ρ| ≤ 1) :
    ρ * (r * Real.cos θ) + Real.sqrt (1 - ρ ^ 2) * (r * Real.sin θ) =
      r * Real.cos (θ - Real.arccos ρ) := by
  rw [arcsine_cos_sub ρ θ hρ]
  ring

lemma arcsine_cos_pos_iff {θ : ℝ}
    (hLower : -(Real.pi + Real.pi / 2) ≤ θ) (hUpper : θ ≤ Real.pi + Real.pi / 2) :
    0 < Real.cos θ ↔ -(Real.pi / 2) < θ ∧ θ < Real.pi / 2 := by
  constructor
  · intro hCos
    constructor
    · by_contra h
      have hNonpos : Real.cos (-θ) ≤ 0 :=
        Real.cos_nonpos_of_pi_div_two_le_of_le (by linarith) (by linarith)
      rw [Real.cos_neg] at hNonpos
      linarith
    · by_contra h
      have hNonpos : Real.cos θ ≤ 0 :=
        Real.cos_nonpos_of_pi_div_two_le_of_le (by linarith) hUpper
      linarith
  · intro hθ
    exact Real.cos_pos_of_mem_Ioo hθ

lemma arcsine_orthant_polar_iff (ρ r θ : ℝ) (hρ : |ρ| ≤ 1) (hr : 0 < r)
    (hθ : θ ∈ Set.Ioo (-Real.pi) Real.pi) :
    (0 < r * Real.cos θ ∧
      0 < ρ * (r * Real.cos θ) + Real.sqrt (1 - ρ ^ 2) * (r * Real.sin θ)) ↔
    Real.arccos ρ - Real.pi / 2 < θ ∧ θ < Real.pi / 2 := by
  rw [arcsine_linear_polar ρ r θ hρ, mul_pos_iff_of_pos_left hr,
    mul_pos_iff_of_pos_left hr]
  have hα0 := Real.arccos_nonneg ρ
  have hαπ := Real.arccos_le_pi ρ
  have hπ := Real.pi_pos
  constructor
  · rintro ⟨hCos, hShift⟩
    have hCentral := (arcsine_cos_pos_iff (θ := θ) (by linarith [hθ.1])
      (by linarith [hθ.2])).mp hCos
    have hShiftCentral := (arcsine_cos_pos_iff (θ := θ - Real.arccos ρ)
      (by linarith [hCentral.1]) (by linarith [hCentral.2])).mp hShift
    exact ⟨by linarith [hShiftCentral.1], hCentral.2⟩
  · rintro ⟨hLower, hUpper⟩
    constructor
    · exact Real.cos_pos_of_mem_Ioo ⟨by linarith, hUpper⟩
    · exact Real.cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩

lemma arcsine_radius_sq (r θ : ℝ) :
    (r * Real.cos θ) ^ 2 + (r * Real.sin θ) ^ 2 = r ^ 2 := by
  calc
    _ = r ^ 2 * (Real.cos θ ^ 2 + Real.sin θ ^ 2) := by ring
    _ = r ^ 2 := by rw [Real.cos_sq_add_sin_sq, mul_one]

lemma arcsine_radial_integral :
    ∫ r in Set.Ioi (0 : ℝ), r * Real.exp (-r ^ 2 / 2) = 1 := by
  have h := integral_rpow_mul_exp_neg_mul_rpow
    (p := 2) (q := 1) (b := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
  rw [show ((1 : ℝ) + 1) / 2 = 1 by norm_num,
    show (-((1 : ℝ) + 1)) / 2 = -1 by norm_num,
    Real.rpow_neg_one, Real.Gamma_one] at h
  norm_num only [Real.rpow_one, Real.rpow_two] at h
  calc
    _ = ∫ r in Set.Ioi (0 : ℝ), r * Real.exp (-(1 / 2 : ℝ) * r ^ 2) := by
      refine setIntegral_congr_fun measurableSet_Ioi ?_
      intro r _
      change r * Real.exp (-r ^ 2 / 2) = r * Real.exp (-(1 / 2 : ℝ) * r ^ 2)
      rw [show -r ^ 2 / 2 = -(1 / 2 : ℝ) * r ^ 2 by ring]
    _ = 1 := h

lemma arcsine_angle_formulas (ρ : ℝ) :
    1 - 2 * Real.arccos ρ / Real.pi = 2 / Real.pi * Real.arcsin ρ ∧
    (Real.pi - Real.arccos ρ) / (2 * Real.pi) =
      1 / 4 + Real.arcsin ρ / (2 * Real.pi) := by
  rw [Real.arccos_eq_pi_div_two_sub_arcsin]
  constructor
  · field_simp [Real.pi_ne_zero]
    all_goals ring
  · field_simp [Real.pi_ne_zero]
    all_goals ring

private def arcsine_orthant (ρ : ℝ) : Set (ℝ × ℝ) :=
  {p | 0 < p.1 ∧ 0 < ρ * p.1 + Real.sqrt (1 - ρ ^ 2) * p.2}

private lemma arcsine_orthant_measurable (ρ : ℝ) : MeasurableSet (arcsine_orthant ρ) :=
  (measurableSet_lt measurable_const measurable_fst).inter
    (measurableSet_lt measurable_const
      ((measurable_fst.const_mul ρ).add
        (measurable_snd.const_mul (Real.sqrt (1 - ρ ^ 2)))))

lemma arcsine_gaussian_density (p : ℝ × ℝ) :
    gaussianPDFReal 0 1 p.1 * gaussianPDFReal 0 1 p.2 =
      (2 * Real.pi)⁻¹ * Real.exp (-(p.1 ^ 2 + p.2 ^ 2) / 2) := by
  simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
  calc
    _ = (Real.sqrt (2 * Real.pi) * Real.sqrt (2 * Real.pi))⁻¹ *
        (Real.exp (-p.1 ^ 2 / 2) * Real.exp (-p.2 ^ 2 / 2)) := by
      rw [mul_inv_rev]
      ring
    _ = _ := by
      rw [Real.mul_self_sqrt (show 0 ≤ 2 * Real.pi by linarith [Real.pi_pos]),
        ← Real.exp_add,
        show -p.1 ^ 2 / 2 + -p.2 ^ 2 / 2 = -(p.1 ^ 2 + p.2 ^ 2) / 2 by ring]

lemma arcsine_gaussian_plane_integral (f : ℝ × ℝ → ℝ) :
    (∫ p, f p ∂((gaussianReal 0 1).prod (gaussianReal 0 1))) =
      (2 * Real.pi)⁻¹ * ∫ p, Real.exp (-(p.1 ^ 2 + p.2 ^ 2) / 2) * f p := by
  rw [gaussianReal_of_var_ne_zero 0 (one_ne_zero : (1 : NNReal) ≠ 0),
    prod_withDensity (measurable_gaussianPDF 0 1) (measurable_gaussianPDF 0 1),
    ← Measure.volume_eq_prod]
  rw [integral_withDensity_eq_integral_toReal_smul
    (f := fun p : ℝ × ℝ => gaussianPDF 0 1 p.1 * gaussianPDF 0 1 p.2)
    (((measurable_gaussianPDF 0 1).comp measurable_fst).mul
      ((measurable_gaussianPDF 0 1).comp measurable_snd))
    (ae_of_all _ fun _ => ENNReal.mul_lt_top gaussianPDF_lt_top gaussianPDF_lt_top)]
  simp only [ENNReal.toReal_mul, toReal_gaussianPDF, smul_eq_mul,
    arcsine_gaussian_density, mul_assoc, integral_const_mul]

lemma arcsine_orthant_polar_integral (ρ : ℝ) (hρ : |ρ| ≤ 1) :
    (∫ p : ℝ × ℝ, Real.exp (-(p.1 ^ 2 + p.2 ^ 2) / 2) *
      (arcsine_orthant ρ).indicator (fun _ => (1 : ℝ)) p) =
    ∫ p : ℝ × ℝ in polarCoord.target, (p.1 * Real.exp (-p.1 ^ 2 / 2)) *
      (Set.Ioo (Real.arccos ρ - Real.pi / 2) (Real.pi / 2)).indicator
        (fun _ => (1 : ℝ)) p.2 := by
  rw [← integral_comp_polarCoord_symm (fun p : ℝ × ℝ =>
    Real.exp (-(p.1 ^ 2 + p.2 ^ 2) / 2) *
      (arcsine_orthant ρ).indicator (fun _ => (1 : ℝ)) p)]
  refine setIntegral_congr_fun (measurableSet_Ioi.prod measurableSet_Ioo) ?_
  intro p hp
  change p.1 * (Real.exp (-((p.1 * Real.cos p.2) ^ 2 +
    (p.1 * Real.sin p.2) ^ 2) / 2) *
      (arcsine_orthant ρ).indicator (fun _ => (1 : ℝ))
        (p.1 * Real.cos p.2, p.1 * Real.sin p.2)) =
    (p.1 * Real.exp (-p.1 ^ 2 / 2)) *
      (Set.Ioo (Real.arccos ρ - Real.pi / 2) (Real.pi / 2)).indicator
        (fun _ => (1 : ℝ)) p.2
  rw [arcsine_radius_sq]
  have hWedge := arcsine_orthant_polar_iff ρ p.1 p.2 hρ hp.1 hp.2
  by_cases hθ : p.2 ∈ Set.Ioo (Real.arccos ρ - Real.pi / 2) (Real.pi / 2)
  · have hMem : (p.1 * Real.cos p.2, p.1 * Real.sin p.2) ∈ arcsine_orthant ρ :=
      hWedge.mpr hθ
    rw [Set.indicator_of_mem hMem, Set.indicator_of_mem hθ]
    ring
  · have hNotMem : (p.1 * Real.cos p.2, p.1 * Real.sin p.2) ∉ arcsine_orthant ρ :=
      fun h => hθ (hWedge.mp h)
    rw [Set.indicator_of_notMem hNotMem, Set.indicator_of_notMem hθ]
    ring

lemma arcsine_angular_integral (ρ : ℝ) :
    (∫ θ in Set.Ioo (-Real.pi) Real.pi,
      (Set.Ioo (Real.arccos ρ - Real.pi / 2) (Real.pi / 2)).indicator
        (fun _ => (1 : ℝ)) θ) = Real.pi - Real.arccos ρ := by
  have hSubset : Set.Ioo (Real.arccos ρ - Real.pi / 2) (Real.pi / 2) ⊆
      Set.Ioo (-Real.pi) Real.pi := by
    intro θ hθ
    exact ⟨by linarith [hθ.1, Real.arccos_nonneg ρ, Real.pi_pos],
      by linarith [hθ.2, Real.pi_pos]⟩
  have hBounds : Real.arccos ρ - Real.pi / 2 ≤ Real.pi / 2 := by
    linarith [Real.arccos_le_pi ρ]
  rw [setIntegral_indicator measurableSet_Ioo, Set.inter_eq_self_of_subset_right hSubset,
    setIntegral_const, Real.volume_real_Ioo_of_le hBounds]
  change (Real.pi / 2 - (Real.arccos ρ - Real.pi / 2)) * 1 = _
  ring

lemma arcsine_orthant_probability (ρ : ℝ) (hρ : |ρ| ≤ 1) :
    (((gaussianReal 0 1).prod (gaussianReal 0 1)) (arcsine_orthant ρ)).toReal =
      1 / 4 + Real.arcsin ρ / (2 * Real.pi) := by
  calc
    _ = ∫ p, (arcsine_orthant ρ).indicator (fun _ => (1 : ℝ)) p
        ∂((gaussianReal 0 1).prod (gaussianReal 0 1)) :=
      (integral_indicator_one (arcsine_orthant_measurable ρ)).symm
    _ = (2 * Real.pi)⁻¹ * (Real.pi - Real.arccos ρ) := by
      rw [arcsine_gaussian_plane_integral, arcsine_orthant_polar_integral ρ hρ]
      change (2 * Real.pi)⁻¹ * (∫ p : ℝ × ℝ in
        Set.Ioi 0 ×ˢ Set.Ioo (-Real.pi) Real.pi,
        (p.1 * Real.exp (-p.1 ^ 2 / 2)) *
          (Set.Ioo (Real.arccos ρ - Real.pi / 2) (Real.pi / 2)).indicator
            (fun _ => (1 : ℝ)) p.2) = _
      rw [Measure.volume_eq_prod,
        setIntegral_prod_mul (fun r : ℝ => r * Real.exp (-r ^ 2 / 2))
          ((Set.Ioo (Real.arccos ρ - Real.pi / 2) (Real.pi / 2)).indicator
            (fun _ => (1 : ℝ))) (Set.Ioi 0) (Set.Ioo (-Real.pi) Real.pi),
        arcsine_radial_integral,
        arcsine_angular_integral, one_mul]
    _ = _ := by
      rw [mul_comm, ← div_eq_mul_inv]
      exact (arcsine_angle_formulas ρ).2

lemma arcsine_sign_quadrants {α : Type*} [MeasurableSpace α] (μ : Measure α)
    [IsFiniteMeasure μ] (f g : α → ℝ) (hf : Measurable f) (hg : Measurable g) :
    (∫ x, Real.sign (f x) * Real.sign (g x) ∂μ) =
      (μ {x | 0 < f x ∧ 0 < g x}).toReal + (μ {x | f x < 0 ∧ g x < 0}).toReal -
        (μ {x | 0 < f x ∧ g x < 0}).toReal - (μ {x | f x < 0 ∧ 0 < g x}).toReal := by
  let A : Set α := {x | 0 < f x ∧ 0 < g x}
  let B : Set α := {x | f x < 0 ∧ g x < 0}
  let C : Set α := {x | 0 < f x ∧ g x < 0}
  let D : Set α := {x | f x < 0 ∧ 0 < g x}
  have hA : MeasurableSet A :=
    (measurableSet_lt measurable_const hf).inter (measurableSet_lt measurable_const hg)
  have hB : MeasurableSet B :=
    (measurableSet_lt hf measurable_const).inter (measurableSet_lt hg measurable_const)
  have hC : MeasurableSet C :=
    (measurableSet_lt measurable_const hf).inter (measurableSet_lt hg measurable_const)
  have hD : MeasurableSet D :=
    (measurableSet_lt hf measurable_const).inter (measurableSet_lt measurable_const hg)
  have iA : Integrable (A.indicator (fun _ => (1 : ℝ))) μ :=
    (integrable_const 1).indicator hA
  have iB : Integrable (B.indicator (fun _ => (1 : ℝ))) μ :=
    (integrable_const 1).indicator hB
  have iC : Integrable (C.indicator (fun _ => (1 : ℝ))) μ :=
    (integrable_const 1).indicator hC
  have iD : Integrable (D.indicator (fun _ => (1 : ℝ))) μ :=
    (integrable_const 1).indicator hD
  calc
    _ = ∫ x, A.indicator (fun _ => (1 : ℝ)) x + B.indicator (fun _ => (1 : ℝ)) x -
        C.indicator (fun _ => (1 : ℝ)) x - D.indicator (fun _ => (1 : ℝ)) x ∂μ := by
      apply integral_congr_ae
      refine ae_of_all _ fun x => ?_
      by_cases hfn : f x < 0
      all_goals by_cases hfp : 0 < f x
      all_goals by_cases hgn : g x < 0
      all_goals by_cases hgp : 0 < g x
      all_goals simp [A, B, C, D, Real.sign, hfn, hfp, hgn, hgp]
      all_goals linarith
    _ = _ := by
      rw [integral_sub
          (f := fun x => A.indicator (fun _ => (1 : ℝ)) x +
            B.indicator (fun _ => (1 : ℝ)) x - C.indicator (fun _ => (1 : ℝ)) x)
          ((iA.add iB).sub iC) iD,
        integral_sub
          (f := fun x => A.indicator (fun _ => (1 : ℝ)) x +
            B.indicator (fun _ => (1 : ℝ)) x) (iA.add iB) iC,
        integral_add iA iB]
      simp only [integral_indicator_const (1 : ℝ) hA, integral_indicator_const (1 : ℝ) hB,
        integral_indicator_const (1 : ℝ) hC, integral_indicator_const (1 : ℝ) hD,
        smul_eq_mul, mul_one]
      rfl

private lemma arcsine_gaussian_neg_preserving :
    MeasurePreserving (fun x : ℝ => -x) (gaussianReal 0 1) (gaussianReal 0 1) := by
  refine ⟨measurable_neg, ?_⟩
  simpa only [neg_zero] using (gaussianReal_map_neg (μ := 0) (v := 1))

lemma arcsine_quadrant_symmetries (ρ : ℝ) :
    let μ := (gaussianReal 0 1).prod (gaussianReal 0 1)
    let L : ℝ × ℝ → ℝ := fun p => ρ * p.1 + Real.sqrt (1 - ρ ^ 2) * p.2
    μ {p | p.1 < 0 ∧ L p < 0} = μ (arcsine_orthant ρ) ∧
      μ {p | 0 < p.1 ∧ L p < 0} = μ (arcsine_orthant (-ρ)) ∧
      μ {p | p.1 < 0 ∧ 0 < L p} = μ (arcsine_orthant (-ρ)) := by
  intro μ L
  have hBoth := (arcsine_gaussian_neg_preserving.prod
    arcsine_gaussian_neg_preserving).hasLaw.measure_eq (arcsine_orthant_measurable ρ)
  have hSecond := ((MeasurePreserving.id (gaussianReal 0 1)).prod
    arcsine_gaussian_neg_preserving).hasLaw.measure_eq (arcsine_orthant_measurable (-ρ))
  have hFirst := (arcsine_gaussian_neg_preserving.prod
    (MeasurePreserving.id (gaussianReal 0 1))).hasLaw.measure_eq
      (arcsine_orthant_measurable (-ρ))
  change μ {p | 0 < -p.1 ∧
    0 < ρ * (-p.1) + Real.sqrt (1 - ρ ^ 2) * (-p.2)} = _ at hBoth
  change μ {p | 0 < p.1 ∧
    0 < (-ρ) * p.1 + Real.sqrt (1 - (-ρ) ^ 2) * (-p.2)} = _ at hSecond
  change μ {p | 0 < -p.1 ∧
    0 < (-ρ) * (-p.1) + Real.sqrt (1 - (-ρ) ^ 2) * p.2} = _ at hFirst
  have eBoth (p : ℝ × ℝ) :
      ρ * (-p.1) + Real.sqrt (1 - ρ ^ 2) * (-p.2) = -L p := by
    dsimp [L]
    ring
  have eSecond (p : ℝ × ℝ) :
      (-ρ) * p.1 + Real.sqrt (1 - (-ρ) ^ 2) * (-p.2) = -L p := by
    rw [neg_sq]
    dsimp [L]
    ring
  have eFirst (p : ℝ × ℝ) :
      (-ρ) * (-p.1) + Real.sqrt (1 - (-ρ) ^ 2) * p.2 = L p := by
    rw [neg_sq]
    dsimp [L]
    ring
  simp only [eBoth, neg_pos] at hBoth
  simp only [eSecond, neg_pos] at hSecond
  simp only [eFirst, neg_pos] at hFirst
  exact ⟨hBoth, hSecond, hFirst⟩

lemma arcsine_sign_probability (ρ : ℝ) (hρ : |ρ| ≤ 1) :
    (∫ p : ℝ × ℝ, Real.sign p.1 *
      Real.sign (ρ * p.1 + Real.sqrt (1 - ρ ^ 2) * p.2)
      ∂((gaussianReal 0 1).prod (gaussianReal 0 1))) =
        2 / Real.pi * Real.arcsin ρ := by
  have hQuadrants := arcsine_sign_quadrants
    ((gaussianReal 0 1).prod (gaussianReal 0 1))
    (fun p : ℝ × ℝ => p.1)
    (fun p : ℝ × ℝ => ρ * p.1 + Real.sqrt (1 - ρ ^ 2) * p.2)
    measurable_fst ((measurable_fst.const_mul ρ).add
      (measurable_snd.const_mul (Real.sqrt (1 - ρ ^ 2))))
  rcases arcsine_quadrant_symmetries ρ with ⟨hBoth, hSecond, hFirst⟩
  rw [hQuadrants, hBoth, hSecond, hFirst]
  change
    (((gaussianReal 0 1).prod (gaussianReal 0 1)) (arcsine_orthant ρ)).toReal +
      (((gaussianReal 0 1).prod (gaussianReal 0 1)) (arcsine_orthant ρ)).toReal -
      (((gaussianReal 0 1).prod (gaussianReal 0 1)) (arcsine_orthant (-ρ))).toReal -
      (((gaussianReal 0 1).prod (gaussianReal 0 1)) (arcsine_orthant (-ρ))).toReal = _
  rw [arcsine_orthant_probability ρ hρ,
    arcsine_orthant_probability (-ρ) (by simpa only [abs_neg] using hρ), Real.arcsin_neg]
  field_simp [Real.pi_ne_zero]
  all_goals ring

theorem sign_product_arcsine :
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (Z1 Z2 : Ω → ℝ) (ρ : ℝ),
    IndepFun Z1 Z2 → HasLaw Z1 (gaussianReal 0 1) → HasLaw Z2 (gaussianReal 0 1) → |ρ| ≤ 1 →
    let Y : Ω → ℝ := fun ω => ρ * Z1 ω + Real.sqrt (1 - ρ ^ 2) * Z2 ω
    ∫ ω, Real.sign (Z1 ω) * Real.sign (Y ω) = 2 / Real.pi * Real.arcsin ρ ∧
      (volume {ω | 0 < Z1 ω ∧ 0 < Y ω}).toReal = 1 / 4 + Real.arcsin ρ / (2 * Real.pi)) := by
  intro Ω _ _ Z1 Z2 ρ hInd hZ1 hZ2 hρ Y
  constructor
  · change (∫ ω, Real.sign (Z1 ω) *
      Real.sign (ρ * Z1 ω + Real.sqrt (1 - ρ ^ 2) * Z2 ω)) = _
    rw [arcsine_sign_integral_prod Z1 Z2 ρ hInd hZ1 hZ2]
    exact arcsine_sign_probability ρ hρ
  · change (volume {ω | 0 < Z1 ω ∧
      0 < ρ * Z1 ω + Real.sqrt (1 - ρ ^ 2) * Z2 ω}).toReal = _
    rw [arcsine_orthant_measure_prod Z1 Z2 ρ hInd hZ1 hZ2]
    exact arcsine_orthant_probability ρ hρ

end SignLaws
end TensorEngine
