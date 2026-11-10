/- A ratio readout u = m / (√v + e) whose denominator concentrates: E u² is within explicit factors of E m² / (s + e)²
   (the abstract half of `frozen_ratio_rms`). -/
import Mathlib.Probability.Moments.Variance
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open MeasureTheory ProbabilityTheory

namespace TensorEngine

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- Cauchy–Schwarz against an indicator: E[f 1_B] ≤ √(E f² · P B). -/
lemma integral_mul_indicator_le {f : Ω → ℝ} {B : Set Ω} (hB : MeasurableSet B)
    (hf : Integrable f) (hf2 : Integrable (fun ω => f ω ^ 2)) :
    ∫ ω, f ω * B.indicator (fun _ => (1 : ℝ)) ω ≤
      Real.sqrt ((∫ ω, f ω ^ 2) * (volume B).toReal) := by
  set I : Ω → ℝ := B.indicator (fun _ => (1 : ℝ)) with hI
  have hIint : Integrable I := (integrable_const (1 : ℝ)).indicator hB
  have hfI : Integrable (fun ω => f ω * I ω) := by
    refine hf.mono (hf.1.mul hIint.1) (Filter.Eventually.of_forall fun ω => ?_)
    by_cases h : ω ∈ B <;> simp [hI, h]
  have hI1 : ∫ ω, I ω = (volume B).toReal := by
    rw [hI, integral_indicator hB]; simp [measureReal_def]
  have hII : ∀ ω, I ω * I ω = I ω := fun ω => by by_cases h : ω ∈ B <;> simp [hI, h]
  have key : ∀ t : ℝ, 0 ≤ (∫ ω, f ω ^ 2) * (t * t) + (-2 * ∫ ω, f ω * I ω) * t + (volume B).toReal := by
    intro t
    have h0 : 0 ≤ ∫ ω, (t * f ω - I ω) ^ 2 := integral_nonneg fun ω => sq_nonneg _
    have h1 : ∫ ω, (t * f ω - I ω) ^ 2 =
        t ^ 2 * (∫ ω, f ω ^ 2) - 2 * t * (∫ ω, f ω * I ω) + (volume B).toReal := by
      have e : ∀ ω, (t * f ω - I ω) ^ 2 =
          t ^ 2 * f ω ^ 2 - 2 * t * (f ω * I ω) + I ω := fun ω => by
        have := hII ω
        nlinarith
      simp_rw [e]
      have A1 : Integrable (fun ω => t ^ 2 * f ω ^ 2) := hf2.const_mul _
      have A2 : Integrable (fun ω => 2 * t * (f ω * I ω)) := hfI.const_mul _
      calc ∫ ω, (t ^ 2 * f ω ^ 2 - 2 * t * (f ω * I ω) + I ω)
          = (∫ ω, (t ^ 2 * f ω ^ 2 - 2 * t * (f ω * I ω))) + ∫ ω, I ω := integral_add (A1.sub A2) hIint
        _ = _ := by
          rw [integral_sub A1 A2, integral_const_mul, integral_const_mul, hI1]
    nlinarith
  have hd := discrim_le_zero key
  unfold discrim at hd
  apply Real.le_sqrt_of_sq_le
  nlinarith


/-- Pointwise: a ratio u = m / (√v + e) with m² ≤ W² v. -/
lemma ratio_sq_le_W {m v e W : ℝ} (hv : 0 ≤ v) (he : 0 < e) (hmv : m ^ 2 ≤ W ^ 2 * v) :
    (m / (Real.sqrt v + e)) ^ 2 ≤ W ^ 2 := by
  have hD : 0 < Real.sqrt v + e := by positivity
  rw [div_pow, div_le_iff₀ (by positivity)]
  have : v ≤ (Real.sqrt v + e) ^ 2 := by
    nlinarith [Real.sq_sqrt hv, Real.sqrt_nonneg v]
  nlinarith [sq_nonneg W]

lemma ratio_sq_le_e {m v e : ℝ} (he : 0 < e) :
    (m / (Real.sqrt v + e)) ^ 2 ≤ m ^ 2 / e ^ 2 := by
  rw [div_pow]
  apply div_le_div_of_nonneg_left (sq_nonneg m) (by positivity)
  nlinarith [Real.sqrt_nonneg v]

lemma sqrt_band {v s : ℝ} (hs : 0 < s) (h : |v - s ^ 2| ≤ 3 / 4 * s ^ 2) :
    s / 2 ≤ Real.sqrt v ∧ Real.sqrt v ≤ 2 * s := by
  obtain ⟨h1, h2⟩ := abs_le.1 h
  constructor
  · apply Real.le_sqrt_of_sq_le; nlinarith
  · rw [Real.sqrt_le_iff]; constructor <;> nlinarith

/-- **Sandwich** for a ratio readout. -/
theorem ratio_rms_sandwich (m v : Ω → ℝ) (hm : Measurable m) (hv : Measurable v)
    (hm2 : Integrable (fun ω => m ω ^ 2)) (hm4 : Integrable (fun ω => m ω ^ 4))
    (s e W p K : ℝ) (hs : 0 < s) (he : 0 < e) (hp0 : 0 ≤ p) (hK : 0 ≤ K)
    (hv0 : ∀ ω, 0 ≤ v ω) (hmv : ∀ ω, m ω ^ 2 ≤ W ^ 2 * v ω)
    (hp : volume {ω | 3 / 4 * s ^ 2 < |v ω - s ^ 2|} ≤ ENNReal.ofReal p)
    (h4 : ∫ ω, m ω ^ 4 ≤ K * (∫ ω, m ω ^ 2) ^ 2) :
    (1 - Real.sqrt (K * p)) * (∫ ω, m ω ^ 2) / (2 * s + e) ^ 2 ≤ ∫ ω, (m ω / (Real.sqrt (v ω) + e)) ^ 2 ∧
    ∫ ω, (m ω / (Real.sqrt (v ω) + e)) ^ 2 ≤ (∫ ω, m ω ^ 2) / (s / 2 + e) ^ 2 +
      min (W ^ 2 * p) (Real.sqrt (K * p) * (∫ ω, m ω ^ 2) / e ^ 2) := by
  set B : Set Ω := {ω | 3 / 4 * s ^ 2 < |v ω - s ^ 2|} with hBdef
  have hB : MeasurableSet B := measurableSet_lt measurable_const (by fun_prop)
  set I : Ω → ℝ := B.indicator (fun _ => (1 : ℝ)) with hI
  have hIint : Integrable I := (integrable_const (1 : ℝ)).indicator hB
  set E2 := ∫ ω, m ω ^ 2 with hE2
  have hE2n : 0 ≤ E2 := integral_nonneg fun ω => sq_nonneg _
  have hPB : (volume B).toReal ≤ p := by
    have := ENNReal.toReal_mono ENNReal.ofReal_ne_top hp
    rwa [ENNReal.toReal_ofReal hp0] at this
  have hCS : ∫ ω, m ω ^ 2 * I ω ≤ Real.sqrt (K * p) * E2 := by
    have h1 := integral_mul_indicator_le (f := fun ω => m ω ^ 2) hB hm2
      (by simpa [← pow_mul] using hm4)
    refine h1.trans ?_
    have e4 : ∀ ω, (m ω ^ 2) ^ 2 = m ω ^ 4 := fun ω => by ring
    simp_rw [e4]
    have : (∫ ω, m ω ^ 4) * (volume B).toReal ≤ (K * p) * E2 ^ 2 := by
      have := mul_le_mul h4 hPB ENNReal.toReal_nonneg (by positivity)
      nlinarith [this]
    calc Real.sqrt ((∫ ω, m ω ^ 4) * (volume B).toReal) ≤ Real.sqrt ((K * p) * E2 ^ 2) :=
          Real.sqrt_le_sqrt this
      _ = Real.sqrt (K * p) * E2 := by
          rw [Real.sqrt_mul (by positivity), Real.sqrt_sq hE2n]
  have hmI : Integrable (fun ω => m ω ^ 2 * I ω) := by
    refine hm2.mono (hm2.1.mul hIint.1) (Filter.Eventually.of_forall fun ω => ?_)
    by_cases h : ω ∈ B
    · simp [hI, h]
    · simp [hI, h]; positivity
  have hu : Measurable (fun ω => (m ω / (Real.sqrt (v ω) + e)) ^ 2) := by fun_prop
  -- pointwise bounds
  have hD : ∀ ω, 0 < Real.sqrt (v ω) + e := fun ω => by positivity
  have hInn : ∀ ω, 0 ≤ I ω := fun ω => by by_cases h : ω ∈ B <;> simp [hI, h]
  have hlow : ∀ ω, m ω ^ 2 * (1 - I ω) / (2 * s + e) ^ 2 ≤ (m ω / (Real.sqrt (v ω) + e)) ^ 2 := by
    intro ω
    by_cases h : ω ∈ B
    · have : I ω = 1 := by simp [hI, h]
      rw [this]; simp; positivity
    · have : I ω = 0 := by simp [hI, h]
      rw [this]
      have hG : |v ω - s ^ 2| ≤ 3 / 4 * s ^ 2 := not_lt.1 h
      have := (sqrt_band hs hG).2
      rw [div_pow, mul_one_sub, mul_zero, sub_zero]
      apply div_le_div_of_nonneg_left (sq_nonneg _) (by positivity)
      nlinarith [Real.sqrt_nonneg (v ω)]
  have hup : ∀ ω, (m ω / (Real.sqrt (v ω) + e)) ^ 2 ≤ m ω ^ 2 / (s / 2 + e) ^ 2 + W ^ 2 * I ω ∧
      (m ω / (Real.sqrt (v ω) + e)) ^ 2 ≤ m ω ^ 2 / (s / 2 + e) ^ 2 + m ω ^ 2 / e ^ 2 * I ω := by
    intro ω
    have hnn : 0 ≤ m ω ^ 2 / (s / 2 + e) ^ 2 := by positivity
    by_cases h : ω ∈ B
    · have : I ω = 1 := by simp [hI, h]
      rw [this]
      constructor
      · have := ratio_sq_le_W (hv0 ω) he (hmv ω) (e := e)
        linarith
      · have := ratio_sq_le_e (m := m ω) (v := v ω) he
        linarith
    · have : I ω = 0 := by simp [hI, h]
      rw [this]
      have hG : |v ω - s ^ 2| ≤ 3 / 4 * s ^ 2 := not_lt.1 h
      have := (sqrt_band hs hG).1
      have hle : (m ω / (Real.sqrt (v ω) + e)) ^ 2 ≤ m ω ^ 2 / (s / 2 + e) ^ 2 := by
        rw [div_pow]
        apply div_le_div_of_nonneg_left (sq_nonneg _) (by positivity)
        nlinarith [Real.sqrt_nonneg (v ω)]
      constructor <;> linarith
  have hFint : Integrable (fun ω => (m ω / (Real.sqrt (v ω) + e)) ^ 2) := by
    refine ((hm2.div_const (e ^ 2))).mono hu.aestronglyMeasurable (Filter.Eventually.of_forall fun ω => ?_)
    have h0 := ratio_sq_le_e (m := m ω) (v := v ω) he
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), abs_of_nonneg (by positivity)]
    exact h0
  have hIE : ∫ ω, I ω = (volume B).toReal := by
    rw [hI, integral_indicator hB]; simp [measureReal_def]
  have hmint : ∫ ω, m ω ^ 2 * (1 - I ω) = E2 - ∫ ω, m ω ^ 2 * I ω := by
    simp_rw [mul_one_sub]
    exact integral_sub hm2 hmI
  have hlowint : Integrable (fun ω => m ω ^ 2 * (1 - I ω) / (2 * s + e) ^ 2) := by
    simp_rw [mul_one_sub]
    exact (hm2.sub hmI).div_const _
  have hup1 : Integrable (fun ω => m ω ^ 2 / (s / 2 + e) ^ 2 + W ^ 2 * I ω) :=
    (hm2.div_const _).add (hIint.const_mul _)
  have hup2 : Integrable (fun ω => m ω ^ 2 / (s / 2 + e) ^ 2 + m ω ^ 2 / e ^ 2 * I ω) := by
    refine (hm2.div_const _).add ?_
    have := hmI.div_const (e ^ 2)
    simpa [div_mul_eq_mul_div] using this
  constructor
  · calc (1 - Real.sqrt (K * p)) * E2 / (2 * s + e) ^ 2
        ≤ (E2 - ∫ ω, m ω ^ 2 * I ω) / (2 * s + e) ^ 2 := by
          apply div_le_div_of_nonneg_right _ (by positivity); nlinarith
      _ = ∫ ω, m ω ^ 2 * (1 - I ω) / (2 * s + e) ^ 2 := by
          rw [integral_div, hmint]
      _ ≤ _ := integral_mono hlowint hFint hlow
  · have e1 : ∫ ω, (m ω ^ 2 / (s / 2 + e) ^ 2 + W ^ 2 * I ω) = E2 / (s / 2 + e) ^ 2 + W ^ 2 * (volume B).toReal := by
      rw [integral_add (hm2.div_const _) (hIint.const_mul _), integral_div, integral_const_mul, hIE]
    have e2 : ∫ ω, (m ω ^ 2 / (s / 2 + e) ^ 2 + m ω ^ 2 / e ^ 2 * I ω) =
        E2 / (s / 2 + e) ^ 2 + (∫ ω, m ω ^ 2 * I ω) / e ^ 2 := by
      have : ∀ ω, m ω ^ 2 / e ^ 2 * I ω = m ω ^ 2 * I ω / e ^ 2 := fun ω => by ring
      simp_rw [this]
      rw [integral_add (hm2.div_const _) (hmI.div_const _), integral_div, integral_div]
    have b1 : ∫ ω, (m ω / (Real.sqrt (v ω) + e)) ^ 2 ≤ E2 / (s / 2 + e) ^ 2 + W ^ 2 * p := by
      refine (integral_mono hFint hup1 fun ω => (hup ω).1).trans ?_
      rw [e1]
      have := mul_le_mul_of_nonneg_left hPB (sq_nonneg W)
      linarith
    have b2 : ∫ ω, (m ω / (Real.sqrt (v ω) + e)) ^ 2 ≤
        E2 / (s / 2 + e) ^ 2 + Real.sqrt (K * p) * E2 / e ^ 2 := by
      refine (integral_mono hFint hup2 fun ω => (hup ω).2).trans ?_
      rw [e2]
      have := div_le_div_of_nonneg_right hCS (by positivity : (0 : ℝ) ≤ e ^ 2)
      linarith
    rcases le_total (W ^ 2 * p) (Real.sqrt (K * p) * E2 / e ^ 2) with h | h
    · rw [min_eq_left h]; exact b1
    · rw [min_eq_right h]; exact b2

end TensorEngine
