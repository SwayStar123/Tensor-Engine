/- Conditioning on the operator-norm event and the in-probability reading. Everything here is about an abstract
   probability space and an event E:
   * the conditional measure on E is a probability measure when P(E) > 0 (`cond_isProb`), and for a measurable E the
     expectation under it is the truncated expectation divided by P(E) (`integral_cond_eq`): the bounds proved for the
     truncated network (E[ms] of a change that vanishes off E) are P(E) times the conditional expectation given E;
   * `cond_integral_le`: the conditional expectation is at most B/(1 - δ) when the truncated expectation is at most
     B and P(E^c) <= δ < 1;
   * `measure_ge_le_of_trunc` (Markov): a quantity that agrees with a nonnegative integrable g on E, whose
     expectation is at most B > 0, exceeds t B with probability at most 1/t + P(E^c), so the bounds hold with
     probability at least 1 - 1/t - P(E^c) on the unconditioned space (P(E^c) -> 0 exponentially for the Gaussian
     operator-norm event, `measure_gaussEv_compl`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

variable {α : Type*} [MeasureSpace α]

/-- The conditional measure on an event of positive probability is a probability measure. -/
theorem cond_isProb [IsProbabilityMeasure (volume : Measure α)] (E : Set α) (h : volume E ≠ 0) :
    IsProbabilityMeasure (volume[|E] : Measure α) :=
  cond_isProbabilityMeasure h

/-- Under the conditional measure on a measurable E, the expectation of f is the expectation of 1_E f over P(E). -/
theorem integral_cond_eq [IsProbabilityMeasure (volume : Measure α)] (E : Set α) (hE : MeasurableSet E)
    (f : α → ℝ) :
    ∫ ω, f ω ∂(volume[|E] : Measure α) = ((volume E).toReal)⁻¹ * ∫ ω, E.indicator f ω := by
  rw [ProbabilityTheory.cond, integral_smul_measure, ← integral_indicator hE, ENNReal.toReal_inv, smul_eq_mul]

/-- A nonnegative f with truncated expectation at most B has conditional expectation at most B / P(E). -/
theorem cond_integral_le [IsProbabilityMeasure (volume : Measure α)] (E : Set α) (hE : MeasurableSet E)
    (f : α → ℝ) (hf : ∀ ω, 0 ≤ f ω) (B δ : ℝ) (hB : ∫ ω, E.indicator f ω ≤ B)
    (hδ : δ < 1) (hEc : volume.real Eᶜ ≤ δ) :
    ∫ ω, f ω ∂(volume[|E] : Measure α) ≤ B / (1 - δ) := by
  rw [integral_cond_eq E hE f]
  have hPE : (volume E).toReal = 1 - volume.real Eᶜ := by
    have := prob_compl_eq_one_sub (μ := (volume : Measure α)) hE
    rw [measureReal_def, this, ENNReal.toReal_sub_of_le prob_le_one ENNReal.one_ne_top]
    simp
  have hpos : 0 < (volume E).toReal := by rw [hPE]; linarith
  have h1 : 0 < 1 - δ := by linarith
  have hge : 1 - δ ≤ (volume E).toReal := by rw [hPE]; linarith
  have h0 : 0 ≤ ∫ ω, E.indicator f ω := integral_nonneg fun ω => Set.indicator_nonneg (fun a _ => hf a) ω
  calc ((volume E).toReal)⁻¹ * ∫ ω, E.indicator f ω
      ≤ (1 - δ)⁻¹ * ∫ ω, E.indicator f ω :=
        mul_le_mul_of_nonneg_right (inv_anti₀ h1 hge) h0
    _ ≤ (1 - δ)⁻¹ * B := mul_le_mul_of_nonneg_left hB (inv_nonneg.2 h1.le)
    _ = B / (1 - δ) := by ring

/-- Markov, with truncation: f agrees with g on E, g >= 0 integrable with expectation at most B > 0; then
    P(f >= t B) <= 1/t + P(E^c). -/
theorem measure_ge_le_of_trunc [IsProbabilityMeasure (volume : Measure α)] (f g : α → ℝ) (E : Set α)
    (hfg : ∀ ω ∈ E, f ω = g ω) (hg0 : ∀ ω, 0 ≤ g ω) (hgi : Integrable g) (B t : ℝ) (hB0 : 0 < B) (ht : 0 < t)
    (hB : ∫ ω, g ω ≤ B) : volume.real {ω | t * B ≤ f ω} ≤ 1 / t + volume.real Eᶜ := by
  have hsub : {ω | t * B ≤ f ω} ⊆ {ω | t * B ≤ g ω} ∪ Eᶜ := by
    intro ω hω
    by_cases h : ω ∈ E
    · left; simpa [hfg ω h] using hω
    · right; exact h
  have hmk := mul_meas_ge_le_integral_of_nonneg (μ := (volume : Measure α)) (ae_of_all _ hg0) hgi (t * B)
  have hM : volume.real {ω | t * B ≤ g ω} ≤ 1 / t := by
    have htB : 0 < t * B := mul_pos ht hB0
    rw [one_div]
    have : volume.real {ω | t * B ≤ g ω} * t ≤ 1 := by
      by_contra hcon
      push Not at hcon
      nlinarith
    calc volume.real {ω | t * B ≤ g ω} = volume.real {ω | t * B ≤ g ω} * t * t⁻¹ := by field_simp
      _ ≤ 1 * t⁻¹ := mul_le_mul_of_nonneg_right this (inv_nonneg.2 ht.le)
      _ = t⁻¹ := one_mul _
  calc volume.real {ω | t * B ≤ f ω} ≤ volume.real ({ω | t * B ≤ g ω} ∪ Eᶜ) :=
        measureReal_mono hsub
    _ ≤ volume.real {ω | t * B ≤ g ω} + volume.real Eᶜ := measureReal_union_le _ _
    _ ≤ 1 / t + volume.real Eᶜ := by linarith

end TensorEngine.Rules.Trained
