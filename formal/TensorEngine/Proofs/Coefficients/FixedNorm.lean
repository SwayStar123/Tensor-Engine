/- Lemma behind the fixed-dimension norm certificates (`tensor_engine/claims/coefficient_certificates.py`: `_forward`, norm over
   fixed dims, e.g. qk-norm over head_dim):
   * `fixed_norm_output_lower`: for coordinates x_0, ..., x_{d-1} of which the first is N(0, v) (the others arbitrary),
     E[ms / (ms + ε)] >= (1 - δ) (1 - sqrt(2 d ε (1 - δ) / (δ π v))) for every 0 < δ < 1, ms = (1/d) sum x_i^2 the mean
     square over the d fixed coordinates (the mean square of the normalised output is g² ms / (ms + ε), `rms_norm_output`).
     Proof: ms/(ms + ε) >= 1 - δ once ms > t = ε (1 - δ) / δ; ms <= t forces x_0^2 <= d t, a Gaussian interval of length
     2 sqrt(d t) and density at most 1 / sqrt(2 π v). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import TensorEngine.OpsReal

open MeasureTheory ProbabilityTheory Set

namespace TensorEngine.Coefficients

/-- A centred Gaussian puts mass at most `2 a / sqrt(2 π v)` on `[-a, a]` (its density is at most `1 / sqrt(2 π v)`). -/
lemma gaussianReal_Icc_le (v : NNReal) (hv : v ≠ 0) (a : ℝ) (ha : 0 ≤ a) :
    (gaussianReal 0 v).real (Icc (-a) a) ≤ 2 * a / Real.sqrt (2 * Real.pi * v) := by
  have hpos : 0 < Real.sqrt (2 * Real.pi * v) := by
    have : (0 : ℝ) < v := by exact_mod_cast pos_iff_ne_zero.2 hv
    positivity
  rw [measureReal_def, gaussianReal_apply_eq_integral _ hv, ENNReal.toReal_ofReal]
  · calc ∫ x in Icc (-a) a, gaussianPDFReal 0 v x
        ≤ ∫ _ in Icc (-a) a, (Real.sqrt (2 * Real.pi * v))⁻¹ := by
          refine setIntegral_mono_on ((integrable_gaussianPDFReal 0 v).integrableOn) (integrableOn_const (hs := measure_Icc_lt_top.ne)) measurableSet_Icc ?_
          intro x _
          rw [gaussianPDFReal_def]
          have : Real.exp (-(x - 0) ^ 2 / (2 * v)) ≤ 1 := by
            rw [Real.exp_le_one_iff]
            have : (0 : ℝ) ≤ v := v.2
            have h2 : 0 ≤ (x - 0) ^ 2 / (2 * v) := by positivity
            have h3 : -(x - 0) ^ 2 / (2 * v) = -((x - 0) ^ 2 / (2 * v)) := by ring
            rw [h3]; linarith
          calc (Real.sqrt (2 * Real.pi * v))⁻¹ * Real.exp (-(x - 0) ^ 2 / (2 * v))
              ≤ (Real.sqrt (2 * Real.pi * v))⁻¹ * 1 :=
                mul_le_mul_of_nonneg_left this (inv_nonneg.2 hpos.le)
            _ = _ := mul_one _
      _ = 2 * a / Real.sqrt (2 * Real.pi * v) := by
          rw [setIntegral_const, Real.volume_real_Icc_of_le (by linarith)]
          simp only [smul_eq_mul]
          field_simp
          ring
  · exact integral_nonneg (fun x => gaussianPDFReal_nonneg 0 v x)

variable {Ω : Type*} {mΩ : MeasurableSpace Ω} {P : Measure Ω}

/-- The mean square of the normalised output of a fixed-dimension norm (`rms_norm_output`: g² ms / (ms + ε)) has expectation
at least `(1 - δ) (1 - sqrt(2 d (ε (1 - δ) / δ) / (π v)))` when one coordinate is N(0, v). -/
theorem fixed_norm_output_lower [IsProbabilityMeasure P] (d : ℕ) (hd : 0 < d) (v ε δ : ℝ) (hv : 0 < v) (hε : 0 ≤ ε)
    (hδ0 : 0 < δ) (hδ1 : δ < 1) (x : Fin d → Ω → ℝ) (hx : ∀ i, Measurable (x i))
    (h0 : P.map (x ⟨0, hd⟩) = gaussianReal 0 v.toNNReal) :
    (1 - δ) * (1 - Real.sqrt (2 * d * (ε * (1 - δ) / δ) / (Real.pi * v))) ≤
      ∫ ω, Ops.meanSquare d (fun i => x i ω) / (Ops.meanSquare d (fun i => x i ω) + ε) ∂P := by
  set ms : Ω → ℝ := fun ω => Ops.meanSquare d (fun i => x i ω) with hms
  set t : ℝ := ε * (1 - δ) / δ with ht
  have ht0 : 0 ≤ t := by
    have : 0 ≤ 1 - δ := by linarith
    positivity
  have hdpos : (0 : ℝ) < d := by exact_mod_cast hd
  have hmsm : Measurable ms := by
    have : ms = fun ω => (∑ j, x j ω ^ 2) / d := by
      funext ω; simp only [hms]; exact Ops.meanSquare_eq d _
    rw [this]
    exact (Finset.measurable_sum _ (fun j _ => (hx j).pow_const 2)).div_const _
  have hms0 : ∀ ω, 0 ≤ ms ω := fun ω => Ops.meanSquare_nonneg d _
  let E : Set Ω := {ω | t < ms ω}
  have hE : MeasurableSet E := measurableSet_lt measurable_const hmsm
  have hpt : ∀ ω, (E.indicator (fun _ => (1 - δ)) ω) ≤ ms ω / (ms ω + ε) := by
    intro ω
    by_cases hω : ω ∈ E
    · rw [indicator_of_mem hω]
      have h1 : t < ms ω := hω
      have hpos : 0 < ms ω + ε := by linarith
      rw [le_div_iff₀ hpos]
      have : ε * (1 - δ) < δ * ms ω := by
        have := (div_lt_iff₀ hδ0).1 (by simpa [ht] using h1 : ε * (1 - δ) / δ < ms ω)
        linarith
      nlinarith
    · rw [indicator_of_notMem hω]
      exact div_nonneg (hms0 ω) (by linarith [hms0 ω])
  have hint : Integrable (fun ω => ms ω / (ms ω + ε)) P := by
    refine Integrable.mono' (integrable_const (1 : ℝ)) ?_ ?_
    · exact (hmsm.div (hmsm.add_const ε)).aestronglyMeasurable
    · refine Filter.Eventually.of_forall fun ω => ?_
      rw [Real.norm_eq_abs, abs_of_nonneg (div_nonneg (hms0 ω) (by linarith [hms0 ω]))]
      rcases eq_or_lt_of_le (add_nonneg (hms0 ω) hε) with h | h
      · rw [← h, div_zero]; norm_num
      · rw [div_le_one h]; linarith
  have hmass : (1 - δ) * (1 - Real.sqrt (2 * d * t / (Real.pi * v))) ≤ (1 - δ) * P.real E := by
    have hδ' : 0 ≤ 1 - δ := by linarith
    refine mul_le_mul_of_nonneg_left ?_ hδ'
    -- P.real Eᶜ ≤ P.real {x_0 ∈ [-a, a]} = gaussian mass
    set a : ℝ := Real.sqrt (d * t) with ha
    have hsub : Eᶜ ⊆ (x ⟨0, hd⟩) ⁻¹' (Icc (-a) a) := by
      intro ω hω
      have hle : ms ω ≤ t := not_lt.1 hω
      have h1 : x ⟨0, hd⟩ ω ^ 2 ≤ d * ms ω := by
        have : ms ω = (∑ j, x j ω ^ 2) / d := Ops.meanSquare_eq d _
        rw [this, mul_div_cancel₀ _ hdpos.ne']
        exact Finset.single_le_sum (f := fun j => x j ω ^ 2) (fun j _ => sq_nonneg _) (Finset.mem_univ _)
      have h2 : x ⟨0, hd⟩ ω ^ 2 ≤ a ^ 2 := by
        rw [ha, Real.sq_sqrt (by positivity)]
        nlinarith
      have := abs_le_of_sq_le_sq' h2 (Real.sqrt_nonneg _)
      exact ⟨this.1, this.2⟩
    have hcompl : P.real Eᶜ ≤ 2 * a / Real.sqrt (2 * Real.pi * v) := by
      calc P.real Eᶜ ≤ P.real ((x ⟨0, hd⟩) ⁻¹' (Icc (-a) a)) :=
            measureReal_mono hsub (measure_ne_top _ _)
        _ = (P.map (x ⟨0, hd⟩)).real (Icc (-a) a) := by
            rw [measureReal_def, measureReal_def, Measure.map_apply (hx _) measurableSet_Icc]
        _ ≤ _ := by
            rw [h0]
            have := gaussianReal_Icc_le v.toNNReal (Real.toNNReal_pos.2 hv).ne' a (Real.sqrt_nonneg _)
            simpa [Real.coe_toNNReal v hv.le] using this
    have hP : P.real E = 1 - P.real Eᶜ := by
      rw [measureReal_compl hE]; simp
    have hrw : 2 * a / Real.sqrt (2 * Real.pi * v) = Real.sqrt (2 * d * t / (Real.pi * v)) := by
      have h : (2 * a / Real.sqrt (2 * Real.pi * v)) ^ 2 = 2 * d * t / (Real.pi * v) := by
        rw [div_pow, mul_pow, ha, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
        field_simp
      rw [← h, Real.sqrt_sq (by positivity)]
    rw [hP]
    linarith [hrw ▸ hcompl]
  calc (1 - δ) * (1 - Real.sqrt (2 * d * (ε * (1 - δ) / δ) / (Real.pi * v)))
      ≤ (1 - δ) * P.real E := hmass
    _ = ∫ ω, E.indicator (fun _ => (1 - δ)) ω ∂P := by
        rw [integral_indicator_const _ hE, smul_eq_mul, mul_comm]
    _ ≤ _ := integral_mono ((integrable_const _).indicator hE) hint hpt

end TensorEngine.Coefficients
