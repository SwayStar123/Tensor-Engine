/- Non-vacuity witnesses of `frozen_ratio_rms`: a +-1 space with a varying second moment for the abstract sandwich, and
   iid N(0, 1) innovations at (n, b1, b2) = (200, 0.9, 0.999) for the executed Adam step. -/
import TensorEngine.Proofs.FrozenRatioRms.Assembly
import TensorEngine.Proofs.GaussIid

open MeasureTheory ProbabilityTheory

namespace TensorEngine

lemma sgn_sq (b : Bool) : sgn b ^ 2 = 1 := by
  rw [← sq_abs, sgn_abs, one_pow]

lemma sandwich_witness :
    ∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (m v : Ω → ℝ)
      (s e W p K : ℝ), Measurable m ∧ Measurable v ∧ Integrable (fun ω => m ω ^ 2) ∧
      Integrable (fun ω => m ω ^ 4) ∧ 0 < s ∧ 0 < e ∧ 0 ≤ p ∧ 0 ≤ K ∧ (∀ ω, 0 ≤ v ω) ∧
      (∀ ω, m ω ^ 2 ≤ W ^ 2 * v ω) ∧ volume {ω | 3 / 4 * s ^ 2 < |v ω - s ^ 2|} ≤ ENNReal.ofReal p ∧
      ∫ ω, m ω ^ 4 ≤ K * (∫ ω, m ω ^ 2) ^ 2 ∧ K * p < 1 ∧ 0 < ∫ ω, m ω ^ 2 ∧ ∃ ω ω', v ω ≠ v ω' := by
  have : IsProbabilityMeasure (volume : Measure (Bool × Bool)) :=
    inferInstanceAs (IsProbabilityMeasure (signLaw.prod signLaw))
  have h4 : ∀ b : Bool, sgn b ^ 4 = 1 := fun b => by
    rw [show 4 = 2 * 2 from rfl, pow_mul, sgn_sq, one_pow]
  have hv : ∀ b : Bool, |sgn b / 4| = 1 / 4 := fun b => by
    rw [abs_div, sgn_abs]
    norm_num
  have hsq : ∫ ω : Bool × Bool, sgn ω.1 ^ 2 = 1 := by simp [sgn_sq]
  refine ⟨Bool × Bool, inferInstance, inferInstance, fun ω => sgn ω.1, fun ω => 1 + sgn ω.2 / 4, 1, 1, 2, 1 / 4, 1,
    measurable_of_finite _, measurable_of_finite _, ?_, ?_, one_pos, one_pos, by norm_num, zero_le_one, fun ω => ?_,
    fun ω => ?_, ?_, ?_, by norm_num, by rw [hsq]; exact one_pos, (true, true), (true, false), ?_⟩
  · simp only [sgn_sq]
    exact integrable_const _
  · simp only [h4]
    exact integrable_const _
  · have := abs_le.1 (sgn_abs ω.2).le
    simp only
    linarith [this.1]
  · have := abs_le.1 (sgn_abs ω.2).le
    simp only [sgn_sq]
    linarith [this.1]
  · have e : {ω : Bool × Bool | 3 / 4 * (1 : ℝ) ^ 2 < |1 + sgn ω.2 / 4 - 1 ^ 2|} = ∅ := by
      refine Set.eq_empty_iff_forall_notMem.2 fun ω hω => ?_
      have hω' : 3 / 4 * (1 : ℝ) ^ 2 < |1 + sgn ω.2 / 4 - 1 ^ 2| := hω
      rw [show 1 + sgn ω.2 / 4 - 1 ^ 2 = sgn ω.2 / 4 by ring, hv] at hω'
      norm_num at hω'
    rw [e]
    simp
  · simp only [h4, sgn_sq]
    simp
  · simp [sgn]
    norm_num

lemma gaussian_witness :
    ∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (ξ : Fin 200 → Ω → ℝ)
      (b1 b2 e r σ : ℝ) (g : Ω → ℕ → ℝ),
      (∀ k, Measurable (ξ k)) ∧ iIndepFun ξ ∧ (∀ k, HasLaw (ξ k) (gaussianReal 0 1) volume) ∧
      0 ≤ b1 ∧ b1 ^ 2 < b2 ∧ b2 < 1 ∧ 0 < e ∧ 0 < r ^ 2 + σ ^ 2 ∧ 0 < σ ∧
      2 * max (1 / (200 : ℝ)) (1 - b2) ≤ 3 / 128 ∧ (∀ ω (k : Fin 200), g ω (k + 1) = r + σ * ξ k ω) ∧
      0 < ∫ ω, (∑ k : Fin 200, Ops.emaWeights b1 200 k * (r + σ * ξ k ω)) ^ 2 ∧
      Integrable (fun ω => Ops.adamUpdate b1 b2 e (g ω) 200 ^ 2) ∧
      0 < ∫ ω, Ops.adamUpdate b1 b2 e (g ω) 200 ^ 2 := by
  let g : GOm 200 → ℕ → ℝ := fun ω j => 1 + 1 * gxi 200 (j - 1) ω
  have hg : ∀ ω (k : Fin 200), g ω (k + 1) = 1 + 1 * gxi 200 k ω := fun ω k => by simp [g]
  have hc : 2 * max (1 / (200 : ℝ)) (1 - 999 / 1000) ≤ 3 / 128 := by
    rw [max_eq_left (by norm_num)]
    norm_num
  have hs : 0 < (1 : ℝ) ^ 2 + 1 ^ 2 := by norm_num
  obtain ⟨hlo, -⟩ := frozen_ratio_rms (n := 200) (by norm_num) (fun k => gxi 200 k) (fun k => gxi_measurable _ _)
    (gxi_iIndep 200) (gxi_law 200) (9 / 10) (999 / 1000) 1 1 1 (by norm_num) (by norm_num) (by norm_num) one_pos hs hc g hg
  have hpos : 0 < ∫ ω, Ops.adamUpdate (9 / 10) (999 / 1000) 1 (g ω) 200 ^ 2 :=
    lt_of_lt_of_le (by positivity) hlo
  have ha1 : ∑ k : Fin 200, Ops.emaWeights (9 / 10) 200 k = 1 := Ops.sum_emaWeights (by norm_num) (by norm_num) (by norm_num)
  have hm := (gaussian_first_moment (fun k : Fin 200 => gxi 200 k) (gxi_iIndep 200) (gxi_law 200)
    (Ops.emaWeights (9 / 10) 200) ha1 1 1).2.2.1
  refine ⟨GOm 200, inferInstance, inferInstance, fun k => gxi 200 k, 9 / 10, 999 / 1000, 1, 1, 1, g,
    fun k => gxi_measurable _ _, gxi_iIndep 200, gxi_law 200, by norm_num, by norm_num, by norm_num, one_pos, hs,
    one_pos, hc, hg, ?_, Integrable.of_integral_ne_zero hpos.ne', hpos⟩
  rw [hm]
  positivity

end TensorEngine
