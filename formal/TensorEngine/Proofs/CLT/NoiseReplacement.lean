/- A fresh empirical fluctuation is insensitive to a random parameter converging in probability,
   provided its single-sample discrepancy tends to zero in L². -/
import TensorEngine.Proofs.CLT.Iid
import TensorEngine.Proofs.Blocks.RandStream

open MeasureTheory ProbabilityTheory Filter Topology
noncomputable section
namespace TensorEngine.CLT
open Programs Limits

/-- Chebyshev for a centered empirical fluctuation, with no width factor after CLT scaling. -/
lemma fluctuation_tail (ν : Measure ℝ) [IsProbabilityMeasure ν] {f : ℝ → ℝ}
    (hf : MemLp f 2 ν) (n : ℕ) {ε : ℝ} (hε : 0 < ε) :
    (Measure.pi (fun _ : Fin n => ν)) {z | ε ≤ |fluctuation ν f n z|} ≤
      ENNReal.ofReal (Var[f; ν] / ε ^ 2) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp only [fluctuation, Nat.cast_zero, Real.sqrt_zero, inv_zero, zero_mul]
    simp [not_le.mpr hε]
  let P := Measure.pi (fun _ : Fin n => ν)
  let A : (Fin n → ℝ) → ℝ := fun z => (∑ i, f (z i)) / n
  obtain ⟨hA, hm, hv⟩ := pi_avg ν hf hn
  have hfl : fluctuation ν f n = fun z => Real.sqrt n * (A z - ∫ x, f x ∂ν) := by
    funext z
    exact fluctuation_eq_sqrt_mean ν f n z
  have hmem : MemLp (fluctuation ν f n) 2 P := by
    rw [hfl]
    exact (hA.sub (memLp_const _)).const_mul _
  have hmean : ∫ z, fluctuation ν f n z ∂P = 0 := by
    rw [hfl, integral_const_mul, integral_sub (hA.integrable one_le_two) (integrable_const _)]
    rw [hm]
    simp
  have hvar : Var[fluctuation ν f n; P] = Var[f; ν] := by
    rw [hfl, variance_const_mul, variance_sub_const hA.aestronglyMeasurable,
      Real.sq_sqrt (Nat.cast_nonneg n), hv]
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    field_simp
  have ht := meas_ge_le_variance_div_sq hmem hε
  simpa only [hmean, hvar, sub_zero] using ht

/-- Fresh-sample empirical noise can be evaluated at the limiting parameter. Centering at each
    parameter is essential: the parameter fluctuation is treated separately. -/
theorem centered_noise_replacement {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
    (ν : Measure ℝ) [IsProbabilityMeasure ν]
    (X : ∀ n, Ω n → ℝ) (hX : ∀ n, Measurable (X n)) (q : ℝ) (hXq : CvP μ X q)
    (F : ℝ → ℝ → ℝ) (hF : Continuous (fun p : ℝ × ℝ => F p.1 p.2))
    (h2 : ∀ v, MemLp (F v) 2 ν)
    (hmean : Continuous (fun v => ∫ z, F v z ∂ν))
    (hL2 : Continuous (fun v => ∫ z, (F v z - F q z) ^ 2 ∂ν)) :
    CvP (fun n => (μ n).prod (Measure.pi (fun _ : Fin n => ν)))
      (fun n p => fluctuation ν (fun z => F (X n p.1) z - F q z) n p.2) 0 := by
  let V : ℝ → ℝ := fun v => ∫ z, (F v z - F q z) ^ 2 ∂ν
  have hV0 : ∀ v, 0 ≤ V v := fun v => integral_nonneg fun z => sq_nonneg _
  have hVq : V q = 0 := by simp [V]
  have hDmean : ∀ v, (∫ z, (F v z - F q z) ∂ν) =
      (∫ z, F v z ∂ν) - ∫ z, F q z ∂ν := fun v =>
    integral_sub ((h2 v).integrable one_le_two) ((h2 q).integrable one_le_two)
  have hmeas : ∀ n, Measurable (fun p : Ω n × (Fin n → ℝ) =>
      fluctuation ν (fun z => F (X n p.1) z - F q z) n p.2) := by
    intro n
    simp only [fluctuation, hDmean]
    refine Measurable.const_mul (Measurable.sub ?_ ?_) _
    · refine Finset.measurable_sum _ fun i _ => ?_
      exact (hF.measurable.comp ((hX n |>.comp measurable_fst).prodMk
        ((measurable_pi_apply i).comp measurable_snd))).sub
          (hF.measurable.comp (measurable_const.prodMk ((measurable_pi_apply i).comp measurable_snd)))
    · exact ((hmean.measurable.comp ((hX n).comp measurable_fst)).sub_const _).const_mul _
  intro ε hε
  let b : ℝ → ℝ := fun v => min 1 (V v / ε ^ 2)
  have hb0 : ∀ v, 0 ≤ b v := fun v => le_min zero_le_one (div_nonneg (hV0 v) (sq_nonneg _))
  have hb1 : ∀ v, b v ≤ 1 := fun v => min_le_left _ _
  have hbc : Continuous b := continuous_const.min (hL2.div_const _)
  have hbq : b q = 0 := by simp [b, hVq]
  have hc := hXq.comp b hbc.continuousAt
  rw [hbq] at hc
  have hi : Tendsto (fun n => ∫ ω, b (X n ω) ∂μ n) atTop (𝓝 0) :=
    Blocks.integral_tendsto_of_cvp μ _ (fun n => hbc.measurable.comp (hX n)) zero_le_one
      (fun n ω => by
        change |b (X n ω)| ≤ 1
        rw [abs_of_nonneg (hb0 _)]
        exact hb1 _) hc
  have hi' : Tendsto (fun n => ∫⁻ ω, ENNReal.ofReal (b (X n ω)) ∂μ n) atTop (𝓝 0) := by
    have ht := ENNReal.tendsto_ofReal hi
    simp only [ENNReal.ofReal_zero] at ht
    refine ht.congr' (Eventually.of_forall fun n => ?_)
    exact ofReal_integral_eq_lintegral_ofReal
      (Integrable.of_bound (hbc.measurable.comp (hX n)).aestronglyMeasurable 1
        (Eventually.of_forall fun ω => by
          rw [Real.norm_eq_abs, abs_of_nonneg (hb0 _)]
          exact hb1 _))
      (Eventually.of_forall fun ω => hb0 _)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hi'
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => ?_)
  simp only [sub_zero]
  rw [Measure.prod_apply (measurableSet_le measurable_const (hmeas n).abs)]
  refine lintegral_mono fun ω => ?_
  have htail := fluctuation_tail ν ((h2 (X n ω)).sub (h2 q)) n hε
  have hvar : Var[fun z => F (X n ω) z - F q z; ν] ≤ V (X n ω) :=
    variance_le_expectation_sq ((h2 (X n ω)).sub (h2 q)).aestronglyMeasurable
  have ht := htail.trans (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right hvar (sq_nonneg _)))
  have hp : (Measure.pi (fun _ : Fin n => ν))
      {z | ε ≤ |fluctuation ν (fun z => F (X n ω) z - F q z) n z|} ≤ 1 := prob_le_one
  change (Measure.pi (fun _ : Fin n => ν))
    {z | ε ≤ |fluctuation ν (fun z => F (X n ω) z - F q z) n z|} ≤ ENNReal.ofReal (b (X n ω))
  simpa only [b, ENNReal.ofReal_min, ENNReal.ofReal_one] using le_min hp ht

#print axioms centered_noise_replacement
end TensorEngine.CLT
