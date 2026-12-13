import TensorEngine.Proofs.ProgramsModes.WidthConditioning

open Set Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {X : Ω → ℝ}

/-- The bounded-error moment estimate is independent of the width parameter. -/
lemma bounded_moment_le_bad (hm : Measurable X) {B : ℝ} (hB : 0 ≤ B)
    (hbound : ∀ w, |X w| ≤ B) {r ε : ℝ} (hr : 0 ≤ r) (hε : 0 < ε) :
    (∫ w, |X w| ^ r ∂μ) ≤ ε ^ r + B ^ r * μ.real {w | ε ≤ |X w|} := by
  let A := {w | ε ≤ |X w|}
  let Y (w : Ω) := |X w| ^ r
  have hA : MeasurableSet A := measurableSet_le measurable_const hm.abs
  have hY : Measurable Y := by dsimp [Y]; fun_prop
  have hY₀ (w : Ω) : 0 ≤ Y w := Real.rpow_nonneg (abs_nonneg _) _
  have hYr (w : Ω) : Y w ≤ B ^ r := Real.rpow_le_rpow (abs_nonneg _) (hbound w) hr
  have hYi : Integrable Y μ := (integrable_const _).mono' hY.aestronglyMeasurable
    (ae_of_all μ fun w => by rw [Real.norm_eq_abs,abs_of_nonneg (hY₀ w)]; exact hYr w)
  have hM (w : Ω) : Y w ≤ ε ^ r + A.indicator (fun _ => B ^ r) w := by
    by_cases hw : w ∈ A
    · rw [Set.indicator_of_mem hw]
      exact (hYr w).trans (le_add_of_nonneg_left (Real.rpow_nonneg hε.le r))
    · rw [Set.indicator_of_notMem hw,add_zero]
      exact Real.rpow_le_rpow (abs_nonneg _) (le_of_lt (lt_of_not_ge hw)) hr
  calc
    _ ≤ ∫ w, ε ^ r + A.indicator (fun _ => B ^ r) w ∂μ :=
      integral_mono hYi ((integrable_const _).add ((integrable_const _).indicator hA)) hM
    _ = _ := by
      rw [integral_add (integrable_const _) ((integrable_const _).indicator hA),
        integral_const, integral_indicator hA, setIntegral_const]
      simp [A,measureReal_def,mul_comm]

/-- Bounded errors turn the conditional Markov tail integral into a scaled original tail. -/
lemma bounded_condMean_bad_le {m : MeasurableSpace Ω} (hm : m ≤ mΩ)
    (hX : Measurable[mΩ] X) {c B ε : ℝ} (hB : 0 ≤ B) (hbound : ∀ w, |X w - c| ≤ B) (hε : 0 < ε) :
    μ {w | ε ≤ |μ[X | m] w - c|} ≤ ENNReal.ofReal (B / (ε/2)) * μ {w | ε/2 ≤ |X w - c|} := by
  letI : MeasurableSpace Ω := mΩ
  have hXi : Integrable (fun w => X w - c) μ :=
    (integrable_const B).mono' (hX.sub measurable_const).aestronglyMeasurable
      (ae_of_all μ fun w => by simpa only [Real.norm_eq_abs] using hbound w)
  have hXi' : Integrable X μ := by
    simpa only [Pi.add_def,sub_add_cancel] using hXi.add (integrable_const c)
  let A := {w | ε/2 ≤ |X w - c|}
  let C := {w | ε ≤ |μ[X | m] w - c|}
  have h₀ := ProgramsModes.condMean_deviation_mul_le_tail hm hX hXi' c hε
  have hM : (∫ w in A, |X w - c| ∂μ) ≤ B * μ.real A := by
    rw [mul_comm, ← smul_eq_mul, ← setIntegral_const]
    exact integral_mono hXi.abs.integrableOn (integrable_const B).integrableOn hbound
  have hR : μ.real C ≤ (B / (ε/2)) * μ.real A := by
    calc
      _ ≤ (B * μ.real A) / (ε/2) := (le_div_iff₀ (half_pos hε)).2 (h₀.trans hM)
      _ = _ := by rw [div_eq_mul_inv,div_eq_mul_inv]; ring
  apply (ENNReal.toReal_le_toReal (measure_ne_top _ _)
    (ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top _ _))).1
  simpa only [measureReal_def, ENNReal.toReal_mul, ENNReal.toReal_ofReal (div_nonneg hB (half_pos hε).le)] using hR

/-- For a uniformly bounded error, tail convergence yields every real absolute moment. -/
lemma bounded_moments_of_tails {ι : Type*} (f : Filter ι) {Ξ : ι → Type*} [∀ i, MeasurableSpace (Ξ i)]
    (ν : ∀ i, Measure (Ξ i)) [∀ i, IsProbabilityMeasure (ν i)] (Z : ∀ i, Ξ i → ℝ)
    (hZ : ∀ i, Measurable (Z i)) {B : ℝ} (hB : 0 ≤ B) (hb : ∀ i x, |Z i x| ≤ B)
    (ht : ∀ η > (0 : ℝ), Tendsto (fun i => ν i {x | η ≤ |Z i x|}) f (𝓝 0))
    {r : ℝ} (hr : 0 < r) : Tendsto (fun i => ∫ x, |Z i x|^r ∂ν i) f (𝓝 0) := by
  apply tendsto_order.2
  constructor
  · intro b hb'
    exact Filter.Eventually.of_forall fun i => hb'.trans_le (integral_nonneg fun _ =>
      Real.rpow_nonneg (abs_nonneg _) _)
  · intro ε hε
    have hF : Tendsto (fun x : ℝ => x^r) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
      simpa only [Real.zero_rpow hr.ne'] using
        ((Real.continuous_rpow_const hr.le).continuousAt (x := 0)).tendsto.mono_left nhdsWithin_le_nhds
    have hpos : ∀ᶠ a : ℝ in 𝓝[Set.Ioi 0] 0, 0 < a := self_mem_nhdsWithin
    obtain ⟨a,ha,hpow⟩ := (hpos.and ((tendsto_order.1 hF).2 _ (half_pos hε))).exists
    have ha' : (0 : ℝ) < a := ha
    have hpr : Tendsto (fun i => (ν i {x | a ≤ |Z i x|}).toReal) f (𝓝 0) := by
      have he : Tendsto ENNReal.toReal (𝓝 0) (𝓝 (0 : ℝ)) := by
        rw [← ENNReal.toReal_zero]
        exact (ENNReal.continuousAt_toReal ENNReal.zero_ne_top).tendsto
      exact he.comp (ht a ha')
    have hR : Tendsto (fun i => a^r + B^r * (ν i).real {x | a ≤ |Z i x|}) f (𝓝 (a^r)) := by
      simpa only [measureReal_def,mul_zero,add_zero] using
        (tendsto_const_nhds (x := a^r)).add (hpr.const_mul (B^r))
    filter_upwards [(tendsto_order.1 hR).2 ε (hpow.trans (half_lt_self hε))] with i hi
    exact (bounded_moment_le_bad (hZ i) hB (hb i) hr.le ha').trans_lt hi

end TensorEngine.BorelFeedback.VarDim
