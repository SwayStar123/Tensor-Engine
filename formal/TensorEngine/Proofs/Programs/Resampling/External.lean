/- Transfer of row averages to tests that depend on a possibly correlated external parameter. -/
import TensorEngine.Proofs.Programs.Rate.Envelope
import TensorEngine.Proofs.Programs.Resampling.ExternalOsc
import TensorEngine.Proofs.TPCor.RMT.Moments

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {order : ℕ}

open Rate NonSmooth

/-- A.s. convergence to a constant on the given space. -/
abbrev ConvergesAS {Ω A : Type*} [MeasurableSpace Ω] [TopologicalSpace A]
    (P : Measure Ω) (X : ℕ → Ω → A) (c : A) : Prop :=
  TPCor.RMT.ASLimit P X c

/-- Norm deviations whose probability tails belong to the rate ideal. -/
def ParamCvI {Ω A : Type*} [MeasurableSpace Ω] [NormedAddCommGroup A]
    (I : (ℕ → ℝ≥0∞) → Prop) (P : Measure Ω) (X : ℕ → Ω → A) (c : A) : Prop :=
  ∀ ε > 0, I (fun n => P {ω | ε ≤ ‖X n ω - c‖})

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {l k : ℕ} {I : (ℕ → ℝ≥0∞) → Prop}

variable (d : TestData Ω k l)

/-- Transfer via a countable family of envelopes, for either a rate ideal or pathwise convergence. -/
lemma transfer_test_envelopes (hI : RateIdeal I order)
    (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (hF : Measurable (f d.center) ∧ RegAt (f d.center) d.limit)
    (hE : ∀ η > 0, ∃ r > 0, ∃ U : (Fin k → ℝ) → ℝ, Measurable U ∧ RegAt U d.limit ∧
      (∫ ξ, U (d.limit ξ) ∂(stdPi k)) < η ∧
      ∀ θ u, ‖θ - d.center‖ < r → |f θ u - f d.center u| ≤ U u) :
    ((∀ h, Measurable h → RegAt h d.limit → CvI I (fun _ => P) (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ParamCvI I P d.Θ d.center → CvI I (fun _ => P) (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) ∧
    ((∀ h, Measurable h → RegAt h d.limit → ConvergesAS P (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ConvergesAS P d.Θ d.center → ConvergesAS P (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) := by
  constructor
  · intro hbase hθ ε hε
    have ht : 0 < ε / 3 := by positivity
    obtain ⟨r, hr, U, hm, hu, hd, hU⟩ := hE _ ht
    refine hI.mono (fun n => ?_) (hI.add (hθ _ (half_pos hr))
      (hI.add (hbase U hm hu _ ht) (hbase _ hF.1 hF.2 _ ht)))
    exact (measure_mono (envelope_bad_subset (F := f) (θ₀ := d.center)
      (fun θ u h => hU θ u (h.trans_lt (half_lt_self hr))) hd.le (d.rows n) (d.Θ n))).trans
      ((measure_union_le _ _).trans (add_le_add le_rfl (measure_union_le _ _)))
  · intro hbase hθ
    have hEv (j : ℕ) : ∀ᵐ ω ∂P, ∀ᶠ n in atTop,
        |d.readExt f n ω - (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))| < 1 / ((j : ℝ)+1) := by
      let ε : ℝ := 1 / ((j : ℝ)+1)
      have ht : 0 < ε / 3 := by
        unfold ε
        positivity
      obtain ⟨r, hr, U, hm, hu, hd, hU⟩ := hE _ ht
      filter_upwards [hθ, hbase _ hF.1 hF.2, hbase U hm hu] with ω hθ' hf hU'
      filter_upwards [Metric.tendsto_nhds.1 hθ' _ (half_pos hr), Metric.tendsto_nhds.1 hf _ ht,
        Metric.tendsto_nhds.1 hU' _ ht] with n hn hfn hUn
      rw [dist_eq_norm] at hn
      rw [Real.dist_eq] at hfn hUn
      refine lt_of_not_ge fun h => ?_
      exact (envelope_bad_subset (F := f) (θ₀ := d.center)
        (fun θ u h => hU θ u (h.trans_lt (half_lt_self hr))) hd.le (d.rows n) (d.Θ n)
        (c := ∫ ξ, f d.center (d.limit ξ) ∂(stdPi k)) (a := ω) h).elim
        hn.not_ge (fun hb => hb.elim hUn.not_ge hfn.not_ge)
    filter_upwards [ae_all_iff.2 hEv] with ω hω
    apply Metric.tendsto_nhds.2
    intro ε hε
    obtain ⟨k, hk⟩ := exists_nat_one_div_lt hε
    filter_upwards [hω k] with n hn
    simpa only [Real.dist_eq] using hn.trans hk

lemma ext_envelopes (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (hMom : ∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi k))
    (hf : (ParamControl f d.center ∧ Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∨
      LocalRegAt f d.center d.limit) :
    (Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∧
    (∀ η > 0, ∃ r > 0, ∃ U : (Fin k → ℝ) → ℝ, Measurable U ∧ RegAt U d.limit ∧
      (∫ ξ, U (d.limit ξ) ∂(stdPi k)) < η ∧
      ∀ θ u, ‖θ - d.center‖ < r → |f θ u - f d.center u| ≤ U u) := by
  rcases hf with ⟨⟨g, C, q, hg0, hg, hC, hdom⟩, hF⟩ | hF
  · refine ⟨hF, fun η hη => ?_⟩
    let B := ∫ ξ, (1 + ‖d.limit ξ‖)^q ∂(stdPi k)
    have hB : 0 ≤ B := integral_nonneg fun _ => by positivity
    let α := η / (C * B + 1)
    have hα : 0 < α := div_pos hη (by positivity)
    have hgsmall : ∀ᶠ θ in 𝓝 d.center, |g θ| < α :=
      hg.abs.eventually_lt continuousAt_const (by simpa only [hg0, abs_zero] using hα)
    obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff.1 (hdom.and hgsmall)
    let U (u : Fin k → ℝ) := α * C * (1 + ‖u‖)^q
    have hU : Continuous U := continuous_const.mul ((continuous_const.add continuous_norm).pow q)
    refine ⟨r, hr, U, hU.measurable, ⟨⟨α * C, q, by positivity, fun u => ?_⟩,
      ae_of_all _ fun _ => hU.continuousAt⟩, ?_, ?_⟩
    · exact le_of_eq (abs_of_nonneg (by unfold U; positivity))
    · change (∫ ξ, (α*C) * (1 + ‖d.limit ξ‖)^q ∂(stdPi k)) < η
      rw [integral_const_mul]
      change α * C * B < η
      have hmul : α * (C * B + 1) = η := div_mul_cancel₀ _ (by positivity)
      linarith [show α * C * B = α * (C * B + 1) - α by ring]
    · intro θ u hθ
      have ⟨hb, hsmall⟩ := hball (show dist θ d.center < r by rwa [dist_eq_norm])
      exact (hb u).trans (by
        unfold U
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_right ((le_abs_self _).trans hsmall.le) (by positivity))
  · obtain ⟨δ, hδ, C, q, hC, hb⟩ := hF.growth
    have hcenter : Measurable (f d.center) ∧ RegAt (f d.center) d.limit := by
      refine ⟨hF.measurable.comp (measurable_const.prodMk measurable_id),
        ⟨C, q, hC, fun u => hb d.center u (by simpa only [sub_self, norm_zero] using hδ.le)⟩, ?_⟩
      have hc : Continuous fun u : Fin k → ℝ => (d.center, u) :=
        continuous_const.prodMk continuous_id
      filter_upwards [hF.continuous] with ξ hξ
      exact hξ.comp (x := d.limit ξ) hc.continuousAt
    obtain ⟨hU, hT⟩ := cubeOsc_spec d hF hδ ⟨C, q, hC, hb⟩ hMom
    refine ⟨hcenter, fun η hη => ?_⟩
    have hnear : ∀ᶠ r in 𝓝[>] (0 : ℝ), r < δ/3 :=
      nhdsWithin_le_nhds (Iio_mem_nhds (by positivity : 0 < δ/3))
    have hpositive : ∀ᶠ r in 𝓝[>] (0 : ℝ), 0 < r := self_mem_nhdsWithin
    have hsmall := hT.eventually (Iio_mem_nhds hη)
    obtain ⟨r, ⟨hr, hrl⟩, hrs⟩ := ((hpositive.and hnear).and hsmall).exists
    obtain ⟨hc, hPB, hdom⟩ := hU r hr hrl.le
    exact ⟨r, hr, _, hPB.1, ⟨hPB.2, ae_of_all _ fun _ => hc.continuousAt⟩, hrs, hdom⟩

/-- Transfer to external-parameter tests given integrable polynomial bounds on the limiting rows. -/
theorem external_test_transfer (hI : RateIdeal I order) (f : (Fin l → ℝ) → (Fin k → ℝ) → ℝ)
    (hMom : ∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi k))
    (hf : (ParamControl f d.center ∧ Measurable (f d.center) ∧ RegAt (f d.center) d.limit) ∨
      LocalRegAt f d.center d.limit) :
    ((∀ h, Measurable h → RegAt h d.limit → CvI I (fun _ => P) (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ParamCvI I P d.Θ d.center → CvI I (fun _ => P) (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) ∧
    ((∀ h, Measurable h → RegAt h d.limit → ConvergesAS P (d.read h)
        (∫ ξ, h (d.limit ξ) ∂(stdPi k))) →
      ConvergesAS P d.Θ d.center → ConvergesAS P (d.readExt f)
        (∫ ξ, f d.center (d.limit ξ) ∂(stdPi k))) :=
  let h := ext_envelopes d f hMom hf
  transfer_test_envelopes d hI f h.1 h.2

#print axioms external_test_transfer

end TensorEngine.Programs.GenX.ParamControlled
