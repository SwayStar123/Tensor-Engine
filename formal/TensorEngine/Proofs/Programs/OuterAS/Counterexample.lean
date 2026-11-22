import Mathlib.Analysis.PSeries
import Mathlib.MeasureTheory.Constructions.UnitInterval
import TensorEngine.Proofs.Programs.OuterAS.Copy
import TensorEngine.Proofs.Programs.OuterRate.Complete
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterAS

abbrev CopySpace := unitInterval × (∀ n : ℕ, PrimitiveDraw 1 0 n)

/-- One shared uniform coordinate, independent of the Gaussian arrays. -/
def copyLaw : Measure CopySpace :=
  (volume : Measure unitInterval).prod (Measure.infinitePi fun n => primitiveLaw 1 0 n)

instance : IsProbabilityMeasure copyLaw := by
  unfold copyLaw
  infer_instance

private def cutoff (n : ℕ) : unitInterval := ⟨1 / ((n : ℝ) + 1), by
  constructor
  · positivity
  · exact (div_le_one (by positivity)).2 (by linarith [Nat.cast_nonneg (α := ℝ) n])⟩

private def copyEvent (n : ℕ) : Set CopySpace := Prod.fst ⁻¹' Set.Ioc 0 (cutoff n)

private theorem measurable_copyEvent (n : ℕ) : MeasurableSet (copyEvent n) :=
  measurable_fst measurableSet_Ioc

open Classical in
def copyParam (n : ℕ) (ω : CopySpace) : Fin 1 → ℝ := fun _ => if ω ∈ copyEvent n then 1 else 0

abbrev copyAvg (n : ℕ) (ω : CopySpace) : ℝ :=
  (copyProgram 1 0 (0 : Fin 1)).avg (K := 1) copyTest (copyParam n ω) (ω.2 n)

private theorem copyAvg_eq (n : ℕ) (hn : 1 ≤ n) (ω : CopySpace) : copyAvg n ω = copyParam n ω 0 :=
  (copy_values 1 0 0 (copyParam n ω)).1 n hn (ω.2 n)

private lemma copyParam_eventually_zero (ω : CopySpace) : ∀ᶠ n in atTop, copyParam n ω = 0 := by
  have hav : ∀ᶠ n in atTop, ω ∉ copyEvent n := by
    by_cases h : 0 < (ω.1 : ℝ)
    · filter_upwards [tendsto_one_div_add_atTop_nhds_zero_nat.eventually (gt_mem_nhds h)] with n hn
      exact fun hmem => (not_le_of_gt hn) hmem.2
    · exact Eventually.of_forall fun _ hmem => h hmem.1
  filter_upwards [hav] with n hn
  funext i
  simp only [copyParam, if_neg hn, Pi.zero_apply]

theorem copyParam_tendsto (ω : CopySpace) : Tendsto (fun n => copyParam n ω) atTop (𝓝 0) :=
  tendsto_const_nhds.congr' ((copyParam_eventually_zero ω).mono fun _ hn => hn.symm)

private theorem copyEvent_mass (n : ℕ) : copyLaw (copyEvent n) = ENNReal.ofReal (1 / ((n : ℝ) + 1)) := by
  have hfst : MeasurePreserving (Prod.fst : CopySpace → unitInterval) copyLaw volume := measurePreserving_fst
  rw [copyEvent, hfst.measure_preimage measurableSet_Ioc.nullMeasurableSet, unitInterval.volume_Ioc]
  simp [cutoff]

theorem copy_deviation (n : ℕ) (hn : 1 ≤ n) :
    copyLaw {ω | (1 / 2 : ℝ) ≤ |copyAvg n ω - (copyProgram 1 0 (0 : Fin 1)).encoded.ketAvg
      (K := 1) copyTest 0|} = ENNReal.ofReal (1 / ((n : ℝ) + 1)) := by
  rw [← copyEvent_mass, (copy_values 1 0 (0 : Fin 1) 0).2]
  congr 1
  ext ω
  change ((1 / 2 : ℝ) ≤ |copyAvg n ω - 0|) ↔ ω ∈ copyEvent n
  rw [copyAvg_eq n hn, copyParam]
  by_cases h : ω ∈ copyEvent n
  · rw [if_pos h]
    norm_num [h]
  · rw [if_neg h]
    norm_num [h]

/-- Independent one-width draws make both values recur almost surely (P73 Prop. 2.2). -/
theorem nexort_copy_product_diverges :
    ∀ᵐ ω ∂(Measure.infinitePi fun _ : ℕ => copyLaw), ¬ ∃ c : ℝ,
      Tendsto (fun n => copyAvg n (ω n)) atTop (𝓝 c) := by
  have hones : ∑' n, copyLaw (copyEvent n) = ∞ := by
    by_contra h
    have hh : Summable (fun n : ℕ => 1 / ((n : ℝ) + 1)) :=
      (ENNReal.summable_toReal h).congr fun n => by rw [copyEvent_mass, ENNReal.toReal_ofReal (by positivity)]
    apply Real.not_summable_one_div_natCast
    apply (summable_nat_add_iff (f := fun n : ℕ => 1 / (n : ℝ)) 1).1
    simpa only [Nat.cast_add, Nat.cast_one] using hh
  have hzeros : ∑' n, copyLaw (copyEvent n)ᶜ = ∞ := by
    by_contra h
    have hz := (ENNReal.summable_toReal h).tendsto_atTop_zero
    have hlim : Tendsto (fun n => copyLaw.real (copyEvent n)ᶜ) atTop (𝓝 1) := by
      have heq (n : ℕ) : copyLaw.real (copyEvent n)ᶜ = 1 - 1 / ((n : ℝ) + 1) := by
        rw [probReal_compl_eq_one_sub (measurable_copyEvent n), measureReal_def, copyEvent_mass,
          ENNReal.toReal_ofReal (by positivity)]
      simp_rw [heq]
      simpa only [sub_zero] using
        (tendsto_const_nhds (x := (1 : ℝ))).sub tendsto_one_div_add_atTop_nhds_zero_nat
    exact zero_ne_one (tendsto_nhds_unique hz hlim)
  filter_upwards [ProgramsAS.ae_frequently_product (μ := fun _ => copyLaw) measurable_copyEvent hones,
    ProgramsAS.ae_frequently_product (μ := fun _ => copyLaw) (fun n => (measurable_copyEvent n).compl) hzeros]
    with ω hone hzero
  rintro ⟨c, hc⟩
  have h1 : ∃ᶠ n in atTop, copyAvg n (ω n) = 1 :=
    (hone.and_eventually (eventually_ge_atTop 1)).mono fun n ⟨hin, hn⟩ => by
      rw [copyAvg_eq n hn, copyParam, if_pos hin]
  have h0 : ∃ᶠ n in atTop, copyAvg n (ω n) = 0 :=
    (hzero.and_eventually (eventually_ge_atTop 1)).mono fun n ⟨hout, hn⟩ => by
      rw [copyAvg_eq n hn, copyParam, if_neg hout]
  exact zero_ne_one ((tendsto_nhds_unique_of_frequently_eq hc tendsto_const_nhds h0).symm.trans
    (tendsto_nhds_unique_of_frequently_eq hc tendsto_const_nhds h1))

/-- P73 Prop. 2.1 refutes complete convergence under a.s. initial scalars [TP4b:1219-1239]. -/
theorem nexort_as_init_not_complete :
    Limits.PseudoLipschitz copyTest 1 0 ∧
    (∀ n, MeasurePreserving (fun ω : CopySpace => ω.2 n) copyLaw (primitiveLaw 1 0 n)) ∧
    (∀ᵐ ω ∂copyLaw, Tendsto (fun n => copyParam n ω) atTop (𝓝 0)) ∧
    OuterRate.ASRootRate copyLaw (fun n ω => ‖copyParam n ω‖) ∧
    (∀ᵐ ω ∂copyLaw, Tendsto (fun n => copyAvg n ω) atTop
      (𝓝 ((copyProgram 1 0 (0 : Fin 1)).encoded.ketAvg (K := 1) copyTest 0))) ∧
    (∀ n, 1 ≤ n → copyLaw {ω | (1 / 2 : ℝ) ≤ |copyAvg n ω -
      (copyProgram 1 0 (0 : Fin 1)).encoded.ketAvg (K := 1) copyTest 0|} =
        ENNReal.ofReal (1 / ((n : ℝ) + 1))) ∧
    ¬ Rate.CvI Rate.SummableRate (fun _ => copyLaw) copyAvg
      ((copyProgram 1 0 (0 : Fin 1)).encoded.ketAvg (K := 1) copyTest 0) := by
  refine ⟨Outer.pl_coord (Fin.natAdd 1 (0 : Fin 1)),
    fun n => (measurePreserving_eval_infinitePi (fun k => primitiveLaw 1 0 k) n).comp
    measurePreserving_snd, Eventually.of_forall copyParam_tendsto, ?_, ?_, copy_deviation, ?_⟩
  · refine Eventually.of_forall fun ω ε _ => tendsto_const_nhds.congr' ?_
    filter_upwards [copyParam_eventually_zero ω] with n hn
    rw [hn, norm_zero, mul_zero]
  · refine Eventually.of_forall fun ω => ?_
    rw [(copy_values 1 0 (0 : Fin 1) 0).2]
    apply tendsto_const_nhds.congr'
    filter_upwards [copyParam_eventually_zero ω, eventually_ge_atTop 1] with n hθ hn
    rw [copyAvg_eq n hn, hθ]
  · intro h
    have hlim := ProgramsAS.ae_tendsto_of_summable h (Measure.infinitePi fun _ : ℕ => copyLaw)
      (fun n ω => ω n) (fun n => measurable_pi_apply n) (Measure.infinitePi_map_eval fun _ : ℕ => copyLaw)
    obtain ⟨ω, hω, hdiv⟩ := (hlim.and nexort_copy_product_diverges).exists
    exact hdiv ⟨_, hω⟩

end TensorEngine.Programs.OuterAS
