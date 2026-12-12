import Mathlib.MeasureTheory.Integral.DominatedConvergence
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.RankFree.TransferDefs
import TensorEngine.Proofs.Programs.Rate.CvI

open Filter Finset MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

private def gaussExpProfile (v : ℝ) : ℝ :=
  ∫ z, Real.exp (-v * z ^ 2) ∂gaussianReal 0 1

private lemma gaussExpProfile_tendsto : Tendsto gaussExpProfile atTop (𝓝 0) := by
  have ht : Tendsto gaussExpProfile atTop
      (𝓝 (∫ _z : ℝ, (0 : ℝ) ∂gaussianReal 0 1)) := by
    unfold gaussExpProfile
    apply tendsto_integral_filter_of_dominated_convergence (fun _ => 1)
      (.of_forall (fun v => (by fun_prop :
        Measurable (fun z : ℝ => Real.exp (-v * z ^ 2))).aestronglyMeasurable))
      ((eventually_ge_atTop (0 : ℝ)).mono fun v hv => .of_forall fun z => by
        rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
        exact Real.exp_le_one_iff.mpr (mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr hv) (sq_nonneg _)))
      (integrable_const 1)
    have hno : ∀ᵐ z : ℝ ∂gaussianReal 0 1, z ≠ 0 := by
      let : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
      exact (gaussianReal 0 1).ae_ne 0
    filter_upwards [hno] with z hz
    have hv : Tendsto (fun v : ℝ => v * z ^ 2) atTop atTop :=
      tendsto_id.atTop_mul_const (sq_pos_of_ne_zero hz)
    exact Real.tendsto_exp_atBot.comp (by
      simpa only [Function.comp_def, neg_mul] using tendsto_neg_atTop_atBot.comp hv)
  simpa using ht

private lemma integral_gaussExpProfile {v : ℝ} (hv : 0 ≤ v) :
    ∫ z, Real.exp (-z ^ 2) ∂gaussianReal 0 v.toNNReal = gaussExpProfile v := by
  have hm : (gaussianReal 0 1).map (fun z => √v * z) = gaussianReal 0 v.toNNReal := by
    rw [gaussianReal_map_const_mul, mul_zero, mul_one]
    congr 1
    ext
    simp [Real.sq_sqrt hv, Real.coe_toNNReal _ hv]
  rw [← hm, integral_map (by fun_prop : Measurable fun z : ℝ => √v * z).aemeasurable (by fun_prop)]
  simp only [gaussExpProfile, mul_pow, Real.sq_sqrt hv, neg_mul]

def expReadout {n : ℕ} (v : Row n) : ℝ :=
  avg fun i => Real.exp (-(v i) ^ 2)

private lemma expReadout_nonneg {n : ℕ} (v : Row n) : 0 ≤ expReadout v := by
  unfold expReadout avg
  positivity

private lemma expReadout_le_one {n : ℕ} (v : Row n) : expReadout v ≤ 1 := by
  by_cases hn : n = 0
  · subst n
    simp [expReadout, avg]
  · have hn' : 0 < (n : ℝ) := by exact_mod_cast Nat.pos_of_ne_zero hn
    unfold expReadout avg
    apply (div_le_iff₀ hn').2
    simpa using (Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
      Real.exp_le_one_iff.mpr (neg_nonpos.mpr (sq_nonneg (v i)))))

private lemma fresh_expReadout_expectation {n : ℕ} (hn : 0 < n) (x : Row n) :
    (∫ W, expReadout (Ops.linear (1 / √(n : ℝ)) W x) ∂Limits.weightLaw n n) =
      gaussExpProfile (Stab.ms x) := by
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hv : (1 / √(n : ℝ)) ^ 2 * (∑ i, x i ^ 2) = Stab.ms x := by
    rw [Stab.ms, div_pow, Real.sq_sqrt hn'.le]
    ring
  have hlin : Measurable (fun W : Fin n → Row n => Ops.linear (1 / √(n : ℝ)) W x) := by
    refine measurable_pi_iff.2 fun i => ?_
    simp only [Ops.linear_apply]
    exact (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _).mul_const _
  have hread : Measurable (expReadout (n := n)) := by
    unfold expReadout avg
    fun_prop
  rw [← integral_map hlin.aemeasurable hread.aestronglyMeasurable, Limits.map_linear_gaussian, hv]
  let ν := gaussianReal 0 (Stab.ms x).toNNReal
  change (∫ v : Row n, expReadout v ∂(Measure.pi fun _ : Fin n => ν)) = _
  have hI (i : Fin n) :
      Integrable (fun v : Row n => Real.exp (-(v i) ^ 2)) (Measure.pi fun _ : Fin n => ν) := by
    refine (integrable_const 1).mono'
      (by fun_prop : Measurable (fun v : Row n => Real.exp (-(v i) ^ 2))).aestronglyMeasurable
      (.of_forall fun v => ?_)
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
    exact Real.exp_le_one_iff.mpr (neg_nonpos.mpr (sq_nonneg _))
  unfold expReadout avg
  rw [integral_div, integral_finsetSum _ (fun i _ => hI i)]
  have he (i : Fin n) : (∫ v : Row n, Real.exp (-(v i) ^ 2) ∂(Measure.pi fun _ : Fin n => ν)) =
      gaussExpProfile (Stab.ms x) := by
    let f (z : ℝ) := Real.exp (-z ^ 2)
    have hf : Measurable f := by unfold f; fun_prop
    have hmp := measurePreserving_eval (μ := fun _ : Fin n => ν) i
    change (∫ v : Row n, f (v i) ∂(Measure.pi fun _ : Fin n => ν)) = _
    rw [← integral_map hmp.aemeasurable hf.aestronglyMeasurable, hmp.map_eq]
    exact integral_gaussExpProfile (Stab.ms_nonneg _)
  simp only [he, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

set_option maxHeartbeats 1000000 in
/-- A fresh multiplication with diverging input mean square annihilates the bounded test. -/
lemma fresh_expReadout_cv {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
    (x : ∀ n, Ω n → Row n) (hx : ∀ n, Measurable (x n))
    (hdiv : ∀ B : ℝ, Rate.ProbRate fun n => μ n {ω | Stab.ms (x n ω) ≤ B}) :
    Rate.CvI Rate.ProbRate (fun n => (μ n).prod (Limits.weightLaw n n))
      (fun n p => expReadout (Ops.linear (1 / √(n : ℝ)) p.2 (x n p.1))) 0 := by
  intro ε hε
  apply tendsto_order.2
  refine ⟨fun δ hδ => (not_lt_of_ge bot_le hδ).elim, fun δ hδ => ?_⟩
  obtain ⟨e, he, heδ⟩ := ENNReal.lt_iff_exists_nnreal_btwn.1 hδ
  let η : ℝ := (e : ℝ) / 2
  have hη : 0 < η := half_pos (NNReal.coe_pos.mpr (ENNReal.coe_pos.1 he))
  have hηδ : ENNReal.ofReal η + ENNReal.ofReal η < δ := by
    rw [← ENNReal.ofReal_add hη.le hη.le, show η + η = (e : ℝ) by dsimp [η]; ring, ENNReal.ofReal_coe_nnreal]
    exact heδ
  obtain ⟨B, hB⟩ := eventually_atTop.1
    (gaussExpProfile_tendsto.eventually (Iio_mem_nhds (mul_pos hε hη)))
  filter_upwards [eventually_ge_atTop (1 : ℕ), (hdiv B).eventually (Iio_mem_nhds (ENNReal.ofReal_pos.2 hη))]
    with n hn hsmall
  let Y (ω : Ω n) (W : Fin n → Row n) := expReadout (Ops.linear (1 / √(n : ℝ)) W (x n ω))
  have hmY : Measurable (fun p : Ω n × (Fin n → Row n) => Y p.1 p.2) := by
    unfold Y expReadout avg
    simp only [Ops.linear_apply]
    fun_prop
  let A : Set (Ω n × (Fin n → Row n)) := {p | ε ≤ Y p.1 p.2}
  have hAm : MeasurableSet A := measurableSet_le measurable_const hmY
  have heq : {p : Ω n × (Fin n → Row n) | ε ≤ |Y p.1 p.2 - 0|} = A := by
    ext p
    have hnY : 0 ≤ Y p.1 p.2 := expReadout_nonneg _
    simp only [A, Set.mem_setOf_eq, sub_zero, abs_of_nonneg hnY]
  rw [heq, Measure.prod_apply hAm]
  let Bbad : Set (Ω n) := {ω | Stab.ms (x n ω) ≤ B}
  have hBm : MeasurableSet Bbad := by
    apply measurableSet_le _ measurable_const
    unfold Stab.ms
    fun_prop
  have hbound (ω : Ω n) :
      Limits.weightLaw n n (Prod.mk ω ⁻¹' A) ≤ ENNReal.ofReal η + Bbad.indicator (fun _ => (1 : ℝ≥0∞)) ω := by
    by_cases hω : ω ∈ Bbad
    · rw [Set.indicator_of_mem hω]
      exact prob_le_one.trans le_add_self
    · rw [Set.indicator_of_notMem hω, add_zero]
      have hprod : Measurable (Prod.mk ω : (Fin n → Row n) → Ω n × (Fin n → Row n)) :=
        measurable_const.prodMk measurable_id
      have hYω : Measurable (Y ω) := by
        change Measurable ((fun p : Ω n × (Fin n → Row n) => Y p.1 p.2) ∘ Prod.mk ω)
        exact hmY.comp hprod
      have hInt : Integrable (Y ω) (Limits.weightLaw n n) :=
        (integrable_const 1).mono' hYω.aestronglyMeasurable (.of_forall fun W => by
          have hy : 0 ≤ Y ω W := expReadout_nonneg _
          rw [Real.norm_eq_abs, abs_of_nonneg hy]
          exact expReadout_le_one _)
      have hprop := mul_meas_ge_le_integral_of_nonneg (.of_forall fun (W : Fin n → Row n) => expReadout_nonneg
        (Ops.linear (1 / √(n : ℝ)) W (x n ω))) hInt ε
      change ε * (Limits.weightLaw n n).real (Prod.mk ω ⁻¹' A) ≤
        ∫ W, expReadout (Ops.linear (1 / √(n : ℝ)) W (x n ω)) ∂Limits.weightLaw n n at hprop
      rw [fresh_expReadout_expectation hn] at hprop
      change ¬ Stab.ms (x n ω) ≤ B at hω
      have ht : gaussExpProfile (Stab.ms (x n ω)) < ε * η := hB _ (le_of_lt (lt_of_not_ge hω))
      have hr : (Limits.weightLaw n n).real (Prod.mk ω ⁻¹' A) ≤ η :=
        (le_of_mul_le_mul_left (hprop.trans ht.le) hε)
      rcases (measure_ne_top (Limits.weightLaw n n) (Prod.mk ω ⁻¹' A)) with htop
      have hReal := ENNReal.ofReal_le_ofReal hr
      rw [Measure.real, ENNReal.ofReal_toReal htop] at hReal
      exact hReal
  refine (lintegral_mono hbound).trans_lt ?_
  rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one,
    lintegral_indicator hBm, lintegral_const, Measure.restrict_apply_univ, one_mul]
  exact (add_le_add_right hsmall.le _).trans_lt hηδ

end TensorEngine.Programs.RankFree
