/- Fresh Gaussian readouts: concentration of the executed feature second moment implies a Gaussian
   distributional limit. The coefficients may be arbitrary dependent random features. -/
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import TensorEngine.Proofs.Blocks.RandStream

open MeasureTheory ProbabilityTheory Filter Topology Matrix

noncomputable section

namespace TensorEngine.CLT

open Programs Limits

/-- The CLT-normalized fresh readout of a feature vector. -/
def readout {n : ℕ} (h v : Fin n → ℝ) : ℝ :=
  (∑ i, v i * h i) / Real.sqrt n

lemma measurable_readout {Ω : Type*} [MeasurableSpace Ω] {n : ℕ}
    {h : Ω → Fin n → ℝ} (hh : Measurable h) :
    Measurable (fun p : Ω × (Fin n → ℝ) => readout (h p.1) p.2) := by
  unfold readout
  exact (Finset.measurable_sum _ fun i _ =>
    ((measurable_pi_apply i).comp measurable_snd).mul
      ((measurable_pi_apply i).comp (hh.comp measurable_fst))).div_const _

/-- At every finite width, the conditional readout variance is the empirical feature second moment. -/
theorem readout_law {n : ℕ} (h : Fin n → ℝ) :
    (stdPi n).map (readout h) = gaussianReal 0 ((∑ i, h i ^ 2) / n).toNNReal := by
  have hv : (Real.sqrt n)⁻¹ ^ 2 * ∑ i, h i ^ 2 = (∑ i, h i ^ 2) / n := by
    rw [inv_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
    exact (div_eq_inv_mul _ _).symm
  change (stdPi n).map (fun w => (∑ i, w i * h i) / Real.sqrt n) = _
  simpa only [stdPi, div_eq_mul_inv, hv] using
    map_row_gaussian (Real.sqrt n)⁻¹ h

lemma abs_gaussAvg_le {H : ℝ → ℝ} {B : ℝ} (hB : ∀ x, |H x| ≤ B) (q : NNReal) :
    |gaussAvg H q| ≤ B := by
  have h := norm_integral_le_of_norm_le_const (μ := gaussianReal 0 q) (f := H)
    (Eventually.of_forall fun x => by simpa only [Real.norm_eq_abs] using hB x)
  simpa only [gaussAvg, Real.norm_eq_abs, probReal_univ, mul_one] using h

/-- Fresh Gaussian weights can be integrated out before averaging the feature randomness. -/
theorem integral_readout {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {n : ℕ} (h : Ω → Fin n → ℝ) (hh : Measurable h)
    (H : ℝ → ℝ) (hH : Continuous H) {B : ℝ} (hB : ∀ x, |H x| ≤ B) :
    ∫ p, H (readout (h p.1) p.2) ∂(μ.prod (stdPi n)) =
      ∫ ω, gaussAvg H ((∑ i, h ω i ^ 2) / n).toNNReal ∂μ := by
  have hi : Integrable (fun p : Ω × (Fin n → ℝ) => H (readout (h p.1) p.2))
      (μ.prod (stdPi n)) :=
    Integrable.of_bound (hH.measurable.comp (measurable_readout hh)).aestronglyMeasurable B
      (Eventually.of_forall fun p => by simpa only [Real.norm_eq_abs] using hB _)
  rw [integral_prod _ hi]
  apply integral_congr_ae
  exact Eventually.of_forall fun ω => by
    change (∫ v, H (readout (h ω) v) ∂stdPi n) =
      ∫ z, H z ∂gaussianReal 0 ((∑ i, h ω i ^ 2) / n).toNNReal
    rw [← readout_law (h ω), integral_map]
    · exact (show Measurable (readout (h ω)) from by
        unfold readout
        fun_prop).aemeasurable
    · exact hH.aestronglyMeasurable

/-- A random feature second moment converging to q yields the N(0,q) law for an independent Gaussian
    readout. No independence between feature coordinates and no positive-variance assumption. -/
theorem gaussian_readout_clt {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
    (h : ∀ n, Ω n → Fin n → ℝ) (hh : ∀ n, Measurable (h n)) (q : NNReal)
    (hvar : CvP μ (fun n ω => (∑ i, h n ω i ^ 2) / n) q) :
    TendstoInDistribution (fun n (p : Ω n × (Fin n → ℝ)) => readout (h n p.1) p.2)
      atTop (fun z : ℝ => z) (fun n => (μ n).prod (stdPi n)) (gaussianReal 0 q) := by
  apply (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
    (fun n => (measurable_readout (hh n)).aemeasurable) measurable_id.aemeasurable).2
  intro H
  have hB : ∀ x, |H x| ≤ ‖H‖ := fun x => by
    simpa only [Real.norm_eq_abs] using H.norm_coe_le_norm x
  have hcont : Continuous (fun v : ℝ => gaussAvg H v.toNNReal) :=
    (continuous_gaussAvg H.continuous (C := ‖H‖) (p := 0)
      (fun x => (hB x).trans (by
        simp only [pow_zero]
        nlinarith [norm_nonneg H]))).comp
      continuous_real_toNNReal
  have hc := hvar.comp (fun v : ℝ => gaussAvg H v.toNNReal) hcont.continuousAt
  simp only [Real.toNNReal_coe] at hc
  have ht := Blocks.integral_tendsto_of_cvp μ
    (fun n ω => gaussAvg H ((∑ i, h n ω i ^ 2) / n).toNNReal)
    (fun n => hcont.measurable.comp ((Finset.measurable_sum _ fun i _ =>
      ((measurable_pi_apply i).comp (hh n)).pow_const 2).div_const _))
    (norm_nonneg H) (fun n ω => abs_gaussAvg_le hB _) hc
  refine ht.congr' (Eventually.of_forall fun n => ?_)
  exact (integral_readout (μ n) (h n) (hh n) H H.continuous hB).symm

#print axioms readout_law
#print axioms gaussian_readout_clt

end TensorEngine.CLT
