import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.Programs.Measurable.GaussShift

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable Real Set

private lemma half (t : ℝ) :
    (gaussianReal 0 1).real (Ici t) = (gaussianReal 0 1).real (Iic (-t)) := by
  have he := ActLower.gaussianReal_symm 1
  conv_lhs => rw [← he, map_measureReal_apply (by fun_prop) measurableSet_Ici]
  congr 1
  ext
  simp

private lemma tailShift {t : ℝ} (ht : 0 ≤ t) :
    (gaussianReal 0 1).real (Ici t) ≤ exp (-t^2/2) * (gaussianReal 0 1).real (Ici 0) := by
  have he : (gaussianReal t 1).real (Ici t) = (gaussianReal 0 1).real (Ici 0) := by
    have e := gaussianReal_map_const_add (μ := 0) (v := 1) t
    rw [zero_add] at e
    rw [← e, map_measureReal_apply (by fun_prop) measurableSet_Ici]
    congr 1
    ext
    simp
  have mass (b : ℝ) :
      (gaussianReal b 1).real (Ici t) = ∫ y in Ici t, gaussianPDFReal b 1 y := by
    rw [← integral_indicator_one measurableSet_Ici, integral_gaussianReal_eq_integral_smul one_ne_zero,
      ← integral_indicator measurableSet_Ici]
    refine integral_congr_ae (ae_of_all _ fun y => ?_)
    by_cases h : y ∈ Ici t <;> simp [h]
  rw [← he, mass, mass, ← integral_const_mul]
  apply setIntegral_mono_on (integrable_gaussianPDFReal _ _).integrableOn
    ((integrable_gaussianPDFReal _ _).const_mul _).integrableOn measurableSet_Ici
  intro y hy
  change t ≤ y at hy
  simp only [gaussianPDFReal_def, NNReal.coe_one, mul_one, sub_zero]
  rw [mul_left_comm, ← exp_add]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  rw [exp_le_exp]
  nlinarith

/-- Two-sided Gaussian tail without a factor two. -/
lemma absTail {t : ℝ} (ht : 0 ≤ t) :
    (gaussianReal 0 1).real {x | t ≤ |x|} ≤ exp (-t^2/2) := by
  have he : {x : ℝ | t ≤ |x|} = Ici t ∪ Iic (-t) := by
    ext x
    simp [le_abs, le_neg]
  have : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
  have h := half 0
  rw [neg_zero, ← measureReal_congr Iio_ae_eq_Iic, ← compl_Ici,
    measureReal_compl measurableSet_Ici, probReal_univ] at h
  rw [he]
  apply (measureReal_union_le ..).trans
  rw [← half]
  nlinarith [tailShift ht, congrArg (exp (-t^2/2) * ·) h]

/-- Success set on standardized rows: the first gate is a window and all subsequent gates are tails. -/
def gate (first : Bool) (b s : ℝ) : Set ℝ :=
  if first then {x | |b + s*x| ≤ 1} else {x | 1 ≤ |b + s*x|}

lemma gateMeas (first : Bool) (b s : ℝ) : MeasurableSet (gate first b s) := by
  unfold gate
  split
  · exact measurableSet_le (by fun_prop) measurable_const
  exact measurableSet_le measurable_const (by fun_prop)

lemma gatePos (first : Bool) (b : ℝ) {s : ℝ} (hs : 0 < s) :
    0 < (gaussianReal 0 1).real (gate first b s) := by
  have h : (gaussianReal 0 1).map (fun x => b + s*x) = gaussianReal b (s^2).toNNReal :=
    map_affine_gaussianReal b s
  let A := if first then {y : ℝ | |y| ≤ 1} else {y : ℝ | 1 ≤ |y|}
  have he : gate first b s = (fun x => b + s*x) ⁻¹' A := by cases first <;> rfl
  have ha : MeasurableSet A := by simpa [gate, A] using gateMeas first 0 1
  rw [he, ← map_measureReal_apply (by fun_prop) ha, h]
  apply ENNReal.toReal_pos _ (measure_ne_top _ _)
  intro hz
  have h0 := gaussianReal_absolutelyContinuous' b (v := (s^2).toNNReal) (by simp [hs.ne']) hz
  cases first
  · apply (show volume (Ioi (1:ℝ)) ≠ 0 by simp)
    exact measure_mono_null (fun x hx => le_trans (le_of_lt (mem_Ioi.mp hx)) (le_abs_self x)) h0
  · apply (show volume (Ioo (-1:ℝ) 1) ≠ 0 by norm_num)
    exact measure_mono_null (fun x hx => abs_le.mpr ⟨hx.1.le, hx.2.le⟩) h0

private lemma gateBound {A : Set ℝ} {a s Q : ℝ} (ha : 0 < a) (hs : |s| ≤ √Q) (hQ : 0 < Q)
    (h : ∀ x ∈ A, a ≤ |s*x|) :
    (gaussianReal 0 1).real A ≤ exp (-a^2 / (2*Q)) := by
  have he : -(a / √Q)^2 / 2 = -a^2 / (2*Q) := by
    rw [div_pow, sq_sqrt hQ.le]
    ring
  rw [← he]
  refine (measureReal_mono ?_).trans (absTail (div_nonneg ha.le (sqrt_nonneg Q)))
  intro x hx
  rw [mem_ofPred, div_le_iff₀ (sqrt_pos.mpr hQ), mul_comm]
  exact (h x hx).trans (by
    rw [abs_mul]
    gcongr)

lemma windowBound {M d s Q : ℝ} (hM : 2 < M) (hd : |d-M| ≤ 1) (hs : |s| ≤ √Q) (hQ : 0 < Q) :
    (gaussianReal 0 1).real (gate true d s) ≤ exp (-(M-2)^2 / (2*Q)) := by
  apply gateBound (by linarith : 0 < M-2) hs hQ
  intro x hx
  change |d + s*x| ≤ 1 at hx
  linarith [(abs_le.mp hx).2, (abs_le.mp hd).1, neg_le_abs (s*x)]

lemma tailBound {s Q : ℝ} (hs : |s| ≤ √Q) (hQ : 0 < Q) :
    (gaussianReal 0 1).real (gate false 0 s) ≤ exp (-1 / (2*Q)) := by
  simpa using gateBound (A := gate false 0 s) one_pos hs hQ (by simp [gate])

end TensorEngine.BorelFeedback.VarDim.Tower
