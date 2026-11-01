/- The RMS of a standard Gaussian vector and conditional Chebyshev for ⟨a, Z⟩. -/
import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Soundness.Defs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP stdPi stdG)

/-- `Z²` is square integrable for `Z ~ N(0, 1)`. -/
lemma memLp_sq_gauss : MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 1) := by
  rw [memLp_two_iff_integrable_sq (by fun_prop)]
  have := (memLp_id_gaussianReal (μ := 0) (v := 1) 4).integrable_norm_pow (by norm_num)
  refine this.congr (Eventually.of_forall fun x => ?_)
  simp only [id, Real.norm_eq_abs]
  rw [← pow_mul, show 2 * 2 = 4 by norm_num, pow_abs, abs_of_nonneg (by positivity)]

/-- `E Z² = 1` for `Z ~ N(0, 1)`. -/
lemma integral_sq_gauss : ∫ x, x ^ 2 ∂(gaussianReal 0 1) = 1 := by simpa using ActLower.integral_sq_gauss 1

lemma cvP_rms_gauss : CvP (fun n => stdG (Fin n)) (fun _ g => rms g) 1 := by
  have h := (CvP.pi_mean (gaussianReal 0 1) memLp_sq_gauss).sqrt
  rw [integral_sq_gauss, Real.sqrt_one] at h
  exact h

/-! ### Gaussian dot products -/

section Dot

variable {n : ℕ}

private lemma map_dot (c : Fin n → ℝ) :
    (stdG (Fin n)).map (fun z => ∑ j, c j * z j) = gaussianReal 0 (∑ j, c j ^ 2).toNNReal := by
  have h := Programs.Stab.map_sum_gaussian c
  unfold stdG
  simpa only [mul_comm] using h

private lemma dot_zero {c : Fin n → ℝ} (h : ∑ j, c j ^ 2 = 0) (z : Fin n → ℝ) : ∑ j, c j * z j = 0 := by
  have := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (c j)).1 h
  exact Finset.sum_eq_zero fun j hj => by simp [pow_eq_zero_iff (two_ne_zero) |>.1 (this j hj)]

private lemma measurableSet_dot {Ω' : Type*} [MeasurableSpace Ω'] (a : Ω' → Fin n → ℝ) (ha : Measurable a)
    (t : ℝ) : MeasurableSet {ω : Ω' × (Fin n → ℝ) | t * Real.sqrt (∑ j, a ω.1 j ^ 2) < |∑ j, a ω.1 j * ω.2 j|} := by
  have hA : ∀ j, Measurable fun ω : Ω' × (Fin n → ℝ) => a ω.1 j := fun j =>
    (measurable_pi_apply j).comp (ha.comp measurable_fst)
  have hZ : ∀ j, Measurable fun ω : Ω' × (Fin n → ℝ) => ω.2 j := fun j =>
    (measurable_pi_apply j).comp measurable_snd
  exact measurableSet_lt (by fun_prop) (by fun_prop)

/-- Fubini for a product with the Gaussian: a bound on every section is a bound on the product. -/
lemma prod_le {Ω' : Type*} [MeasurableSpace Ω'] (μ' : Measure Ω') [IsProbabilityMeasure μ']
    {S : Set (Ω' × (Fin n → ℝ))} (hS : MeasurableSet S) {β : ENNReal}
    (h : ∀ ω, stdG (Fin n) (Prod.mk ω ⁻¹' S) ≤ β) : (μ'.prod (stdG (Fin n))) S ≤ β := by
  rw [Measure.prod_apply hS]
  calc ∫⁻ ω, stdG (Fin n) (Prod.mk ω ⁻¹' S) ∂μ' ≤ ∫⁻ _, β ∂μ' := lintegral_mono h
    _ = β := by simp

private lemma stdG_dot_tail (c : Fin n → ℝ) {t : ℝ} (ht : 0 < t) :
    stdG (Fin n) {z | t * Real.sqrt (∑ j, c j ^ 2) < |∑ j, c j * z j|} ≤ ENNReal.ofReal (1 / t ^ 2) := by
  have hmeas : Measurable fun z : Fin n → ℝ => ∑ j, c j * z j := by fun_prop
  by_cases h0 : ∑ j, c j ^ 2 = 0
  · simp [dot_zero h0, h0]
  have hs : 0 < Real.sqrt (∑ j, c j ^ 2) := Real.sqrt_pos.2 (lt_of_le_of_ne (by positivity) (Ne.symm h0))
  have hmem : MemLp id 2 (gaussianReal 0 (∑ j, c j ^ 2).toNNReal) := memLp_id_gaussianReal 2
  have hcheb := meas_ge_le_variance_div_sq hmem (mul_pos ht hs)
  rw [show ∫ x, id x ∂gaussianReal 0 (∑ j, c j ^ 2).toNNReal = 0 from integral_id_gaussianReal,
    variance_id_gaussianReal, Real.coe_toNNReal _ (by positivity), mul_pow, Real.sq_sqrt (by positivity)] at hcheb
  have h1 : (∑ j, c j ^ 2) / (t ^ 2 * ∑ j, c j ^ 2) = 1 / t ^ 2 := by
    field_simp
  rw [h1] at hcheb
  calc stdG (Fin n) {z | t * Real.sqrt (∑ j, c j ^ 2) < |∑ j, c j * z j|}
      ≤ stdG (Fin n) ((fun z => ∑ j, c j * z j) ⁻¹' {x | t * Real.sqrt (∑ j, c j ^ 2) ≤ |x|}) :=
        measure_mono fun z (hz : t * Real.sqrt (∑ j, c j ^ 2) < |∑ j, c j * z j|) => hz.le
    _ = gaussianReal 0 (∑ j, c j ^ 2).toNNReal {x | t * Real.sqrt (∑ j, c j ^ 2) ≤ |x|} := by
        rw [← map_dot c, Measure.map_apply hmeas (measurableSet_le (by fun_prop) (by fun_prop))]
    _ ≤ _ := by simpa using hcheb

/-- Conditional Chebyshev for ⟨a, Z⟩ with Z ~ N(0, I) independent of a (strict event: at a = 0 the non-strict one is
    everything). -/
lemma gauss_dot_tail {Ω' : Type*} [MeasurableSpace Ω'] (μ' : Measure Ω') [IsProbabilityMeasure μ'] {n : ℕ}
    (a : Ω' → Fin n → ℝ) (ha : Measurable a) {t : ℝ} (ht : 0 < t) :
    (μ'.prod (stdG (Fin n))) {ω | t * Real.sqrt (∑ j, a ω.1 j ^ 2) < |∑ j, a ω.1 j * ω.2 j|}
      ≤ ENNReal.ofReal (1 / t ^ 2) :=
  prod_le μ' (measurableSet_dot a ha t) fun ω => stdG_dot_tail (a ω) ht

end Dot

end TensorEngine.Soundness
