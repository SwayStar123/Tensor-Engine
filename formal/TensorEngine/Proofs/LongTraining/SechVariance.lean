/- A quantitative Gaussian variance bound for the tanh derivative. -/
import TensorEngine.Proofs.ActLower.Pointwise
import TensorEngine.Proofs.Programs.General.X.MlpTanh
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.Probability.Distributions.Gaussian.Real

open MeasureTheory ProbabilityTheory Set

noncomputable section

namespace TensorEngine.LongTraining

private lemma tanh_nonneg' {x : ℝ} (hx : 0 ≤ x) : 0 ≤ Real.tanh x := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_nonneg (Real.sinh_nonneg_iff.mpr hx) (Real.cosh_pos x).le

private lemma tanh_slope_lower {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) :
    Real.exp (-y ^ 2) * (y - x) ≤ Real.tanh y - Real.tanh x := by
  apply (convex_Icc (0 : ℝ) y).mul_sub_le_image_sub_of_le_deriv
    ActLower.continuous_tanh.continuousOn
    (fun z _ => (Programs.GenX.hasDerivAt_tanh z).differentiableAt.differentiableWithinAt)
    (fun z hz => ?_) x ⟨hx, hxy⟩ y ⟨hx.trans hxy, le_rfl⟩ hxy
  rw [(Programs.GenX.hasDerivAt_tanh z).deriv]
  have hz' : z ∈ Icc (0 : ℝ) y := interior_subset hz
  exact (Real.exp_le_exp.mpr (by nlinarith [hz'.1, hz'.2, sq_nonneg (y - z)])).trans
    (ActLower.exp_neg_sq_le_sech_sq z)

private lemma sech_sq_antitone {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) :
    1 - Real.tanh y ^ 2 ≤ 1 - Real.tanh x ^ 2 := by
  have ht : Real.tanh x ≤ Real.tanh y := by
    have := tanh_slope_lower hx hxy
    have := mul_nonneg (Real.exp_pos (-y ^ 2)).le (sub_nonneg.mpr hxy)
    linarith
  nlinarith [tanh_nonneg' hx, tanh_nonneg' (hx.trans hxy)]

private lemma sech_sq_gap {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) :
    B ^ 2 * Real.exp (-(2 * (A + 2 * B) ^ 2)) ≤
      (1 - Real.tanh (A + B) ^ 2) - (1 - Real.tanh (A + 2 * B) ^ 2) := by
  let E := Real.exp (-(A + 2 * B) ^ 2)
  have hE : 0 ≤ E := (Real.exp_pos _).le
  have hd : B * E ≤ Real.tanh (A + 2 * B) - Real.tanh (A + B) := by
    have := tanh_slope_lower (show 0 ≤ A + B by positivity)
      (show A + B ≤ A + 2 * B by linarith)
    dsimp [E]
    nlinarith
  have hs : B * E ≤ Real.tanh (A + 2 * B) + Real.tanh (A + B) := by
    have := tanh_slope_lower (show (0 : ℝ) ≤ 0 by rfl)
      (show 0 ≤ A + 2 * B by positivity)
    simp only [Real.tanh_zero, sub_zero] at this
    have hmul := mul_nonneg hE (show 0 ≤ A + B by positivity)
    have ht := tanh_nonneg' (show 0 ≤ A + B by positivity)
    dsimp [E] at *
    nlinarith
  have hp := mul_le_mul hd hs (mul_nonneg hB hE)
    (le_trans (mul_nonneg hB hE) hd)
  have heq : Real.exp (-(2 * (A + 2 * B) ^ 2)) = E ^ 2 := by
    dsimp [E]
    rw [← Real.exp_nat_mul]
    congr 1
    ring
  rw [heq]
  nlinarith

def sechVarianceMass : ℝ :=
  min ((gaussianReal 0 1).real (Icc (0 : ℝ) 1))
    ((gaussianReal 0 1).real (Icc (2 : ℝ) 3))

theorem sechVarianceMass_pos : 0 < sechVarianceMass := by
  have hm (a b : ℝ) (hab : a < b) : 0 < (gaussianReal 0 1).real (Icc a b) := by
    rw [measureReal_def, ENNReal.toReal_pos_iff]
    refine ⟨?_, measure_lt_top _ _⟩
    apply pos_iff_ne_zero.mpr
    intro h
    have hv := gaussianReal_absolutelyContinuous' 0 (by norm_num : (1 : NNReal) ≠ 0) h
    simp [Real.volume_Icc, ENNReal.ofReal_eq_zero, not_le.mpr (sub_pos.mpr hab)] at hv
  exact lt_min (hm 0 1 (by norm_num)) (hm 2 3 (by norm_num))

lemma sech_sq_residual_integrable (A B c : ℝ) :
    Integrable (fun z : ℝ => (1 - Real.tanh (A + B * z) ^ 2 - c) ^ 2)
      (gaussianReal 0 1) := by
  refine Integrable.of_bound (by fun_prop) ((1 + |c|) ^ 2)
    (Filter.Eventually.of_forall fun z => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
  have hg0 := ActLower.sech_sq_nonneg (A + B * z)
  have hg1 := ActLower.sech_sq_le_one (A + B * z)
  have hc := le_abs_self c
  have hnc := neg_le_abs c
  nlinarith [sq_nonneg (1 - Real.tanh (A + B * z) ^ 2 - c), abs_nonneg c]

private lemma gaussian_sech_sq_residual_lower_nonneg {A B : ℝ}
    (hA : 0 ≤ A) (hB : 0 ≤ B) (c : ℝ) :
    sechVarianceMass / 4 * B ^ 4 * Real.exp (-(4 * (A + 2 * B) ^ 2)) ≤
      ∫ z : ℝ, (1 - Real.tanh (A + B * z) ^ 2 - c) ^ 2 ∂(gaussianReal 0 1) := by
  let g := fun x : ℝ => 1 - Real.tanh x ^ 2
  let D := B ^ 2 * Real.exp (-(2 * (A + 2 * B) ^ 2))
  have hD : 0 ≤ D := by dsimp [D]; positivity
  have hgap : D ≤ g (A + B) - g (A + 2 * B) := sech_sq_gap hA hB
  have hi := sech_sq_residual_integrable A B c
  have hlocal (s : Set ℝ) (hs : MeasurableSet s)
      (hm : sechVarianceMass ≤ (gaussianReal 0 1).real s)
      (hb : ∀ z ∈ s, D / 2 ≤ |g (A + B * z) - c|) :
      sechVarianceMass * (D / 2) ^ 2 ≤
        ∫ z : ℝ, (g (A + B * z) - c) ^ 2 ∂(gaussianReal 0 1) := by
    calc
      _ ≤ (gaussianReal 0 1).real s * (D / 2) ^ 2 :=
        mul_le_mul_of_nonneg_right hm (sq_nonneg _)
      _ ≤ ∫ z in s, (g (A + B * z) - c) ^ 2 ∂(gaussianReal 0 1) := by
        exact setIntegral_ge_of_const_le hs (measure_ne_top _ _) (fun z hz => by
          have h := hb z hz
          have := sq_abs (g (A + B * z) - c)
          nlinarith [abs_nonneg (g (A + B * z) - c)]) hi.integrableOn
      _ ≤ _ := setIntegral_le_integral hi (Filter.Eventually.of_forall fun z => sq_nonneg _)
  have hbound : sechVarianceMass * (D / 2) ^ 2 ≤
      ∫ z : ℝ, (g (A + B * z) - c) ^ 2 ∂(gaussianReal 0 1) := by
    by_cases hc : c ≤ (g (A + B) + g (A + 2 * B)) / 2
    · apply hlocal (Icc 0 1) measurableSet_Icc (min_le_left _ _)
      intro z hz
      have hg : g (A + B) ≤ g (A + B * z) :=
        sech_sq_antitone (by nlinarith [hz.1]) (by nlinarith [hz.2])
      have := le_abs_self (g (A + B * z) - c)
      linarith
    · apply hlocal (Icc 2 3) measurableSet_Icc (min_le_right _ _)
      intro z hz
      have hg : g (A + B * z) ≤ g (A + 2 * B) :=
        sech_sq_antitone (by positivity) (by nlinarith [hz.1])
      have := neg_le_abs (g (A + B * z) - c)
      linarith
  have heq : Real.exp (-(4 * (A + 2 * B) ^ 2)) =
      Real.exp (-(2 * (A + 2 * B) ^ 2)) ^ 2 := by
    rw [← Real.exp_nat_mul]
    congr 1
    ring
  rw [heq]
  convert hbound using 1
  dsimp [D]
  ring

private lemma sech_sq_residual_neg_mul (A B c : ℝ) :
    (∫ z : ℝ, (1 - Real.tanh (A + -B * z) ^ 2 - c) ^ 2 ∂(gaussianReal 0 1)) =
      ∫ z : ℝ, (1 - Real.tanh (A + B * z) ^ 2 - c) ^ 2 ∂(gaussianReal 0 1) := by
  have hmp : MeasurePreserving (fun z : ℝ => -z) (gaussianReal 0 1) (gaussianReal 0 1) :=
    ⟨measurable_neg, by rw [gaussianReal_map_neg, neg_zero]⟩
  symm
  conv_lhs => rw [← hmp.map_eq]
  have h := integral_map hmp.measurable.aemeasurable
    (show AEStronglyMeasurable (fun z : ℝ =>
      (1 - Real.tanh (A + B * z) ^ 2 - c) ^ 2) ((gaussianReal 0 1).map (fun z => -z)) by fun_prop)
  simpa only [mul_neg, neg_mul] using h

private lemma sech_sq_residual_abs (A B c : ℝ) :
    (∫ z : ℝ, (1 - Real.tanh (|A| + |B| * z) ^ 2 - c) ^ 2 ∂(gaussianReal 0 1)) =
      ∫ z : ℝ, (1 - Real.tanh (A + B * z) ^ 2 - c) ^ 2 ∂(gaussianReal 0 1) := by
  have habsB (a b : ℝ) :
      (∫ z : ℝ, (1 - Real.tanh (a + |b| * z) ^ 2 - c) ^ 2 ∂(gaussianReal 0 1)) =
        ∫ z : ℝ, (1 - Real.tanh (a + b * z) ^ 2 - c) ^ 2 ∂(gaussianReal 0 1) := by
    by_cases hb : 0 ≤ b
    · rw [abs_of_nonneg hb]
    · rw [abs_of_neg (lt_of_not_ge hb)]
      exact sech_sq_residual_neg_mul a b c
  rw [habsB]
  by_cases hA : 0 ≤ A
  · rw [abs_of_nonneg hA]
  · rw [abs_of_neg (lt_of_not_ge hA)]
    calc
      _ = ∫ z : ℝ, (1 - Real.tanh (A + -B * z) ^ 2 - c) ^ 2 ∂(gaussianReal 0 1) := by
        congr 1
        funext z
        rw [show -A + B * z = -(A + -B * z) by ring, Real.tanh_neg]
        ring
      _ = _ := sech_sq_residual_neg_mul A B c

/-- A universal positive multiple of B⁴ controls the Gaussian residual variance;
    the exponential depends only on the affine input's second moment. -/
theorem gaussian_sech_sq_residual_lower (A B c : ℝ) :
    sechVarianceMass / 4 * B ^ 4 * Real.exp (-(32 * (A ^ 2 + B ^ 2 + 1))) ≤
      ∫ z : ℝ, (1 - Real.tanh (A + B * z) ^ 2 - c) ^ 2 ∂(gaussianReal 0 1) := by
  have h := gaussian_sech_sq_residual_lower_nonneg (abs_nonneg A) (abs_nonneg B) c
  rw [sech_sq_residual_abs, show |B| ^ 4 = B ^ 4 by rw [show (4 : ℕ) = 2 * 2 by rfl,
    pow_mul, sq_abs, ← pow_mul]] at h
  refine le_trans ?_ h
  apply mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_)
    (show 0 ≤ sechVarianceMass / 4 * B ^ 4 by have := sechVarianceMass_pos; positivity)
  nlinarith [sq_abs A, sq_abs B, sq_nonneg (|A| - 2 * |B|)]

#print axioms gaussian_sech_sq_residual_lower

#print axioms sechVarianceMass_pos

end TensorEngine.LongTraining
