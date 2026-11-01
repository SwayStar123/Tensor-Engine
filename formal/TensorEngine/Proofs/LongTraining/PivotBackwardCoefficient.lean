/- An explicit horizon-dependent lower coefficient for the actual backward pivot. -/
import TensorEngine.Proofs.LongTraining.PivotOffsets
import TensorEngine.Proofs.LongTraining.PivotBoundsWeighted

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX Limits

def backwardPivotCoefficient (η : ℝ) (T : ℕ) : ℝ :=
  (1 / (1 + Real.exp (mlpMomentEnvelope η T))) ^ 2 * (sechVarianceMass / 4) *
    Real.exp (-(32 * (mlpMomentEnvelope η T + 1))) *
    (gaussianTailIntervalLower (|η| * T) *
      Real.exp (-(32 * mlpH2MomentBound η T T / gaussianTailIntervalLower (|η| * T))))

lemma backwardPivotCoefficient_pos (η : ℝ) (T : ℕ) : 0 < backwardPivotCoefficient η T := by
  have := sechVarianceMass_pos
  have := gaussianTailIntervalLower_pos (|η| * T)
  unfold backwardPivotCoefficient
  positivity

lemma measurable_of_plx' {k : ℕ} {F : (Fin k → ℝ) → ℝ} (hF : Plx F) : Measurable F := by
  obtain ⟨L, p, h⟩ := hF.pl
  exact h.continuous.measurable

lemma weighted_backward_coefficient {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    {A v : Ω → ℝ} {D B ell M W : ℝ} (hell : 0 ≤ ell) (hD : ell ≤ |D|)
    (hB : B ^ 2 ≤ M) (hW : 0 ≤ W)
    (hweighted : W ≤ ∫ ξ, v ξ ^ 2 * Real.exp (-(32 * A ξ ^ 2)) ∂μ) :
    ell ^ 2 * (sechVarianceMass / 4) * Real.exp (-(32 * (M + 1))) * W * B ^ 4 ≤
      ∫ ξ, (D * v ξ) ^ 2 * (sechVarianceMass / 4 * B ^ 4 *
        Real.exp (-(32 * (A ξ ^ 2 + B ^ 2 + 1)))) ∂μ := by
  have heq : (fun ξ => (D * v ξ) ^ 2 * (sechVarianceMass / 4 * B ^ 4 *
      Real.exp (-(32 * (A ξ ^ 2 + B ^ 2 + 1))))) =
      fun ξ => (D ^ 2 * (sechVarianceMass / 4) * Real.exp (-(32 * (B ^ 2 + 1))) * B ^ 4) *
        (v ξ ^ 2 * Real.exp (-(32 * A ξ ^ 2))) := by
    funext ξ
    rw [show -(32 * (A ξ ^ 2 + B ^ 2 + 1)) = -(32 * (B ^ 2 + 1)) + -(32 * A ξ ^ 2) by ring,
      Real.exp_add]
    ring
  rw [heq, integral_const_mul]
  have hD2 : ell ^ 2 ≤ D ^ 2 := by nlinarith [sq_abs D]
  have he : Real.exp (-(32 * (M + 1))) ≤ Real.exp (-(32 * (B ^ 2 + 1))) :=
    Real.exp_le_exp.mpr (by linarith)
  have hc := sechVarianceMass_pos
  calc
    _ = (ell ^ 2 * (sechVarianceMass / 4) * Real.exp (-(32 * (M + 1))) * B ^ 4) * W := by ring
    _ ≤ _ := by gcongr

/-- The backward fresh-coordinate variance has a uniform, explicit positive
coefficient, with fourth power of the preceding forward pivot. -/
theorem tanh_backward_pivot_sq_lower (η : ℝ) {T t : ℕ} (ht : t < T) :
    backwardPivotCoefficient η T *
      trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T t) ^ 4 ≤
      trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t) ^ 2 := by
  let row := tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t)
  let mom := tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t)
  let v := fun ξ => vF Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (row ξ) mom t
  let D := dlogistic (mom (outIdx T t))
  let ell := 1 / (1 + Real.exp (mlpMomentEnvelope η T))
  let p := gaussianTailIntervalLower (|η| * T)
  have hi : 1 < bIdx T t := by unfold bIdx; omega
  let j : Fin (bIdx T t) := ⟨1, hi⟩
  have hApl := plx_backwardOffset η T t
  have hvpl : Plx v := plx_vF_of_row lip_tanh lip_dtanh η T _ _
    (plx_tanh_row η T (bIdx T t)) t
  have hA := measurable_of_plx' hApl
  have hv := measurable_of_plx' hvpl
  have hclose : ∀ ξ, |v ξ - ξ j| ≤ |η| * T := by
    intro ξ
    have h := bounded_vF_sub (dact := fun x => 1 - Real.tanh x ^ 2) (fun x => (Real.abs_tanh_lt_one x).le)
      abs_dlogistic_le_one η T (row ξ) mom t
    have hr : row ξ 1 = ξ j := by
      exact tRow_first _ _ _ _ _ (by norm_num) hi ξ
    rw [hr] at h
    exact h.trans (mul_le_mul_of_nonneg_left (by exact_mod_cast ht.le) (abs_nonneg η))
  have hweighted := gaussian_weighted_exp_lower (stdPi (bIdx T t)) hA hv
    (measurable_pi_apply j) (memLp_two_of_plx hApl).integrable_sq
    (memLp_two_of_plx hvpl).integrable_sq
    (measurePreserving_eval (fun _ : Fin (bIdx T t) => gaussianReal 0 1) j).map_eq
    (show 0 ≤ |η| * (T : ℝ) by positivity) (show (0 : ℝ) ≤ 32 by norm_num) hclose
    ((backwardOffset_second_moment_le η ht).trans (mlpH2MomentBound_mono η T ht.le))
  have hs : backwardSlope η T t =
      trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T t) := by
    exact pivot_read_stage (tMat T) (tTr T) (fun _ => 1)
      (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
      (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
      (jointPL_tPhi lip_tanh lip_dtanh lip_dlogistic) (fIdx_lt_bIdx T t)
  have hB : backwardSlope η T t ^ 2 ≤ mlpMomentEnvelope η T := by
    rw [hs]
    exact tanh_trainingPivot_sq_le η T _
  have hD : ell ≤ |D| := tanh_moment_loss_lower η T (bIdx_lt_tK T ht.le).le _
  have hh := weighted_backward_coefficient (stdPi (bIdx T t))
    (A := backwardOffset η T t) (v := v) (D := D) (B := backwardSlope η T t)
    (ell := ell) (M := mlpMomentEnvelope η T)
    (show 0 ≤ ell by dsimp [ell]; positivity) hD hB
    (show 0 ≤ p * Real.exp (-(32 * mlpH2MomentBound η T T / p)) by
      have := (gaussianTailIntervalLower_pos (|η| * T)).le; dsimp [p]; positivity)
    hweighted
  have hl := hh.trans (backward_pivot_integral_lower η ht)
  rw [hs] at hl
  simpa only [backwardPivotCoefficient, ell, p, mul_assoc] using hl

#print axioms tanh_backward_pivot_sq_lower

end TensorEngine.LongTraining
