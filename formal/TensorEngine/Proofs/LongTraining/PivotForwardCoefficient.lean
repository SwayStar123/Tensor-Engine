/- A quantitative forward-pivot recurrence for the actual Gaussian tanh MLP. -/
import TensorEngine.Proofs.LongTraining.PivotOffsets

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX ActLower

/-- Integrating the exponential tangent gives a lower bound from a first moment. -/
lemma exp_neg_integral_lower {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {F : Ω → ℝ} (hFm : Measurable F)
    (hFi : Integrable F μ) (hF0 : ∀ x, 0 ≤ F x) {Q : ℝ} (hQ : ∫ x, F x ∂μ ≤ Q) :
    Real.exp (-Q) ≤ ∫ x, Real.exp (-F x) ∂μ := by
  have he : Integrable (fun x => Real.exp (-F x)) μ := by
    refine Integrable.of_bound (by fun_prop) 1 (Eventually.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), Real.exp_le_one_iff]
    exact neg_nonpos.mpr (hF0 x)
  have hi : Integrable (fun x => Real.exp (-Q) * (1 + Q - F x)) μ :=
    ((integrable_const _).sub hFi).const_mul _
  calc
    Real.exp (-Q) ≤ Real.exp (-Q) * (1 + Q - ∫ x, F x ∂μ) := by
      nlinarith [Real.exp_pos (-Q)]
    _ = ∫ x, Real.exp (-Q) * (1 + Q - F x) ∂μ := by
      rw [integral_const_mul, integral_sub (integrable_const _) hFi]
      simp
    _ ≤ ∫ x, Real.exp (-F x) ∂μ := integral_mono hi he fun x => by
      have h := mul_le_mul_of_nonneg_left (Real.add_one_le_exp (Q - F x)) (Real.exp_pos (-Q)).le
      rw [← Real.exp_add] at h
      convert h using 1 <;> congr 1 <;> ring

/-- An elementary duration-dependent coefficient for the forward pivot. -/
def forwardPivotCoefficient (η : ℝ) (T : ℕ) : ℝ :=
  η ^ 2 * Real.exp (-(4 * mlpH1MomentBound η T T + 2 * η ^ 2 * mlpMomentEnvelope η T))

lemma forwardPivotCoefficient_pos {η : ℝ} (hη : η ≠ 0) (T : ℕ) :
    0 < forwardPivotCoefficient η T := by
  unfold forwardPivotCoefficient
  exact mul_pos (sq_pos_of_ne_zero hη) (Real.exp_pos _)

/-- The next forward pivot is quantitatively controlled by the preceding
    transpose pivot. All constants are elementary in η and T. -/
theorem forward_pivot_coefficient_lower (η : ℝ) {T t : ℕ} (ht : t + 1 ≤ T) :
    forwardPivotCoefficient η T *
        trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t) ^ 2 ≤
      trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T (t + 1)) ^ 2 := by
  let u := fIdx T (t + 1)
  let μ := stdPi u
  let A := forwardOffset η T t
  let S := forwardSlope η T t
  let H := fun ξ : Fin u → ℝ => h1F Real.tanh (fun x => 1 - Real.tanh x ^ 2) η T
    (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u ξ)
    (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u) t
  let L := trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t)
  let M := mlpMomentEnvelope η T
  let Q := mlpH1MomentBound η T T
  let W := η ^ 2 * L ^ 2
  let R := η ^ 2 * M
  have hW : 0 ≤ W := mul_nonneg (sq_nonneg η) (sq_nonneg L)
  have hL : L ^ 2 ≤ M := tanh_trainingPivot_sq_le η T (bIdx T t)
  have hHpl : Plx H := plx_h1F_of_row lip_tanh lip_dtanh η T _ _ (plx_tanh_row η T u) t
  have hApl : Plx A := plx_forwardOffset η T t
  have hSpl : Plx S := plx_forwardSlope η T t
  have hH2 := (memLp_two_of_plx hHpl).integrable_sq
  have hA2 := (memLp_two_of_plx hApl).integrable_sq
  have hS2 := (memLp_two_of_plx hSpl).integrable_sq
  have hHm : Measurable H := hHpl.pl.choose_spec.choose_spec.continuous.measurable
  have hAm : Measurable A := hApl.pl.choose_spec.choose_spec.continuous.measurable
  have hSm : Measurable S := hSpl.pl.choose_spec.choose_spec.continuous.measurable
  have hHQ : (∫ ξ, H ξ ^ 2 ∂μ) ≤ Q :=
    (tanh_h1_second_moment_le η T (fIdx_lt_tK T ht).le t).trans
      (mlpH1MomentBound_mono η T (by omega))
  have hAQ : (∫ ξ, A ξ ^ 2 ∂μ) ≤ Q :=
    (forwardOffset_second_moment_le η ht).trans (mlpH1MomentBound_mono η T ht)
  have hF : Integrable (fun ξ => 2 * (H ξ ^ 2 + A ξ ^ 2)) μ := (hH2.add hA2).const_mul 2
  have hFQ : (∫ ξ, 2 * (H ξ ^ 2 + A ξ ^ 2) ∂μ) ≤ 4 * Q := by
    rw [integral_const_mul, integral_add hH2 hA2]
    linarith
  have hJ := exp_neg_integral_lower μ (F := fun ξ => 2 * (H ξ ^ 2 + A ξ ^ 2))
    (by fun_prop) hF (fun ξ => by positivity) hFQ
  have hS_eq (ξ : Fin u → ℝ) : S ξ = -η * L * (1 - Real.tanh (H ξ) ^ 2) :=
    forwardSlope_eq η T t ξ
  have hS_bound (ξ : Fin u → ℝ) : S ξ ^ 2 ≤ R := by
    have hd : (1 - Real.tanh (H ξ) ^ 2) ^ 2 ≤ 1 := by
      have h := sq_le_sq₀ (abs_nonneg (1 - Real.tanh (H ξ) ^ 2)) (by norm_num) |>.mpr
        (abs_dtanh_le_one (H ξ))
      simpa only [sq_abs, one_pow] using h
    calc S ξ ^ 2 = W * (1 - Real.tanh (H ξ) ^ 2) ^ 2 := by rw [hS_eq]; dsimp [W]; ring
      _ ≤ W := (mul_le_mul_of_nonneg_left hd hW).trans_eq (mul_one _)
      _ ≤ R := mul_le_mul_of_nonneg_left hL (sq_nonneg η)
  have hpoint (ξ : Fin u → ℝ) :
      (W * Real.exp (-(2 * R))) * Real.exp (-(2 * (H ξ ^ 2 + A ξ ^ 2))) ≤
        S ξ ^ 2 * Real.exp (-(2 * (A ξ ^ 2 + S ξ ^ 2))) := by
    have hd : Real.exp (-(2 * H ξ ^ 2)) ≤ (1 - Real.tanh (H ξ) ^ 2) ^ 2 := by
      have h := sq_le_sq₀ (Real.exp_pos (-(H ξ ^ 2))).le (sech_sq_nonneg (H ξ)) |>.mpr
        (exp_neg_sq_le_sech_sq (H ξ))
      simpa only [← Real.exp_nat_mul, Nat.cast_ofNat, mul_neg] using h
    have hm : W * Real.exp (-(2 * H ξ ^ 2)) ≤ S ξ ^ 2 := by
      have h := mul_le_mul_of_nonneg_left hd hW
      simpa only [hS_eq, mul_pow, neg_sq, W, mul_assoc] using h
    have he : Real.exp (-(2 * (A ξ ^ 2 + R))) ≤
        Real.exp (-(2 * (A ξ ^ 2 + S ξ ^ 2))) := by
      apply Real.exp_le_exp.mpr
      linarith [hS_bound ξ]
    have h := mul_le_mul hm he (Real.exp_pos _).le (sq_nonneg (S ξ))
    refine le_trans (le_of_eq ?_) h
    conv_lhs => rw [mul_assoc, ← Real.exp_add]
    conv_rhs => rw [mul_assoc, ← Real.exp_add]
    congr 1
    ring
  have hI : Integrable (fun ξ => S ξ ^ 2 * Real.exp (-(2 * (A ξ ^ 2 + S ξ ^ 2)))) μ := by
    refine hS2.mono' (by fun_prop) (Eventually.of_forall fun ξ => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    exact mul_le_of_le_one_right (sq_nonneg _)
      (Real.exp_le_one_iff.mpr (neg_nonpos.mpr (by positivity)))
  have hInt := integral_mono_of_nonneg
    (Eventually.of_forall fun ξ => mul_nonneg (mul_nonneg hW (Real.exp_pos _).le) (Real.exp_pos _).le)
    hI (Eventually.of_forall hpoint)
  rw [integral_const_mul] at hInt
  have hJ' := mul_le_mul_of_nonneg_left hJ (mul_nonneg hW (Real.exp_pos (-(2 * R))).le)
  calc
    _ = (W * Real.exp (-(2 * R))) * Real.exp (-(4 * Q)) := by
      change (η ^ 2 * Real.exp (-(4 * Q + 2 * η ^ 2 * M))) * L ^ 2 = _
      rw [show -(4 * Q + 2 * η ^ 2 * M) = -(2 * R) + -(4 * Q) by dsimp [R]; ring, Real.exp_add]
      dsimp only [W]
      ring
    _ ≤ _ := hJ'
    _ ≤ _ := hInt
    _ ≤ _ := forward_pivot_integral_lower η ht

#print axioms forward_pivot_coefficient_lower

end TensorEngine.LongTraining
