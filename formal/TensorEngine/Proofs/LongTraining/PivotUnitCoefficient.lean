/- Elementary coefficient normalization for the unit-rate Gaussian tanh MLP. -/
import TensorEngine.Proofs.LongTraining.PivotUnitBounds
import TensorEngine.Proofs.LongTraining.PivotGaussianConstants

noncomputable section

namespace TensorEngine.LongTraining

def unitPivotPenalty (T : ℕ) : ℝ := Real.exp (200000 * ((T : ℝ) + 1) ^ 2)

lemma unitPivotPenalty_one_le (T : ℕ) : 1 ≤ unitPivotPenalty T := by
  apply Real.one_le_exp_iff.mpr
  positivity

lemma unit_forward_coefficient_lower (T : ℕ) :
    Real.exp (-(2 * unitPivotPenalty T)) ≤ forwardPivotCoefficient 1 T := by
  let N := (T : ℝ) + 1
  have hN : 1 ≤ N := by dsimp [N]; linarith [Nat.cast_nonneg (α := ℝ) T]
  have hN2 : 0 ≤ N ^ 2 := sq_nonneg _
  have h1 : 40000 * N ^ 8 ≤ unitPivotPenalty T := by
    have h := polynomial_le_exp_square hN (show (0 : ℝ) ≤ 40000 by norm_num) 8
    refine h.trans (Real.exp_le_exp.mpr ?_)
    change (40000 + (8 : ℕ)) * N ^ 2 ≤ 200000 * N ^ 2
    norm_num
    nlinarith
  have h2 : 8 * N ^ 2 ≤ unitPivotPenalty T := by
    have h := polynomial_le_exp_square hN (show (0 : ℝ) ≤ 8 by norm_num) 2
    refine h.trans (Real.exp_le_exp.mpr ?_)
    change (8 + (2 : ℕ)) * N ^ 2 ≤ 200000 * N ^ 2
    norm_num
    nlinarith
  have hH := unit_h1_le_ten_thousand T
  have hM := unit_moment_le_four T
  unfold forwardPivotCoefficient
  norm_num only [one_pow, one_mul, mul_one]
  apply Real.exp_le_exp.mpr
  dsimp only [N] at h1 h2
  nlinarith

lemma logistic_reciprocal_exp_lower {M : ℝ} (hM : 0 ≤ M) :
    Real.exp (-(M + 1)) ≤ 1 / (1 + Real.exp M) := by
  have hm : 1 ≤ Real.exp M := Real.one_le_exp_iff.mpr hM
  have he : 2 ≤ Real.exp 1 := by linarith [Real.add_one_le_exp (1 : ℝ)]
  have hden : 1 + Real.exp M ≤ Real.exp (M + 1) := by
    rw [Real.exp_add]
    nlinarith [Real.exp_pos M]
  rw [Real.exp_neg, one_div]
  exact inv_anti₀ (by positivity) hden

lemma unit_weighted_penalty_upper (T : ℕ) :
    32 * mlpH2MomentBound 1 T T / gaussianTailIntervalLower T ≤
      Real.exp (100054 * ((T : ℝ) + 1) ^ 2) := by
  let N := (T : ℝ) + 1
  have hN : 1 ≤ N := by dsimp [N]; linarith [Nat.cast_nonneg (α := ℝ) T]
  have hN2 : 1 ≤ N ^ 2 := by nlinarith
  have hp := gaussianTailIntervalLower_nat_exp T
  have hp0 := gaussianTailIntervalLower_pos (T : ℝ)
  have hpinv : (gaussianTailIntervalLower T)⁻¹ ≤ Real.exp (10 * N ^ 2) := by
    have h := inv_anti₀ (Real.exp_pos _) hp
    simpa only [Real.exp_neg, inv_inv, N] using h
  have hQ := unit_h2_le_exp_square T
  have hQ0 := mlpH2MomentBound_nonneg 1 T T
  have he32 : (32 : ℝ) ≤ Real.exp 32 := by linarith [Real.add_one_le_exp (32 : ℝ)]
  calc
    _ ≤ 32 * Real.exp (100012 * N ^ 2) * Real.exp (10 * N ^ 2) := by
      rw [div_eq_mul_inv]
      gcongr
    _ = 32 * Real.exp (100022 * N ^ 2) := by
      rw [mul_assoc, ← Real.exp_add]
      congr 1
      ring
    _ ≤ Real.exp 32 * Real.exp (100022 * N ^ 2) :=
      mul_le_mul_of_nonneg_right he32 (Real.exp_pos _).le
    _ = Real.exp (32 + 100022 * N ^ 2) := (Real.exp_add _ _).symm
    _ ≤ _ := Real.exp_le_exp.mpr (by dsimp [N] at *; nlinarith)

lemma unit_backward_coefficient_lower (T : ℕ) :
    Real.exp (-(2 * unitPivotPenalty T)) ≤ backwardPivotCoefficient 1 T := by
  let N := (T : ℝ) + 1
  let M := mlpMomentEnvelope 1 T
  let Q := mlpH2MomentBound 1 T T
  let p := gaussianTailIntervalLower (T : ℝ)
  let E := Real.exp (100054 * N ^ 2)
  have hN : 1 ≤ N := by dsimp [N]; linarith [Nat.cast_nonneg (α := ℝ) T]
  have hN2 : 1 ≤ N ^ 2 := by nlinarith
  have hM0 : 0 ≤ M := (mlpMomentEnvelope_one_le 1 T).trans' (by norm_num)
  have hM : M ≤ 4 * N ^ 2 := unit_moment_le_four T
  have hell : Real.exp (-(2 * (M + 1))) ≤ (1 / (1 + Real.exp M)) ^ 2 := by
    have h := pow_le_pow_left₀ (Real.exp_pos _).le (logistic_reciprocal_exp_lower hM0) 2
    simpa only [← Real.exp_nat_mul, Nat.cast_ofNat, mul_neg] using h
  have hmass := sechVarianceMass_exp_lower
  have hp : Real.exp (-(10 * N ^ 2)) ≤ p := gaussianTailIntervalLower_nat_exp T
  have hW : Real.exp (-E) ≤ Real.exp (-(32 * Q / p)) :=
    Real.exp_le_exp.mpr (neg_le_neg (unit_weighted_penalty_upper T))
  have hconst : 34 * (M + 1) + 100 + 10 * N ^ 2 ≤ unitPivotPenalty T := by
    have hpoly : 34 * (M + 1) + 100 + 10 * N ^ 2 ≤ 280 * N ^ 2 := by nlinarith
    refine hpoly.trans ?_
    have he : 280 * N ^ 2 ≤ Real.exp (280 * N ^ 2) := by linarith [Real.add_one_le_exp (280 * N ^ 2)]
    refine he.trans (Real.exp_le_exp.mpr ?_)
    change 280 * N ^ 2 ≤ 200000 * N ^ 2
    nlinarith
  have hE : E ≤ unitPivotPenalty T := Real.exp_le_exp.mpr (by
    change 100054 * N ^ 2 ≤ 200000 * N ^ 2
    nlinarith)
  calc
    Real.exp (-(2 * unitPivotPenalty T)) ≤
        Real.exp (-(34 * (M + 1) + 100 + 10 * N ^ 2 + E)) :=
      Real.exp_le_exp.mpr (by linarith)
    _ = Real.exp (-(2 * (M + 1))) * Real.exp (-100) * Real.exp (-(32 * (M + 1))) *
        (Real.exp (-(10 * N ^ 2)) * Real.exp (-E)) := by
      simp only [← Real.exp_add]
      congr 1
      ring
    _ ≤ (1 / (1 + Real.exp M)) ^ 2 * (sechVarianceMass / 4) * Real.exp (-(32 * (M + 1))) *
        (p * Real.exp (-(32 * Q / p))) := by
      have hm := sechVarianceMass_pos
      have hp0 := gaussianTailIntervalLower_pos (T : ℝ)
      gcongr
    _ = backwardPivotCoefficient 1 T := by simp only [backwardPivotCoefficient, abs_one, one_mul, M, Q, p]

#print axioms unit_forward_coefficient_lower
#print axioms unit_backward_coefficient_lower

end TensorEngine.LongTraining
