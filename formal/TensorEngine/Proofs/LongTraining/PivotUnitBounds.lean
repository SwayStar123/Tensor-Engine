/- Explicit polynomial bounds for unit-learning-rate pivot coefficients. -/
import TensorEngine.Proofs.LongTraining.PivotForwardCoefficient
import TensorEngine.Proofs.LongTraining.PivotBackwardCoefficient

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

lemma instruction_count_le_five (T : ℕ) :
    (tK T : ℝ) ≤ 5 * ((T : ℝ) + 1) ^ 2 := by
  unfold tK bsz
  push_cast
  nlinarith [Nat.cast_nonneg (α := ℝ) T, sq_nonneg (T : ℝ)]

lemma unit_moment_le_four (T : ℕ) :
    mlpMomentEnvelope 1 T ≤ 4 * ((T : ℝ) + 1) ^ 2 := by
  simp only [mlpMomentEnvelope, abs_one, one_mul]
  nlinarith [Nat.cast_nonneg (α := ℝ) T, sq_nonneg (T : ℝ)]

lemma unit_raw_le_thousand (T : ℕ) :
    mlpRawMomentBound 1 T ≤ 1000 * ((T : ℝ) + 1) ^ 6 := by
  let N := (T : ℝ) + 1
  have hN : 1 ≤ N := by dsimp [N]; linarith [Nat.cast_nonneg (α := ℝ) T]
  have hk : (tK T : ℝ) ≤ 5 * N ^ 2 := instruction_count_le_five T
  have hM : mlpMomentEnvelope 1 T ≤ 4 * N ^ 2 := unit_moment_le_four T
  have hM0 : 0 ≤ mlpMomentEnvelope 1 T := (mlpMomentEnvelope_one_le 1 T).trans' (by norm_num)
  have hK : 2 * (tK T : ℝ) + 1 ≤ 11 * N ^ 2 := by nlinarith
  calc mlpRawMomentBound 1 T ≤ (11 * N ^ 2) ^ 2 * (4 * N ^ 2) := by
        unfold mlpRawMomentBound
        gcongr
      _ = 484 * N ^ 6 := by ring
      _ ≤ 1000 * N ^ 6 := by nlinarith [pow_nonneg (hN.trans' (by norm_num)) 6]

lemma unit_h1_le_ten_thousand (T : ℕ) :
    mlpH1MomentBound 1 T T ≤ 10000 * ((T : ℝ) + 1) ^ 8 := by
  let N := (T : ℝ) + 1
  have hN : 1 ≤ N := by dsimp [N]; linarith [Nat.cast_nonneg (α := ℝ) T]
  have hT : (T : ℝ) ≤ N := by dsimp [N]; linarith
  have hG := unit_raw_le_thousand T
  have hM := unit_moment_le_four T
  change mlpRawMomentBound 1 T ≤ 1000 * N ^ 6 at hG
  change mlpMomentEnvelope 1 T ≤ 4 * N ^ 2 at hM
  have hG0 := mlpRawMomentBound_nonneg 1 T
  have hM0 : 0 ≤ mlpMomentEnvelope 1 T := (mlpMomentEnvelope_one_le 1 T).trans' (by norm_num)
  have hpow : N ^ 6 ≤ N ^ 8 := pow_le_pow_right₀ hN (by norm_num)
  calc mlpH1MomentBound 1 T T ≤
        3 * (1000 * N ^ 6 + N ^ 2 * (1000 * N ^ 6) + (4 * N ^ 2) ^ 2 * N ^ 4) := by
        unfold mlpH1MomentBound
        norm_num only [one_pow, one_mul]
        gcongr
      _ = 3000 * N ^ 6 + 3048 * N ^ 8 := by ring
      _ ≤ 10000 * N ^ 8 := by nlinarith [pow_nonneg (hN.trans' (by norm_num)) 8]

lemma unit_h2_le_hundred_thousand (T : ℕ) :
    mlpH2MomentBound 1 T T ≤ 100000 * ((T : ℝ) + 1) ^ 12 := by
  let N := (T : ℝ) + 1
  have hN : 1 ≤ N := by dsimp [N]; linarith [Nat.cast_nonneg (α := ℝ) T]
  have hT : (T : ℝ) ≤ N := by dsimp [N]; linarith
  have hG := unit_raw_le_thousand T
  have hM := unit_moment_le_four T
  change mlpRawMomentBound 1 T ≤ 1000 * N ^ 6 at hG
  change mlpMomentEnvelope 1 T ≤ 4 * N ^ 2 at hM
  have hG0 := mlpRawMomentBound_nonneg 1 T
  have hM0 : 0 ≤ mlpMomentEnvelope 1 T := (mlpMomentEnvelope_one_le 1 T).trans' (by norm_num)
  have hpow6 : N ^ 6 ≤ N ^ 12 := pow_le_pow_right₀ hN (by norm_num)
  have hpow8 : N ^ 8 ≤ N ^ 12 := pow_le_pow_right₀ hN (by norm_num)
  calc mlpH2MomentBound 1 T T ≤
        2 * (1000 * N ^ 6) + 4 * (4 * N ^ 2) ^ 2 * N ^ 2 *
          (1000 * N ^ 6 + N ^ 2) := by
        unfold mlpH2MomentBound
        norm_num only [one_pow, one_mul, mul_one]
        gcongr
      _ = 2000 * N ^ 6 + 64000 * N ^ 12 + 64 * N ^ 8 := by ring
      _ ≤ 100000 * N ^ 12 := by nlinarith [pow_nonneg (hN.trans' (by norm_num)) 12]

/-- A polynomial is dominated by an exponential in a squared radius, with an
    explicit coefficient and no asymptotic threshold. -/
lemma polynomial_le_exp_square {N c : ℝ} (hN : 1 ≤ N) (hc : 0 ≤ c) (n : ℕ) :
    c * N ^ n ≤ Real.exp ((c + n) * N ^ 2) := by
  have hN0 : 0 ≤ N := hN.trans' (by norm_num)
  have hce : c ≤ Real.exp c := by linarith [Real.add_one_le_exp c]
  have hNe : N ≤ Real.exp N := by linarith [Real.add_one_le_exp N]
  calc c * N ^ n ≤ Real.exp c * (Real.exp N) ^ n :=
        mul_le_mul hce (pow_le_pow_left₀ hN0 hNe n) (pow_nonneg hN0 n) (Real.exp_pos _).le
      _ = Real.exp (c + (n : ℝ) * N) := by rw [← Real.exp_nat_mul, ← Real.exp_add]
      _ ≤ Real.exp ((c + n) * N ^ 2) := by
        apply Real.exp_le_exp.mpr
        have hsq : 1 ≤ N ^ 2 := by nlinarith
        have hself : N ≤ N ^ 2 := by nlinarith
        have h1 := mul_le_mul_of_nonneg_left hsq hc
        have h2 := mul_le_mul_of_nonneg_left hself (Nat.cast_nonneg (α := ℝ) n)
        nlinarith

lemma unit_h2_le_exp_square (T : ℕ) :
    mlpH2MomentBound 1 T T ≤ Real.exp (100012 * ((T : ℝ) + 1) ^ 2) := by
  exact (unit_h2_le_hundred_thousand T).trans (by
    convert polynomial_le_exp_square
      (N := (T : ℝ) + 1) (c := 100000) (by linarith [Nat.cast_nonneg (α := ℝ) T]) (by norm_num) 12
      using 1 <;> norm_num)

#print axioms unit_h1_le_ten_thousand
#print axioms unit_h2_le_hundred_thousand

end TensorEngine.LongTraining
