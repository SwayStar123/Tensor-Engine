/- An absolute Gaussian-network error bound; it does not certify error relative to the step effect. -/
import Mathlib.Analysis.Complex.ExponentialBounds
import TensorEngine.Proofs.BlockDepthTwo.LazyJoint

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

lemma witness_signal : signalBound (1 / 64) 8 1 = Real.exp 1 := by
  norm_num [signalBound]

lemma witness_signal_sq : (signalBound (1 / 64) 8 1) ^ 2 ≤ 9 := by
  rw [witness_signal]
  nlinarith [Real.exp_one_lt_three, Real.exp_pos 1]

lemma witness_constant : gapConstant (1 / 64) (1 / 64) 1 8 1 ≤ 1 / 1000 := by
  have he : Real.exp (2 * (1 / 64 : ℝ) *
      (8 + |(1 / 64 : ℝ)| * 1 * 8 * (signalBound (1 / 64) 8 1) ^ 2) ^ 2) ≤ 27 := by
    calc _ ≤ Real.exp 3 := by
          apply Real.exp_le_exp.mpr
          have h := witness_signal_sq
          have h0 := sq_nonneg (signalBound (1 / 64) 8 1)
          norm_num only [abs_of_pos (by norm_num : (0 : ℝ) < 1 / 64)]
          nlinarith [sq_nonneg ((9 : ℝ) - (signalBound (1 / 64) 8 1) ^ 2)]
      _ = (Real.exp 1) ^ 3 := by rw [← Real.exp_nat_mul]; norm_num
      _ ≤ 27 := by nlinarith [Real.exp_one_lt_three, Real.exp_pos 1,
        pow_le_pow_left₀ (Real.exp_pos 1).le Real.exp_one_lt_three.le 3]
  unfold gapConstant
  norm_num only [one_pow, one_mul, mul_one]
  have h := mul_le_mul witness_signal_sq he (Real.exp_pos _).le (by norm_num : (0 : ℝ) ≤ 9)
  nlinarith

lemma witness_q : (81 : ℝ) * Real.exp (-8) ≤ 1 / 2 := by
  have he : (256 : ℝ) ≤ Real.exp 8 := by
    calc (256 : ℝ) = 2 ^ 8 := by norm_num
      _ ≤ (Real.exp 1) ^ 8 := pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_two.le 8
      _ = Real.exp 8 := by rw [← Real.exp_nat_mul]; norm_num
  rw [Real.exp_neg, ← div_eq_mul_inv]
  exact (div_le_iff₀ (Real.exp_pos 8)).mpr (by linarith)

/-- Both boundaries have nonzero unit RMS, at every positive width. -/
lemma ones_nrm {n : ℕ} (hn : 0 < n) : nrm (fun _ : Fin n => (1 : ℝ)) = 1 := by
  simp [nrm, Stab.ms, Nat.cast_ne_zero.2 hn.ne']

/-- An absolute threshold bound for Gaussian hidden matrices and a nonzero SGD rate. -/
theorem gaussian_network_witness :
    matsLaw (2 * 1024) 1024 {W | (1 / 10 : ℝ) ≤
      outputGap ((1 / 64) / 1024) (1 / 64) (fun _ => 1)
        (fun _ => 1) (fun _ => 1) W} ≤ ENNReal.ofReal (1 / 100) := by
  have h := probability_gap_le (n := 1024) (L := 1024) (c0 := 1 / 64) (a := 1 / 64)
    (H := 1) (K := 1) (anet := 1 / 4) (t := 4) (ε := 1 / 10)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (fun _ => 1) (fun _ => 1) (fun _ => 1)
    (ones_nrm (by norm_num)).le (ones_nrm (by norm_num)).le (fun _ => by norm_num)
  dsimp only at h
  conv at h => rhs; norm_num
  refine h.trans ?_
  have htail : (2048 : ℝ) * (81 * Real.exp (-8)) ^ 1024 ≤ 1 / 1000 := by
    calc _ ≤ 2048 * (1 / 2 : ℝ) ^ 1024 := by gcongr; exact witness_q
      _ ≤ 2048 * (1 / 2 : ℝ) ^ 24 := mul_le_mul_of_nonneg_left
        (pow_le_pow_of_le_one (by norm_num) (by norm_num) (by norm_num : 24 ≤ 1024)) (by norm_num)
      _ ≤ 1 / 1000 := by norm_num
  have hs : Real.sqrt ((signalBound (1 / 64) 8 1) ^ 2 *
      (signalBound (1 / 64) 8 1) ^ 2 / 1024) ≤ 9 / 32 := by
    apply (Real.sqrt_le_iff).mpr
    constructor
    · norm_num
    · have h := mul_le_mul witness_signal_sq witness_signal_sq
        (sq_nonneg _) (by norm_num : (0 : ℝ) ≤ 9)
      nlinarith
  have hc0 : 0 ≤ gapConstant (1 / 64) (1 / 64) 1 8 1 := by unfold gapConstant; positivity
  have hlast : gapConstant (1 / 64) (1 / 64) 1 8 1 / (1 / 10) *
      Real.sqrt ((signalBound (1 / 64) 8 1) ^ 2 * (signalBound (1 / 64) 8 1) ^ 2 / 1024)
      ≤ 9 / 3200 := by
    calc _ ≤ (1 / 1000 : ℝ) / (1 / 10) * (9 / 32) := by gcongr; exact witness_constant
      _ = _ := by norm_num
  have hb := add_le_add (ENNReal.ofReal_le_ofReal htail) (ENNReal.ofReal_le_ofReal hlast)
  have hb' : (2048 : ENNReal) * ENNReal.ofReal ((81 * Real.exp (-8)) ^ 1024) +
      ENNReal.ofReal (gapConstant (1 / 64) (1 / 64) 1 8 1 / (1 / 10) *
        (Real.sqrt ((signalBound (1 / 64) 8 1) ^ 2 * (signalBound (1 / 64) 8 1) ^ 2) / Real.sqrt 1024))
        ≤ ENNReal.ofReal (1 / 1000 : ℝ) + ENNReal.ofReal (9 / 3200 : ℝ) := by
    simpa only [ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 2048), ENNReal.ofReal_ofNat,
      Real.sqrt_div (by positivity : 0 ≤ (signalBound (1 / 64) 8 1) ^ 2 * (signalBound (1 / 64) 8 1) ^ 2)] using hb
  refine hb'.trans ?_
  rw [← ENNReal.ofReal_add (by norm_num : (0 : ℝ) ≤ 1 / 1000) (by norm_num : (0 : ℝ) ≤ 9 / 3200)]
  exact ENNReal.ofReal_le_ofReal (by norm_num)

/-- The same witness uses actual derivatives of the fixed linear loss and hidden learning rate L. -/
theorem actualSGD_gaussian_network_witness :
    matsLaw (2 * 1024) 1024 {W | (1 / 10 : ℝ) ≤
      lossSGDGap (1 / 64) 1 id (fun _ => 1) (fun _ => 1) W} ≤ ENNReal.ofReal (1 / 100) := by
  have he : ∀ W : Idx (2 * 1024) 1024 → ℝ,
      lossSGDGap (1 / 64) 1 id (fun _ => 1) (fun _ => 1) W =
      outputGap ((1 / 64) / 1024) (1 / 64) (fun _ => 1) (fun _ => 1) (fun _ => 1) W := by
    intro W
    simpa only [deriv_id, one_mul, Nat.cast_ofNat] using
      lossSGDGap_eq_outputGap (L := 1024) (by norm_num) (1 / 64) 1 id
        (fun _ => 1) (fun _ => 1) W differentiableAt_id
  simp_rw [he]
  exact gaussian_network_witness

/-- Every engine depth ray has a growing Gaussian witness with vanishing genuine Taylor ratio. -/
theorem linear_loss_first_block_lazy (α : ℝ) (hα : 1 / 2 ≤ α) (hα1 : α ≤ 1)
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N : ℕ => matsLaw (2 * (N + 1)) (N + 1)
      {W | firstDerivative ((1 / 64) * (N + 1 : ℝ) ^ (-α))
          ((1 / 64) * (N + 1 : ℝ) ^ (α - 1)) (fun _ => 1)
          (fun _ => 1) (fun _ => 1) W = 0 ∨
        ε ≤ firstLazyRatio ((1 / 64) * (N + 1 : ℝ) ^ (-α))
          ((1 / 64) * (N + 1 : ℝ) ^ (α - 1)) (fun _ => 1)
          (fun _ => 1) (fun _ => 1) W}) atTop (𝓝 0) := by
  let q : ℝ := (1 + 2 / (1 / 4)) ^ 2 * Real.exp (-(4 ^ 2 / 2))
  have hq0 : 0 ≤ q := by unfold q; positivity
  have hq1 : q < 1 := by
    have h := witness_q
    norm_num [q]
    linarith
  have hn : Tendsto (fun N : ℕ => N + 1) atTop atTop := tendsto_add_atTop_nat 1
  have hq := (equal_width_depth_tail hq0 hq1).comp hn
  have hums : ∀ N : ℕ, 0 < Stab.ms (fun _ : Fin (N + 1) => (1 : ℝ)) := by
    intro N
    rw [← nrm_sq, ones_nrm (Nat.succ_pos N)]
    norm_num
  have hχ0 : Tendsto (fun N : ℕ => matsLaw (2 * (N + 1)) (N + 1)
      {W : Idx (2 * (N + 1)) (N + 1) → ℝ | (1 : ℝ) = 0}) atTop (𝓝 0) := by
    simp only [one_ne_zero, Set.ofPred_false, measure_empty]
    exact tendsto_const_nhds
  simpa only [Nat.cast_add, Nat.cast_one, one_mul] using
    firstBlock_lazy_joint_ray (anet := 1 / 4) (t := 4) (c0 := 1 / 64) (η := 1) (α := α)
      (H := 1) (K := 1) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) hα hα1 (by norm_num) (by norm_num)
      (fun N => N + 1) (fun N => N + 1) hn hn hq
      (fun _ _ => 1) (fun _ _ => 1) (fun _ _ => 1)
      (fun N => (ones_nrm (Nat.succ_pos N)).le) (fun N => (ones_nrm (Nat.succ_pos N)).le)
      hums (fun N => by rw [ones_nrm (Nat.succ_pos N)]; norm_num)
      (fun _ _ => by norm_num) hχ0 ε hε

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.gaussian_network_witness
#print axioms TensorEngine.BlockDepthTwo.actualSGD_gaussian_network_witness
#print axioms TensorEngine.BlockDepthTwo.linear_loss_first_block_lazy
