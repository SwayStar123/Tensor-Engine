/- Growing Gaussian rays for the second executed SGD step. -/
import TensorEngine.Proofs.BlockDepthTwo.HalfTwoStep
import TensorEngine.Proofs.BlockDepthTwo.HalfJointGeneral
import TensorEngine.Proofs.BlockDepthTwo.Witness

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

/-- The second full-output gap vanishes on every joint ray allowed by the initial Gaussian tails. -/
theorem half_secondSGD_probability_joint {anet t c0 η H K : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 < t)
    (hc0 : 0 < c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (nN LN : ℕ → ℕ) (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (hspectral : Tendsto (fun N => (LN N : ℝ) *
      ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) atTop (𝓝 0))
    (hinterval : Tendsto (fun N => (LN N : ℝ) ^ 2 * (5 * Real.exp (-4)) ^ nN N) atTop (𝓝 0))
    (ℓ : ℝ → ℝ) (hℓ : Differentiable ℝ ℓ) (hderiv : ∀ f, |deriv ℓ f| ≤ H)
    (u v : (N : ℕ) → Vec (nN N)) (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K)
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * LN N) (nN N)
      {W | ε ≤ halfSecondGap c0 η ℓ (u N) (v N) W}) atTop (𝓝 0) := by
  let R := t / (1 - 2 * anet)
  let M := intervalGain c0 R (8 * c0 * R)
  let C := halfSecondConstant c0 η H R M K
  have hR : 0 < R := div_pos ht (by linarith)
  have hn' : ∀ᶠ N in atTop, 0 < nN N := hn.eventually_gt_atTop 0
  have hL' : ∀ᶠ N in atTop, 0 < LN N := hL.eventually_gt_atTop 0
  have hLr : Tendsto (fun N => (LN N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hL
  have hC : Tendsto (fun N => C / Real.sqrt (LN N)) atTop (𝓝 0) :=
    (Real.tendsto_sqrt_atTop.comp hLr).const_div_atTop C
  have hsmall : ∀ᶠ N in atTop, C / Real.sqrt (LN N) < ε := hC.eventually_lt_const hε
  have hb : ∀ᶠ N in atTop, matsLaw (2 * LN N) (nN N)
      {W | ε ≤ halfSecondGap c0 η ℓ (u N) (v N) W} ≤
      ENNReal.ofReal (2 * (LN N : ℝ) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N)
        + ENNReal.ofReal (intervalTail c0 R (8 * c0 * R) (LN N) (nN N)) := by
    filter_upwards [hn', hL', hsmall] with N hnN hLN hCN
    refine (measure_mono (fun W hW => lt_of_lt_of_le hCN hW)).trans ?_
    exact half_secondSGD_probability_le hnN hLN hc0 hK hH hnet hnet2 ht (by positivity)
      ℓ hℓ hderiv (u N) (v N) (hu N) (hv N)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ?_
    (Eventually.of_forall fun _ => zero_le) hb
  simpa only [zero_div, ENNReal.ofReal_zero, add_zero] using
    half_total_tail_joint_tendsto hc0 hR hn hL hspectral hinterval 0

/-- In particular, width and depth may grow together, with the same loss and a fixed learning rate. -/
theorem half_secondSGD_probability_equal_ray {anet t c0 η H K : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 < t)
    (hq : (1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2)) < 1)
    (hc0 : 0 < c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (ℓ : ℝ → ℝ) (hℓ : Differentiable ℝ ℓ) (hderiv : ∀ f, |deriv ℓ f| ≤ H)
    (u v : (N : ℕ) → Vec N) (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K)
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * N) N
      {W | ε ≤ halfSecondGap c0 η ℓ (u N) (v N) W}) atTop (𝓝 0) := by
  exact half_secondSGD_probability_joint hnet hnet2 ht hc0 hK hH id id tendsto_id tendsto_id
    (tendsto_self_mul_const_pow_of_lt_one (by positivity) hq)
    (tendsto_pow_const_mul_const_pow_of_lt_one 2 (by positivity) five_exp_neg_four_lt_one)
    ℓ hℓ hderiv u v hu hv ε hε

/-- A concrete growing Gaussian model with unit residual base factor, unit learning rate, and nonzero data. -/
theorem half_secondSGD_linear_loss_equal_ray (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * (N + 1)) (N + 1)
      {W | ε ≤ halfSecondGap 1 1 id (fun _ => 1) (fun _ => 1) W}) atTop (𝓝 0) := by
  have hq : (1 + 2 / (1 / 4 : ℝ)) ^ 2 * Real.exp (-(4 ^ 2 / 2)) < 1 := by
    norm_num only
    exact lt_of_le_of_lt witness_q (by norm_num)
  have hones : ∀ N, nrm (fun _ : Fin N => (1 : ℝ)) ≤ 1 := by
    intro N
    by_cases hn : 0 < N
    · exact (ones_nrm hn).le
    · simp [show N = 0 by omega, nrm, Stab.ms]
  have h := half_secondSGD_probability_equal_ray (anet := 1 / 4) (t := 4)
    (c0 := 1) (η := 1) (H := 1) (K := 1)
    (by norm_num) (by norm_num) (by norm_num) hq (by norm_num) (by norm_num) (by norm_num)
    id differentiable_id (fun _ => by simp) (fun N _ => 1) (fun N _ => 1)
    hones hones ε hε
  exact h.comp (tendsto_add_atTop_nat 1)

lemma weighted_geometric_quartic_tendsto {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q < 1) (k : ℕ) :
    Tendsto (fun L : ℕ => (L : ℝ) ^ k * q ^ (L ^ 4)) atTop (𝓝 0) := by
  have hpow : ∀ L : ℕ, L ≤ L ^ 4 := by
    intro L
    by_cases hL : L = 0
    · simp [hL]
    · simpa only [pow_one] using pow_le_pow_right' (show 1 ≤ L by omega) (by decide : 1 ≤ 4)
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (tendsto_pow_const_mul_const_pow_of_lt_one k hq0 hq1)
    (fun L => by positivity) ?_
  intro L
  exact mul_le_mul_of_nonneg_left (pow_le_pow_of_le_one hq0 hq1.le (hpow L)) (by positivity)

/-- The alpha-half model vanishes on n = L⁴ with the same residual and learning-rate base constants as the alpha-one witness. -/
theorem half_secondSGD_matched_quartic_ray (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * (N + 1)) ((N + 1) ^ 4)
      {W | ε ≤ halfSecondGap (1 / 68719476736) 68719476736 id (fun _ => 1) (fun _ => 1) W})
      atTop (𝓝 0) := by
  have hq : (1 + 2 / (1 / 4 : ℝ)) ^ 2 * Real.exp (-(4 ^ 2 / 2)) < 1 := by
    norm_num only
    exact lt_of_le_of_lt witness_q (by norm_num)
  have hones : ∀ N, nrm (fun _ : Fin (N ^ 4) => (1 : ℝ)) ≤ 1 := by
    intro N
    by_cases hn : 0 < N
    · exact (ones_nrm (pow_pos hn 4)).le
    · simp [show N = 0 by omega, nrm, Stab.ms]
  have h := half_secondSGD_probability_joint (anet := 1 / 4) (t := 4)
    (c0 := 1 / 68719476736) (η := 68719476736) (H := 1) (K := 1)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (fun N => N ^ 4) id (tendsto_pow_atTop (by decide)) tendsto_id
    (by simpa only [id_eq, pow_one] using weighted_geometric_quartic_tendsto (by positivity) hq 1)
    (weighted_geometric_quartic_tendsto (by positivity) five_exp_neg_four_lt_one 2)
    id differentiable_id (fun _ => by simp) (fun N _ => 1) (fun N _ => 1) hones hones ε hε
  exact h.comp (tendsto_add_atTop_nat 1)

#print axioms half_secondSGD_matched_quartic_ray
#print axioms half_secondSGD_probability_joint
#print axioms half_secondSGD_probability_equal_ray
#print axioms half_secondSGD_linear_loss_equal_ray

end TensorEngine.BlockDepthTwo
