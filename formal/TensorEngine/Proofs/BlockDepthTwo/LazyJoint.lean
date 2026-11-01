/- The engine depth rays have a vanishing first-block ratio and nonzero derivative at Gaussian initialization. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Proofs.BlockDepthTwo.LazyProbability
import TensorEngine.Proofs.BlockDepthTwo.Joint

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

lemma forward_tail_tendsto {nN : ℕ → ℕ} (hn : Tendsto nN atTop atTop) :
    Tendsto (fun N => ENNReal.ofReal (Real.exp (-(nN N : ℝ) / 8))) atTop (𝓝 0) := by
  have hnr : Tendsto (fun N => (nN N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hn
  have h := Real.tendsto_exp_neg_atTop_nhds_zero.comp (hnr.atTop_div_const (by norm_num : (0 : ℝ) < 8))
  simpa only [Function.comp_def, neg_div, ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal h

/-- Bounded effective steps and a uniform depth budget force the first-block Taylor ratio to zero. -/
theorem probability_firstLazyRatio_tendsto {c0 A H K : ℝ}
    (hA : 0 ≤ A) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (nN LN : ℕ → ℕ) (cN aN : ℕ → ℝ)
    (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (hbudget : ∀ᶠ N in atTop, (cN N) ^ 2 * LN N ≤ c0 ^ 2)
    (haBound : ∀ᶠ N in atTop, |aN N| ≤ A)
    (u v : (N : ℕ) → Vec (nN N))
    (χ : (N : ℕ) → (Idx (2 * LN N) (nN N) → ℝ) → ℝ)
    (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K)
    (hu0 : ∀ N, 0 < Stab.ms (u N)) (hχ : ∀ N W, |χ N W| ≤ H)
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * LN N) (nN N)
      {W | ε ≤ firstLazyRatio (cN N) (aN N) (χ N) (u N) (v N) W}) atTop (𝓝 0) := by
  have hn' : ∀ᶠ N in atTop, 0 < nN N := hn.eventually_gt_atTop 0
  have hL' : ∀ᶠ N in atTop, 0 < LN N := hL.eventually_gt_atTop 0
  have hmsu (N : ℕ) : Stab.ms (u N) ≤ K ^ 2 := by
    rw [← nrm_sq]
    exact (sq_le_sq₀ (nrm_nonneg _) hK).mpr (hu N)
  have hmsv (N : ℕ) : Stab.ms (v N) ≤ K ^ 2 := by
    rw [← nrm_sq]
    exact (sq_le_sq₀ (nrm_nonneg _) hK).mpr (hv N)
  have hb : ∀ᶠ N in atTop,
      matsLaw (2 * LN N) (nN N) {W | ε ≤ firstLazyRatio (cN N) (aN N) (χ N) (u N) (v N) W} ≤
        ENNReal.ofReal (Real.exp (-(nN N : ℝ) / 8)) +
          ENNReal.ofReal (16 * A * H / ε * Real.sqrt (K ^ 4 * Real.exp (c0 ^ 2) / nN N)) := by
    filter_upwards [hn', hL', hbudget, haBound] with N hN hLN hc ha
    have hr := probability_firstLazyRatio_le (a := aN N) hN hLN hc hH hε
      (χ N) (u N) (v N) (hu0 N) (hχ N)
    refine hr.trans (add_le_add le_rfl (ENNReal.ofReal_le_ofReal ?_))
    have hprod : Stab.ms (u N) * Stab.ms (v N) ≤ K ^ 4 := by
      calc _ ≤ K ^ 2 * K ^ 2 := mul_le_mul (hmsu N) (hmsv N) (ms_nonneg' _) (sq_nonneg K)
        _ = _ := by ring
    gcongr
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ?_
    (Filter.Eventually.of_forall fun _ => zero_le) hb
  have hwidth := sqrt_width_rate_tendsto hn (16 * A * H / ε) (K ^ 4 * Real.exp (c0 ^ 2))
  simpa using (forward_tail_tendsto hn).add (ENNReal.tendsto_ofReal hwidth)

/-- Vanishing residuals and a vanishing loss-critical exception give a nonzero Taylor denominator w.h.p. -/
theorem probability_firstDerivative_zero_tendsto {anet t : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t)
    (nN LN : ℕ → ℕ) (cN aN : ℕ → ℝ)
    (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (hc : Tendsto cN atTop (𝓝 0))
    (hc0 : ∀ᶠ N in atTop, cN N ≠ 0) (ha0 : ∀ᶠ N in atTop, aN N ≠ 0)
    (hq : Tendsto (fun N => (LN N : ℝ) *
      ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) atTop (𝓝 0))
    (u v : (N : ℕ) → Vec (nN N))
    (χ : (N : ℕ) → (Idx (2 * LN N) (nN N) → ℝ) → ℝ)
    (hu : ∀ N, 0 < Stab.ms (u N)) (hv : ∀ N, 0 < nrm (v N))
    (hχ0 : Tendsto (fun N => matsLaw (2 * LN N) (nN N) {W | χ N W = 0}) atTop (𝓝 0)) :
    Tendsto (fun N => matsLaw (2 * LN N) (nN N)
      {W | firstDerivative (cN N) (aN N) (χ N) (u N) (v N) W = 0}) atTop (𝓝 0) := by
  have hn' : ∀ᶠ N in atTop, 0 < nN N := hn.eventually_gt_atTop 0
  have hL' : ∀ᶠ N in atTop, 0 < LN N := hL.eventually_gt_atTop 0
  have hs : Tendsto (fun N => |cN N| * (t / (1 - 2 * anet)) ^ 2) atTop (𝓝 0) := by
    simpa using hc.abs.mul_const ((t / (1 - 2 * anet)) ^ 2)
  have hsmall : ∀ᶠ N in atTop, |cN N| * (t / (1 - 2 * anet)) ^ 2 < 1 :=
    hs.eventually (gt_mem_nhds (by norm_num : (0 : ℝ) < 1))
  have hb : ∀ᶠ N in atTop,
      matsLaw (2 * LN N) (nN N) {W | firstDerivative (cN N) (aN N) (χ N) (u N) (v N) W = 0} ≤
        ENNReal.ofReal (2 * (LN N : ℝ) *
          ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) +
        ENNReal.ofReal (Real.exp (-(nN N : ℝ) / 8)) +
        matsLaw (2 * LN N) (nN N) {W | χ N W = 0} := by
    filter_upwards [hn', hL', hsmall, hc0, ha0] with N hN hLN hs hc' ha'
    exact probability_firstDerivative_zero_le hN hLN hc' ha' hnet hnet2 ht hs
      (χ N) (u N) (v N) (hu N) (hv N)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ?_
    (Filter.Eventually.of_forall fun _ => zero_le) hb
  have hspec : Tendsto (fun N => ENNReal.ofReal (2 * (LN N : ℝ) *
      ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N)) atTop (𝓝 0) := by
    have h1 := hq.const_mul 2
    simpa only [mul_assoc, mul_zero, ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal h1
  simpa using (hspec.add (forward_tail_tendsto hn)).add hχ0

/-- A bounded effective step has vanishing first-block ratio with a nonzero denominator w.h.p. -/
theorem firstBlock_lazy_joint {anet t c0 A H K : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t)
    (hA : 0 ≤ A) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (nN LN : ℕ → ℕ) (cN aN : ℕ → ℝ)
    (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (hc : Tendsto cN atTop (𝓝 0))
    (hc0 : ∀ᶠ N in atTop, cN N ≠ 0) (ha0 : ∀ᶠ N in atTop, aN N ≠ 0)
    (hbudget : ∀ᶠ N in atTop, (cN N) ^ 2 * LN N ≤ c0 ^ 2)
    (haBound : ∀ᶠ N in atTop, |aN N| ≤ A)
    (hq : Tendsto (fun N => (LN N : ℝ) *
      ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) atTop (𝓝 0))
    (u v : (N : ℕ) → Vec (nN N))
    (χ : (N : ℕ) → (Idx (2 * LN N) (nN N) → ℝ) → ℝ)
    (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K)
    (hu0 : ∀ N, 0 < Stab.ms (u N)) (hv0 : ∀ N, 0 < nrm (v N))
    (hχ : ∀ N W, |χ N W| ≤ H)
    (hχ0 : Tendsto (fun N => matsLaw (2 * LN N) (nN N) {W | χ N W = 0}) atTop (𝓝 0))
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * LN N) (nN N)
      {W | firstDerivative (cN N) (aN N) (χ N) (u N) (v N) W = 0 ∨
        ε ≤ firstLazyRatio (cN N) (aN N) (χ N) (u N) (v N) W}) atTop (𝓝 0) := by
  have hzero := probability_firstDerivative_zero_tendsto hnet hnet2 ht nN LN cN aN hn hL
    hc hc0 ha0 hq u v χ hu0 hv0 hχ0
  have hratio := probability_firstLazyRatio_tendsto hA hK hH nN LN cN aN hn hL
    hbudget haBound u v χ hu hv hu0 hχ ε hε
  have hsum := hzero.add hratio
  simp only [zero_add] at hsum
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Filter.Eventually.of_forall fun _ => zero_le) (Filter.Eventually.of_forall fun N => ?_)
  exact measure_union_le _ _

/-- Every engine depth ray α ∈ [1/2, 1] has a lazy first-block diagnostic at Gaussian initialization. -/
theorem firstBlock_lazy_joint_ray {anet t c0 η α H K : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t)
    (hc0 : c0 ≠ 0) (hη : η ≠ 0) (hα : 1 / 2 ≤ α) (hα1 : α ≤ 1)
    (hK : 0 ≤ K) (hH : 0 ≤ H)
    (nN LN : ℕ → ℕ) (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (hq : Tendsto (fun N => (LN N : ℝ) *
      ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) atTop (𝓝 0))
    (u v : (N : ℕ) → Vec (nN N))
    (χ : (N : ℕ) → (Idx (2 * LN N) (nN N) → ℝ) → ℝ)
    (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K)
    (hu0 : ∀ N, 0 < Stab.ms (u N)) (hv0 : ∀ N, 0 < nrm (v N))
    (hχ : ∀ N W, |χ N W| ≤ H)
    (hχ0 : Tendsto (fun N => matsLaw (2 * LN N) (nN N) {W | χ N W = 0}) atTop (𝓝 0))
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * LN N) (nN N)
      {W | firstDerivative (c0 * (LN N : ℝ) ^ (-α)) (η * c0 * (LN N : ℝ) ^ (α - 1))
          (χ N) (u N) (v N) W = 0 ∨
        ε ≤ firstLazyRatio (c0 * (LN N : ℝ) ^ (-α)) (η * c0 * (LN N : ℝ) ^ (α - 1))
          (χ N) (u N) (v N) W}) atTop (𝓝 0) := by
  have hL' : ∀ᶠ N in atTop, 0 < LN N := hL.eventually_gt_atTop 0
  have hc : Tendsto (fun N => c0 * (LN N : ℝ) ^ (-α)) atTop (𝓝 0) := by
    have hpow := (tendsto_rpow_neg_atTop (show 0 < α by linarith)).comp
      (tendsto_natCast_atTop_atTop.comp hL)
    simpa using hpow.const_mul c0
  refine firstBlock_lazy_joint (c0 := c0) hnet hnet2 ht (abs_nonneg (η * c0)) hK hH nN LN
    (fun N => c0 * (LN N : ℝ) ^ (-α)) (fun N => η * c0 * (LN N : ℝ) ^ (α - 1))
    hn hL hc ?_ ?_ ?_ ?_ hq u v χ hu hv hu0 hv0 hχ hχ0 ε hε
  · filter_upwards [hL'] with N hN
    exact mul_ne_zero hc0 (Real.rpow_pos_of_pos (Nat.cast_pos.mpr hN) _).ne'
  · filter_upwards [hL'] with N hN
    exact mul_ne_zero (mul_ne_zero hη hc0) (Real.rpow_pos_of_pos (Nat.cast_pos.mpr hN) _).ne'
  · filter_upwards [hL'] with N hN
    exact depth_ray_budget c0 α hα hN
  · filter_upwards [hL'] with N hN
    rw [abs_mul, abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg _) _)]
    exact mul_le_of_le_one_right (abs_nonneg _) (Real.rpow_le_one_of_one_le_of_nonpos
      (by exact_mod_cast hN : (1 : ℝ) ≤ LN N) (by linarith))

#print axioms probability_firstLazyRatio_tendsto
#print axioms probability_firstDerivative_zero_tendsto
#print axioms firstBlock_lazy_joint
#print axioms firstBlock_lazy_joint_ray

end TensorEngine.BlockDepthTwo
