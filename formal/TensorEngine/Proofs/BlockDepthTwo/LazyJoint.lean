/- CompleteP's first-block output diagnostic vanishes, with a nonzero derivative, at Gaussian initialization. -/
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

/-- CompleteP's genuine network-output remainder-to-derivative ratio for the first matrix pair tends to zero. -/
theorem probability_firstLazyRatio_tendsto {c0 a H K : ℝ}
    (hK : 0 ≤ K) (hH : 0 ≤ H)
    (nN LN : ℕ → ℕ) (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (u v : (N : ℕ) → Vec (nN N))
    (χ : (N : ℕ) → (Idx (2 * LN N) (nN N) → ℝ) → ℝ)
    (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K)
    (hu0 : ∀ N, 0 < Stab.ms (u N)) (hχ : ∀ N W, |χ N W| ≤ H)
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * LN N) (nN N)
      {W | ε ≤ firstLazyRatio (c0 / LN N) a (χ N) (u N) (v N) W}) atTop (𝓝 0) := by
  have hn' : ∀ᶠ N in atTop, 0 < nN N := hn.eventually_gt_atTop 0
  have hL' : ∀ᶠ N in atTop, 0 < LN N := hL.eventually_gt_atTop 0
  have hbudget (N : ℕ) (hLN : 0 < LN N) : (c0 / (LN N : ℝ)) ^ 2 * LN N ≤ c0 ^ 2 := by
    simpa only [Real.rpow_neg_one, div_eq_mul_inv] using
      depth_ray_budget c0 1 (by norm_num) hLN
  have hmsu (N : ℕ) : Stab.ms (u N) ≤ K ^ 2 := by
    rw [← nrm_sq]
    exact (sq_le_sq₀ (nrm_nonneg _) hK).mpr (hu N)
  have hmsv (N : ℕ) : Stab.ms (v N) ≤ K ^ 2 := by
    rw [← nrm_sq]
    exact (sq_le_sq₀ (nrm_nonneg _) hK).mpr (hv N)
  have hb : ∀ᶠ N in atTop,
      matsLaw (2 * LN N) (nN N) {W | ε ≤ firstLazyRatio (c0 / LN N) a (χ N) (u N) (v N) W} ≤
        ENNReal.ofReal (Real.exp (-(nN N : ℝ) / 8)) +
          ENNReal.ofReal (16 * |a| * H / ε * Real.sqrt (K ^ 4 * Real.exp (c0 ^ 2) / nN N)) := by
    filter_upwards [hn', hL'] with N hN hLN
    have hr := probability_firstLazyRatio_le (a := a) hN hLN (hbudget N hLN) hH hε
      (χ N) (u N) (v N) (hu0 N) (hχ N)
    refine hr.trans (add_le_add le_rfl (ENNReal.ofReal_le_ofReal ?_))
    have hprod : Stab.ms (u N) * Stab.ms (v N) ≤ K ^ 4 := by
      calc _ ≤ K ^ 2 * K ^ 2 := mul_le_mul (hmsu N) (hmsv N) (ms_nonneg' _) (sq_nonneg K)
        _ = _ := by ring
    gcongr
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ?_
    (Filter.Eventually.of_forall fun _ => zero_le) hb
  have hwidth := sqrt_width_rate_tendsto hn (16 * |a| * H / ε) (K ^ 4 * Real.exp (c0 ^ 2))
  simpa using (forward_tail_tendsto hn).add (ENNReal.tendsto_ofReal hwidth)

/-- The same ratio has a nonzero Taylor denominator with probability tending to one. -/
theorem probability_firstDerivative_zero_tendsto {anet t c0 a : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t)
    (hc0 : 0 < c0) (ha : a ≠ 0)
    (nN LN : ℕ → ℕ) (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (hq : Tendsto (fun N => (LN N : ℝ) *
      ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) atTop (𝓝 0))
    (u v : (N : ℕ) → Vec (nN N))
    (χ : (N : ℕ) → (Idx (2 * LN N) (nN N) → ℝ) → ℝ)
    (hu : ∀ N, 0 < Stab.ms (u N)) (hv : ∀ N, 0 < nrm (v N))
    (hχ : ∀ N W, χ N W ≠ 0) :
    Tendsto (fun N => matsLaw (2 * LN N) (nN N)
      {W | firstDerivative (c0 / LN N) a (χ N) (u N) (v N) W = 0}) atTop (𝓝 0) := by
  have hn' : ∀ᶠ N in atTop, 0 < nN N := hn.eventually_gt_atTop 0
  have hL' : ∀ᶠ N in atTop, 0 < LN N := hL.eventually_gt_atTop 0
  have hLr : Tendsto (fun N => (LN N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hL
  have hs : Tendsto (fun N => |c0 / (LN N : ℝ)| * (t / (1 - 2 * anet)) ^ 2) atTop (𝓝 0) := by
    simpa using ((hLr.const_div_atTop c0).abs).mul_const ((t / (1 - 2 * anet)) ^ 2)
  have hsmall : ∀ᶠ N in atTop, |c0 / (LN N : ℝ)| * (t / (1 - 2 * anet)) ^ 2 < 1 :=
    hs.eventually (gt_mem_nhds (by norm_num : (0 : ℝ) < 1))
  have hb := ((hn'.and hL').and hsmall).mono fun N hN =>
    probability_firstDerivative_zero_le hN.1.1 hN.1.2 hc0 ha hnet hnet2 ht hN.2
      (χ N) (u N) (v N) (hu N) (hv N) (hχ N)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ?_
    (Filter.Eventually.of_forall fun _ => zero_le) hb
  have hspec : Tendsto (fun N => ENNReal.ofReal (2 * (LN N : ℝ) *
      ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N)) atTop (𝓝 0) := by
    have h1 := hq.const_mul 2
    simpa only [mul_assoc, mul_zero, ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal h1
  simpa using hspec.add (forward_tail_tendsto hn)

/-- A single joint statement rules out both a positive diagnostic and a zero denominator. -/
theorem firstBlock_lazy_joint {anet t c0 a H K : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t)
    (hc0 : 0 < c0) (ha : a ≠ 0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (nN LN : ℕ → ℕ) (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (hq : Tendsto (fun N => (LN N : ℝ) *
      ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) atTop (𝓝 0))
    (u v : (N : ℕ) → Vec (nN N))
    (χ : (N : ℕ) → (Idx (2 * LN N) (nN N) → ℝ) → ℝ)
    (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K)
    (hu0 : ∀ N, 0 < Stab.ms (u N)) (hv0 : ∀ N, 0 < nrm (v N))
    (hχ : ∀ N W, |χ N W| ≤ H) (hχ0 : ∀ N W, χ N W ≠ 0)
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * LN N) (nN N)
      {W | firstDerivative (c0 / LN N) a (χ N) (u N) (v N) W = 0 ∨
        ε ≤ firstLazyRatio (c0 / LN N) a (χ N) (u N) (v N) W}) atTop (𝓝 0) := by
  have hzero := probability_firstDerivative_zero_tendsto hnet hnet2 ht hc0 ha nN LN hn hL hq u v χ hu0 hv0 hχ0
  have hratio := probability_firstLazyRatio_tendsto (c0 := c0) (a := a) hK hH nN LN hn hL
    u v χ hu hv hu0 hχ ε hε
  have hsum := hzero.add hratio
  simp only [zero_add] at hsum
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Filter.Eventually.of_forall fun _ => zero_le) (Filter.Eventually.of_forall fun N => ?_)
  exact measure_union_le _ _

#print axioms probability_firstLazyRatio_tendsto
#print axioms probability_firstDerivative_zero_tendsto
#print axioms firstBlock_lazy_joint

end TensorEngine.BlockDepthTwo
