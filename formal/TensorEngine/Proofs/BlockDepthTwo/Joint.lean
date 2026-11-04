/- Joint width/depth limits for the executed finite-step block-product remainder. -/
import TensorEngine.Proofs.BlockDepthTwo.Probability
import Mathlib.Analysis.SpecificLimits.Normed

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

lemma sqrt_width_rate_tendsto {nN : ℕ → ℕ} (hn : Tendsto nN atTop atTop) (C D : ℝ) :
    Tendsto (fun N => C * Real.sqrt (D / (nN N : ℝ))) atTop (𝓝 0) := by
  have hnr : Tendsto (fun N => (nN N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hn
  simpa using ((hnr.const_div_atTop D).sqrt).const_mul C

lemma joint_tail_tendsto {nN LN : ℕ → ℕ} {q : ℝ} (hn : Tendsto nN atTop atTop)
    (hq : Tendsto (fun N => (LN N : ℝ) * q ^ nN N) atTop (𝓝 0)) (C D : ℝ) :
    Tendsto (fun N => ENNReal.ofReal (2 * (LN N : ℝ) * q ^ nN N)
      + ENNReal.ofReal (C * Real.sqrt (D / (nN N : ℝ)))) atTop (𝓝 0) := by
  have h1 : Tendsto (fun N => 2 * (LN N : ℝ) * q ^ nN N) atTop (𝓝 (0 : ℝ)) := by
    simpa only [mul_assoc, mul_zero] using hq.const_mul 2
  have h2 := sqrt_width_rate_tendsto hn C D
  simpa using (ENNReal.tendsto_ofReal h1).add (ENNReal.tendsto_ofReal h2)

lemma equal_width_depth_tail {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q < 1) :
    Tendsto (fun N : ℕ => (N : ℝ) * q ^ N) atTop (𝓝 0) :=
  tendsto_self_mul_const_pow_of_lt_one hq0 hq1

/-- At alpha = 1 the complete trained output and the blockwise linearized output agree
    in probability along every width/depth ray satisfying the Gaussian spectral tail condition. -/
theorem probability_gap_tendsto {anet t c0 a H K : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t)
    (hc0 : 0 ≤ c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (nN LN : ℕ → ℕ) (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (hq : Tendsto (fun N => (LN N : ℝ) *
      ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) atTop (𝓝 0))
    (u v : (N : ℕ) → Vec (nN N))
    (χ : (N : ℕ) → (Idx (2 * LN N) (nN N) → ℝ) → ℝ)
    (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K)
    (hχ : ∀ N W, |χ N W| ≤ H) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * LN N) (nN N)
      {W | ε ≤ outputGap (c0 / LN N) a (χ N) (u N) (v N) W}) atTop (𝓝 0) := by
  have hn' : ∀ᶠ N in atTop, 0 < nN N := hn.eventually_gt_atTop 0
  have hL' : ∀ᶠ N in atTop, 0 < LN N := hL.eventually_gt_atTop 0
  have hb := (hn'.and hL').mono fun N hN =>
    probability_gap_le (a := a) hN.1 hN.2 hc0 hK hH hnet hnet2 ht hε (χ N) (u N) (v N)
      (hu N) (hv N) (hχ N)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ?_
    (Filter.Eventually.of_forall fun _ => zero_le) hb
  exact joint_tail_tendsto hn hq
    (gapConstant c0 a H (t / (1 - 2 * anet)) K / ε)
    ((signalBound c0 (t / (1 - 2 * anet)) K) ^ 2 *
      (signalBound c0 (t / (1 - 2 * anet)) K) ^ 2)

#print axioms probability_gap_tendsto

/-- In particular, width and depth may grow together at the same rate. -/
theorem probability_gap_equal_ray {anet t c0 a H K : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t)
    (hq : (1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2)) < 1)
    (hc0 : 0 ≤ c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (u v : (N : ℕ) → Vec N)
    (χ : (N : ℕ) → (Idx (2 * N) N → ℝ) → ℝ)
    (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K)
    (hχ : ∀ N W, |χ N W| ≤ H) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * N) N
      {W | ε ≤ outputGap (c0 / N) a (χ N) (u N) (v N) W}) atTop (𝓝 0) := by
  exact probability_gap_tendsto hnet hnet2 ht hc0 hK hH id id tendsto_id tendsto_id
    (equal_width_depth_tail (by positivity) hq) u v χ hu hv hχ ε hε

#print axioms probability_gap_equal_ray

/-- Joint convergence for SGD defined by coordinate derivatives of the full executed scalar loss. -/
theorem actualSGD_probability_tendsto {anet t c0 η H K : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t)
    (hc0 : 0 ≤ c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (nN LN : ℕ → ℕ) (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (hq : Tendsto (fun N => (LN N : ℝ) *
      ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) atTop (𝓝 0))
    (ℓ : ℝ → ℝ) (hℓ : Differentiable ℝ ℓ) (hderiv : ∀ f, |deriv ℓ f| ≤ H)
    (u v : (N : ℕ) → Vec (nN N))
    (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * LN N) (nN N)
      {W | ε ≤ lossSGDGap c0 η ℓ (u N) (v N) W}) atTop (𝓝 0) := by
  have hn' : ∀ᶠ N in atTop, 0 < nN N := hn.eventually_gt_atTop 0
  have hL' : ∀ᶠ N in atTop, 0 < LN N := hL.eventually_gt_atTop 0
  have hb := (hn'.and hL').mono fun N hN =>
    actualSGD_probability_le (η := η) hN.1 hN.2 hc0 hK hH hnet hnet2 ht hε ℓ hℓ hderiv
      (u N) (v N) (hu N) (hv N)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ?_
    (Filter.Eventually.of_forall fun _ => zero_le) hb
  exact joint_tail_tendsto hn hq
    (gapConstant c0 (η * c0) H (t / (1 - 2 * anet)) K / ε)
    ((signalBound c0 (t / (1 - 2 * anet)) K) ^ 2 *
      (signalBound c0 (t / (1 - 2 * anet)) K) ^ 2)

/-- The derivative-defined SGD statement on the concrete joint ray n = L. -/
theorem actualSGD_probability_equal_ray {anet t c0 η H K : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t)
    (hq : (1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2)) < 1)
    (hc0 : 0 ≤ c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (ℓ : ℝ → ℝ) (hℓ : Differentiable ℝ ℓ) (hderiv : ∀ f, |deriv ℓ f| ≤ H)
    (u v : (N : ℕ) → Vec N)
    (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * N) N
      {W | ε ≤ lossSGDGap c0 η ℓ (u N) (v N) W}) atTop (𝓝 0) := by
  exact actualSGD_probability_tendsto hnet hnet2 ht hc0 hK hH id id tendsto_id tendsto_id
    (equal_width_depth_tail (by positivity) hq) ℓ hℓ hderiv u v hu hv ε hε

#print axioms actualSGD_probability_tendsto
#print axioms actualSGD_probability_equal_ray

end TensorEngine.BlockDepthTwo
