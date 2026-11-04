/- The alpha-half finite SGD error along arbitrary admissible joint width/depth rays. -/
import TensorEngine.Proofs.BlockDepthTwo.HalfProbability
import TensorEngine.Proofs.BlockDepthTwo.HalfRates

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

lemma intervalTail_eight_width (c0 R : ℝ) (hc0 : 0 < c0) (hR : 0 < R) (L n : ℕ)
    (hL : 4 * c0 * R ≤ (L : ℝ)) :
    intervalTail c0 R (8 * c0 * R) L n =
      ((L : ℝ) + 1) ^ 2 * (5 * Real.exp (-4)) ^ n := by
  have hmin : min ((8 * c0 * R) ^ 2 / 16) ((L : ℝ) * (8 * c0 * R) / 8) =
      (8 * c0 * R) ^ 2 / 16 := by
    apply min_eq_left
    nlinarith [mul_le_mul_of_nonneg_right hL (mul_pos hc0 hR).le]
  have he : -((n : ℝ) * ((8 * c0 * R) ^ 2 / 16)) / (c0 ^ 2 * R ^ 2) = (n : ℝ) * (-4) := by
    field_simp
    ring
  unfold intervalTail
  rw [hmin, he, Real.exp_nat_mul, mul_pow]
  ring

/-- A fixed interval threshold works whenever the depth-squared Gaussian net tail vanishes. -/
lemma intervalTail_joint_tendsto {nN LN : ℕ → ℕ} {c0 R : ℝ}
    (hc0 : 0 < c0) (hR : 0 < R) (hL : Tendsto LN atTop atTop)
    (hq : Tendsto (fun N => (LN N : ℝ) ^ 2 * (5 * Real.exp (-4)) ^ nN N) atTop (𝓝 0)) :
    Tendsto (fun N => intervalTail c0 R (8 * c0 * R) (LN N) (nN N)) atTop (𝓝 0) := by
  have hLr : Tendsto (fun N => (LN N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hL
  have hlarge := (hLr.eventually_ge_atTop (4 * c0 * R)).and (hLr.eventually_ge_atTop 1)
  have hb : ∀ᶠ N in atTop, intervalTail c0 R (8 * c0 * R) (LN N) (nN N)
      ≤ 4 * ((LN N : ℝ) ^ 2 * (5 * Real.exp (-4)) ^ nN N) := hlarge.mono fun N hN => by
    rw [intervalTail_eight_width c0 R hc0 hR _ _ hN.1]
    have hsq : ((LN N : ℝ) + 1) ^ 2 ≤ 4 * (LN N : ℝ) ^ 2 := by nlinarith [hN.2]
    calc ((LN N : ℝ) + 1) ^ 2 * (5 * Real.exp (-4)) ^ nN N
        ≤ (4 * (LN N : ℝ) ^ 2) * (5 * Real.exp (-4)) ^ nN N :=
          mul_le_mul_of_nonneg_right hsq (by positivity)
      _ = _ := by ring
  have ht : Tendsto (fun N => 4 * ((LN N : ℝ) ^ 2 * (5 * Real.exp (-4)) ^ nN N)) atTop (𝓝 0) := by
    simpa only [mul_zero] using hq.const_mul 4
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (Eventually.of_forall fun N => by unfold intervalTail; positivity) hb

lemma half_total_tail_joint_tendsto {nN LN : ℕ → ℕ} {q c0 R : ℝ}
    (hc0 : 0 < c0) (hR : 0 < R) (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (hspectral : Tendsto (fun N => (LN N : ℝ) * q ^ nN N) atTop (𝓝 0))
    (hinterval : Tendsto (fun N => (LN N : ℝ) ^ 2 * (5 * Real.exp (-4)) ^ nN N) atTop (𝓝 0))
    (C : ℝ) :
    Tendsto (fun N => ENNReal.ofReal (2 * (LN N : ℝ) * q ^ nN N)
      + ENNReal.ofReal (intervalTail c0 R (8 * c0 * R) (LN N) (nN N))
      + ENNReal.ofReal (C / Real.sqrt ((nN N : ℝ) * (LN N : ℝ)))) atTop (𝓝 0) := by
  have hspec : Tendsto (fun N => 2 * (LN N : ℝ) * q ^ nN N) atTop (𝓝 0) := by
    simpa only [mul_assoc, mul_zero] using hspectral.const_mul 2
  have hint := intervalTail_joint_tendsto hc0 hR hL hinterval
  have hmom := sqrt_joint_rate_tendsto hn hL C
  simpa only [ENNReal.ofReal_zero, zero_add, add_zero] using
    ((ENNReal.tendsto_ofReal hspec).add (ENNReal.tendsto_ofReal hint)).add (ENNReal.tendsto_ofReal hmom)

/-- Every joint ray satisfying the two explicit Gaussian net entropy bounds has a vanishing finite-step gap. -/
theorem half_probability_gap_joint {anet t c0 η H K : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 < t)
    (hc0 : 0 < c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (nN LN : ℕ → ℕ) (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop)
    (hspectral : Tendsto (fun N => (LN N : ℝ) *
      ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) atTop (𝓝 0))
    (hinterval : Tendsto (fun N => (LN N : ℝ) ^ 2 * (5 * Real.exp (-4)) ^ nN N) atTop (𝓝 0))
    (u v : (N : ℕ) → Vec (nN N))
    (χ : (N : ℕ) → (Idx (2 * LN N) (nN N) → ℝ) → ℝ)
    (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K)
    (hχ : ∀ N W, |χ N W| ≤ H) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * LN N) (nN N)
      {W | ε ≤ outputGap (c0 / Real.sqrt (LN N)) (η * c0 / Real.sqrt (LN N)) (χ N) (u N) (v N) W})
      atTop (𝓝 0) := by
  let R := t / (1 - 2 * anet)
  let M := intervalGain c0 R (8 * c0 * R)
  have hR : 0 < R := div_pos ht (by linarith)
  have hn' : ∀ᶠ N in atTop, 0 < nN N := hn.eventually_gt_atTop 0
  have hL' : ∀ᶠ N in atTop, 0 < LN N := hL.eventually_gt_atTop 0
  have hb := (hn'.and hL').mono fun N hN =>
    half_probability_gap_le (c0 := c0) (η := η) (anet := anet) (t := t) (s := 8 * c0 * R)
      hN.1 hN.2 hc0 hK hH hnet hnet2 ht (by positivity) hε (χ N) (u N) (v N) (hu N) (hv N) (hχ N)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ?_
    (Eventually.of_forall fun _ => zero_le) hb
  exact half_total_tail_joint_tendsto hc0 hR hn hL hspectral hinterval
    (halfGapConstant c0 η H R M K * Real.sqrt (K ^ 4 * Real.exp (c0 ^ 2)) / ε)

/-- Coordinate-derivative SGD itself converges to its blockwise linearization on the same general joint rays. -/
theorem half_actualSGD_probability_joint {anet t c0 η H K : ℝ}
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
      {W | ε ≤ halfLossSGDGap c0 η ℓ (u N) (v N) W}) atTop (𝓝 0) := by
  have he : ∀ N W, halfLossSGDGap (L := LN N) c0 η ℓ (u N) (v N) W =
      outputGap (c0 / Real.sqrt (LN N)) (η * c0 / Real.sqrt (LN N))
        (fun W => deriv ℓ (netOut (c0 / Real.sqrt (LN N)) (LN N) (gaussA W) (gaussB W) (u N) (v N)))
        (u N) (v N) W := fun N W => halfLossSGDGap_eq_outputGap c0 η ℓ (u N) (v N) W (hℓ _)
  simp only [he]
  exact half_probability_gap_joint hnet hnet2 ht hc0 hK hH nN LN hn hL hspectral hinterval u v _ hu hv
    (fun N W => hderiv _) ε hε

#print axioms half_probability_gap_joint
#print axioms half_actualSGD_probability_joint

end TensorEngine.BlockDepthTwo
