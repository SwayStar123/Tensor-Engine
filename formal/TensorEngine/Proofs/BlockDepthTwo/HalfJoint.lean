/- The finite block-product remainder vanishes at alpha = 1/2 on a joint growing ray. -/
import TensorEngine.Proofs.BlockDepthTwo.HalfProbability
import TensorEngine.Proofs.BlockDepthTwo.HalfRates

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

/-- Width and depth grow together; every probability rate follows from the finite Gaussian bound. -/
theorem half_probability_gap_equal_ray {anet t c0 η H K : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 < t)
    (hq : (1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2)) < 1)
    (hc0 : 0 < c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (u v : (N : ℕ) → Vec N)
    (χ : (N : ℕ) → (Idx (2 * N) N → ℝ) → ℝ)
    (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K)
    (hχ : ∀ N W, |χ N W| ≤ H) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * N) N
      {W | ε ≤ outputGap (c0 / Real.sqrt N) (η * c0 / Real.sqrt N) (χ N) (u N) (v N) W})
      atTop (𝓝 0) := by
  let R := t / (1 - 2 * anet)
  let M := intervalGain c0 R (8 * c0 * R)
  have hR : 0 < R := div_pos ht (by linarith)
  have hN : ∀ᶠ N : ℕ in atTop, 0 < N := eventually_gt_atTop 0
  have hb := hN.mono fun N hN =>
    half_probability_gap_le (c0 := c0) (η := η) (anet := anet) (t := t) (s := 8 * c0 * R)
      hN hN hc0 hK hH hnet hnet2 ht (by positivity) hε (χ N) (u N) (v N) (hu N) (hv N) (hχ N)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ?_
    (Eventually.of_forall fun _ => zero_le) hb
  exact half_total_tail_equal_ray_tendsto (by positivity) hq hc0 hR
    (halfGapConstant c0 η H R M K * Real.sqrt (K ^ 4 * Real.exp (c0 ^ 2)) / ε)

#print axioms half_probability_gap_equal_ray

/-- At alpha = 1/2, the output gap after one coordinate-gradient SGD step tends to zero along n = L. -/
theorem half_actualSGD_probability_equal_ray {anet t c0 η H K : ℝ}
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 < t)
    (hq : (1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2)) < 1)
    (hc0 : 0 < c0) (hK : 0 ≤ K) (hH : 0 ≤ H)
    (ℓ : ℝ → ℝ) (hℓ : Differentiable ℝ ℓ) (hderiv : ∀ f, |deriv ℓ f| ≤ H)
    (u v : (N : ℕ) → Vec N)
    (hu : ∀ N, nrm (u N) ≤ K) (hv : ∀ N, nrm (v N) ≤ K) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => matsLaw (2 * N) N
      {W | ε ≤ halfLossSGDGap c0 η ℓ (u N) (v N) W}) atTop (𝓝 0) := by
  have he : ∀ N W, halfLossSGDGap c0 η ℓ (u N) (v N) W =
      outputGap (c0 / Real.sqrt N) (η * c0 / Real.sqrt N)
        (fun W => deriv ℓ (netOut (c0 / Real.sqrt N) N (gaussA W) (gaussB W) (u N) (v N)))
        (u N) (v N) W :=
    fun N W => halfLossSGDGap_eq_outputGap c0 η ℓ (u N) (v N) W (hℓ _)
  simp only [he]
  exact half_probability_gap_equal_ray hnet hnet2 ht hq hc0 hK hH u v _ hu hv (fun N W => hderiv _) ε hε

#print axioms half_actualSGD_probability_equal_ray

end TensorEngine.BlockDepthTwo
