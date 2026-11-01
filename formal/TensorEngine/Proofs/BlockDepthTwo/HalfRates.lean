/- Explicit vanishing rates for the half-depth Gaussian interval event. -/
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Analysis.SpecialFunctions.Sqrt
import TensorEngine.Proofs.BlockDepthTwo.HalfIntervals

open Filter Topology

noncomputable section

namespace TensorEngine.BlockDepthTwo

lemma shifted_square_geometric_tendsto {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q < 1) :
    Tendsto (fun N : ℕ => ((N : ℝ) + 1) ^ 2 * q ^ N) atTop (𝓝 0) := by
  have h2 := tendsto_pow_const_mul_const_pow_of_lt_one 2 hq0 hq1
  have h1 := tendsto_self_mul_const_pow_of_lt_one hq0 hq1
  have h0 := tendsto_pow_atTop_nhds_zero_of_lt_one hq0 hq1
  convert h2.add ((h1.const_mul 2).add h0) using 1
  · funext N
    ring
  · simp

lemma five_exp_neg_four_lt_one : (5 : ℝ) * Real.exp (-4) < 1 := by
  have h5 : (5 : ℝ) < Real.exp 4 := by
    linarith [Real.add_one_lt_exp (by norm_num : (4 : ℝ) ≠ 0)]
  rw [Real.exp_neg]
  exact (mul_inv_lt_iff₀ (Real.exp_pos 4)).mpr (by simpa using h5)

lemma sqrt_joint_rate_tendsto {nN LN : ℕ → ℕ}
    (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop) (C : ℝ) :
    Tendsto (fun N => C / Real.sqrt ((nN N : ℝ) * (LN N : ℝ))) atTop (𝓝 0) := by
  have hnr : Tendsto (fun N => (nN N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hn
  have hLr : Tendsto (fun N => (LN N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hL
  exact (Real.tendsto_sqrt_atTop.comp (hnr.atTop_mul_atTop₀ hLr)).const_div_atTop C

lemma half_moment_rate_tendsto {nN LN : ℕ → ℕ}
    (hn : Tendsto nN atTop atTop) (hL : Tendsto LN atTop atTop) (C D : ℝ) :
    Tendsto (fun N => C / Real.sqrt (LN N) * Real.sqrt (D / (nN N : ℝ))) atTop (𝓝 0) := by
  have hnr : Tendsto (fun N => (nN N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hn
  have hLr : Tendsto (fun N => (LN N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop.comp hL
  have h1 := (Real.tendsto_sqrt_atTop.comp hLr).const_div_atTop C
  have h2 := (hnr.const_div_atTop D).sqrt
  simpa using h1.mul h2

lemma intervalTail_eight (c0 R : ℝ) (hc0 : 0 < c0) (hR : 0 < R) (N : ℕ)
    (hN : 4 * c0 * R ≤ (N : ℝ)) :
    intervalTail c0 R (8 * c0 * R) N N =
      ((N : ℝ) + 1) ^ 2 * (5 * Real.exp (-4)) ^ N := by
  have hmin : min ((8 * c0 * R) ^ 2 / 16) ((N : ℝ) * (8 * c0 * R) / 8) =
      (8 * c0 * R) ^ 2 / 16 := by
    apply min_eq_left
    nlinarith [mul_le_mul_of_nonneg_right hN (mul_pos hc0 hR).le]
  have he : -((N : ℝ) * ((8 * c0 * R) ^ 2 / 16)) / (c0 ^ 2 * R ^ 2) = (N : ℝ) * (-4) := by
    field_simp
    ring
  unfold intervalTail
  rw [hmin, he, Real.exp_nat_mul, mul_pow]
  ring

/-- A fixed interval threshold suffices on the concrete joint ray n = L; its tail is geometric. -/
theorem intervalTail_equal_ray_tendsto {c0 R : ℝ} (hc0 : 0 < c0) (hR : 0 < R) :
    Tendsto (fun N : ℕ => intervalTail c0 R (8 * c0 * R) N N) atTop (𝓝 0) := by
  have he : ∀ᶠ N : ℕ in atTop, intervalTail c0 R (8 * c0 * R) N N =
      ((N : ℝ) + 1) ^ 2 * (5 * Real.exp (-4)) ^ N :=
    (tendsto_natCast_atTop_atTop.eventually_ge_atTop (4 * c0 * R)).mono
      fun N hN => intervalTail_eight c0 R hc0 hR N hN
  exact (shifted_square_geometric_tendsto (by positivity) five_exp_neg_four_lt_one).congr' (he.mono fun _ h => h.symm)

lemma half_total_tail_equal_ray_tendsto {q c0 R : ℝ} (hq0 : 0 ≤ q) (hq1 : q < 1)
    (hc0 : 0 < c0) (hR : 0 < R) (C : ℝ) :
    Tendsto (fun N : ℕ => ENNReal.ofReal (2 * (N : ℝ) * q ^ N)
      + ENNReal.ofReal (intervalTail c0 R (8 * c0 * R) N N)
      + ENNReal.ofReal (C / Real.sqrt ((N : ℝ) * N))) atTop (𝓝 0) := by
  have hqN : Tendsto (fun N : ℕ => 2 * (N : ℝ) * q ^ N) atTop (𝓝 0) := by
    simpa only [mul_assoc, mul_zero] using
      (tendsto_self_mul_const_pow_of_lt_one hq0 hq1).const_mul 2
  have hi := intervalTail_equal_ray_tendsto hc0 hR
  have hr := sqrt_joint_rate_tendsto tendsto_id tendsto_id C
  simpa only [id_eq, ENNReal.ofReal_zero, zero_add, add_zero] using
    ((ENNReal.tendsto_ofReal hqN).add (ENNReal.tendsto_ofReal hi)).add (ENNReal.tendsto_ofReal hr)

#print axioms intervalTail_equal_ray_tendsto
#print axioms sqrt_joint_rate_tendsto

end TensorEngine.BlockDepthTwo
