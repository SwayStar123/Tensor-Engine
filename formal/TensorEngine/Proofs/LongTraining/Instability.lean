/- Superexponential sensitivity of the executed all-layer linear MLP on a
   structured initialization. This is not a claim about the iid Gaussian law. -/
import TensorEngine.Proofs.LongTraining.DurationBalanced

noncomputable section

namespace TensorEngine.LongTraining

open Filter Topology

private abbrev unstableOrbit (w : ℝ) (t : ℕ) : ℝ := balancedOrbit (fun _ => -1) 1 w t

/-- The example meets the rate theorem's six regularity assumptions with κ=1.
    Its output loss is the linear, unbounded-below function ℓ(f)=−f. -/
theorem instability_regularity :
    (∀ x y : ℝ, |id x - id y| ≤ 1 * |x - y|) ∧
    (∀ x y : ℝ, |(fun _ : ℝ => (1 : ℝ)) x - (fun _ : ℝ => (1 : ℝ)) y| ≤ 1 * |x - y|) ∧
    (∀ x y : ℝ, |(fun _ : ℝ => (-1 : ℝ)) x - (fun _ : ℝ => (-1 : ℝ)) y| ≤ 1 * |x - y|) ∧
    |id (0 : ℝ)| ≤ 1 ∧ (∀ x : ℝ, |(fun _ : ℝ => (1 : ℝ)) x| ≤ 1) ∧ |(-1 : ℝ)| ≤ 1 := by
  simp

private lemma unstable_succ (w : ℝ) (t : ℕ) :
    unstableOrbit w (t + 1) = unstableOrbit w t + unstableOrbit w t ^ 2 := by
  simp [unstableOrbit, balancedOrbit, balancedStep]

private lemma unstable_base (t : ℕ) : (2 : ℝ) ^ t ≤ unstableOrbit 1 t := by
  induction t with
  | zero => simp [unstableOrbit, balancedOrbit]
  | succ t ih =>
      have hone : (1 : ℝ) ≤ 2 ^ t := one_le_pow₀ (by norm_num)
      rw [unstable_succ, pow_succ]
      nlinarith

private lemma unstable_order {δ : ℝ} (hδ : 0 ≤ δ) (t : ℕ) :
    unstableOrbit 1 t ≤ unstableOrbit (1 + δ) t := by
  induction t with
  | zero => simpa [unstableOrbit, balancedOrbit] using hδ
  | succ t ih =>
      have hb := unstable_base t
      have hp : (0 : ℝ) ≤ 2 ^ t := by positivity
      rw [unstable_succ, unstable_succ]
      nlinarith

private lemma unstable_gap_step {δ : ℝ} (hδ : 0 ≤ δ) (t : ℕ) :
    (2 : ℝ) ^ (t + 1) * (unstableOrbit (1 + δ) t - unstableOrbit 1 t) ≤
      unstableOrbit (1 + δ) (t + 1) - unstableOrbit 1 (t + 1) := by
  have hb := unstable_base t
  have hu := unstable_order hδ t
  have hg : 0 ≤ unstableOrbit (1 + δ) t - unstableOrbit 1 t := sub_nonneg.mpr hu
  have hf : (2 : ℝ) ^ (t + 1) ≤ 1 + unstableOrbit (1 + δ) t + unstableOrbit 1 t := by
    rw [pow_succ]
    linarith
  have hm := mul_le_mul_of_nonneg_right hf hg
  rw [unstable_succ, unstable_succ]
  nlinarith

private lemma unstable_gap_mono {δ : ℝ} (hδ : 0 ≤ δ) (t : ℕ) :
    unstableOrbit (1 + δ) t - unstableOrbit 1 t ≤
      unstableOrbit (1 + δ) (t + 1) - unstableOrbit 1 (t + 1) := by
  have h := unstable_gap_step hδ t
  have hone : (1 : ℝ) ≤ 2 ^ (t + 1) := one_le_pow₀ (by norm_num)
  have hg := sub_nonneg.mpr (unstable_order hδ t)
  nlinarith

private lemma unstable_gap_even {δ : ℝ} (hδ : 0 ≤ δ) (k : ℕ) :
    δ * (2 : ℝ) ^ (k ^ 2) ≤ unstableOrbit (1 + δ) (2 * k) - unstableOrbit 1 (2 * k) := by
  induction k with
  | zero => simp [unstableOrbit, balancedOrbit]
  | succ k ih =>
      have hs := unstable_gap_step hδ (2 * k)
      have hm := unstable_gap_mono hδ (2 * k + 1)
      have hi := mul_le_mul_of_nonneg_left ih (show 0 ≤ (2 : ℝ) ^ (2 * k + 1) by positivity)
      have he : δ * (2 : ℝ) ^ ((k + 1) ^ 2) = (2 : ℝ) ^ (2 * k + 1) * (δ * 2 ^ (k ^ 2)) := by
        rw [show (k + 1) ^ 2 = (2 * k + 1) + k ^ 2 by ring, pow_add]
        ring
      rw [he, show 2 * (k + 1) = (2 * k + 1) + 1 by omega]
      exact hi.trans (hs.trans hm)

private lemma cube_gap_ge {u v : ℝ} (hv : 1 ≤ v) (hu : v ≤ u) : u - v ≤ |u ^ 3 - v ^ 3| := by
  have huv : 0 ≤ u - v := sub_nonneg.mpr hu
  have hv2 : 1 ≤ v ^ 2 := by nlinarith
  have hprod : 0 ≤ u * v := mul_nonneg (by linarith) (by linarith)
  have hfac : 1 ≤ u ^ 2 + u * v + v ^ 2 := by nlinarith [sq_nonneg u]
  have h := mul_le_mul_of_nonneg_left hfac huv
  have hpoly : u ^ 3 - v ^ 3 = (u - v) * (u ^ 2 + u * v + v ^ 2) := by ring
  rw [hpoly, abs_of_nonneg (by positivity)]
  nlinarith

private lemma continuous_unstableOrbit (t : ℕ) : Continuous (fun w => unstableOrbit w t) := by
  induction t with
  | zero => exact continuous_id
  | succ t ih =>
      simp only [unstable_succ]
      exact ih.add (ih.pow 2)

/-- This family does have a width limit at every fixed training time. -/
theorem structured_fixed_horizon_limit (t : ℕ) :
    Tendsto (fun n : ℕ => balancedOutput (fun _ => -1) 1 t n
      (1 + 1 / Real.sqrt n) t) atTop (𝓝 ((balancedOrbit (fun _ => -1) 1 1 t) ^ 3)) := by
  have hs : Tendsto (fun n : ℕ => 1 + 1 / Real.sqrt n) atTop (𝓝 1) := by
    simpa only [one_div, add_zero, Function.comp_def] using tendsto_const_nhds.add
      (tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop))
  have h := ((continuous_unstableOrbit t).continuousAt.tendsto.comp hs).pow 3
  apply h.congr'
  filter_upwards [eventually_ge_atTop 1] with n hn
  exact (balancedOutput_eq (by omega) _ _ _ _ _).symm

/-- The actual executed outputs amplify an initial state perturbation by at least
    2^(k²) in 2k steps, even though act, act' and loss derivative are Lipschitz. -/
theorem executed_superexponential_sensitivity {n : ℕ} (hn : 0 < n) {δ : ℝ}
    (hδ : 0 ≤ δ) (k : ℕ) :
    δ * (2 : ℝ) ^ (k ^ 2) ≤
      |balancedOutput (fun _ => -1) 1 (2 * k) n (1 + δ) (2 * k) -
        balancedOutput (fun _ => -1) 1 (2 * k) n 1 (2 * k)| := by
  rw [balancedOutput_eq hn, balancedOutput_eq hn]
  exact (unstable_gap_even hδ k).trans
    (cube_gap_ge ((one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)).trans (unstable_base (2 * k)))
      (unstable_order hδ (2 * k)))

/-- The same executed networks begin with output discrepancy at most 7/√n. -/
theorem executed_initial_separation_le {n : ℕ} (hn : 0 < n) (T : ℕ) :
    |balancedOutput (fun _ => -1) 1 T n (1 + 1 / Real.sqrt n) 0 -
      balancedOutput (fun _ => -1) 1 T n 1 0| ≤ 7 / Real.sqrt n := by
  have hs : 1 ≤ Real.sqrt (n : ℝ) :=
    (Real.le_sqrt (by norm_num) (by positivity)).2 (by exact_mod_cast hn)
  have hs0 : 0 < Real.sqrt (n : ℝ) := by linarith
  have hδ0 : 0 ≤ 1 / Real.sqrt (n : ℝ) := by positivity
  have hδ1 : 1 / Real.sqrt (n : ℝ) ≤ 1 := (div_le_one hs0).2 hs
  have hδ2 : (1 / Real.sqrt (n : ℝ)) ^ 2 ≤ 1 / Real.sqrt (n : ℝ) := by nlinarith
  have hδ3 : (1 / Real.sqrt (n : ℝ)) ^ 3 ≤ 1 / Real.sqrt (n : ℝ) := by
    have hm := mul_le_mul_of_nonneg_right hδ2 hδ0
    nlinarith
  rw [balancedOutput_eq hn, balancedOutput_eq hn]
  simp only [balancedOrbit, one_pow]
  rw [abs_of_nonneg (by nlinarith)]
  rw [show 7 / Real.sqrt (n : ℝ) = 7 * (1 / Real.sqrt (n : ℝ)) by ring]
  nlinarith

lemma sqrt_four_pow (m : ℕ) : Real.sqrt ((4 ^ m : ℕ) : ℝ) = (2 : ℝ) ^ m := by
  have he : ((4 ^ m : ℕ) : ℝ) = ((2 : ℝ) ^ m) ^ 2 := by
    push_cast
    rw [← pow_mul, Nat.mul_comm m 2, pow_mul]
    norm_num
  rw [he, Real.sqrt_sq (by positivity)]

/-- At width 4^(d k), a 1/√width perturbation still produces output error at least
    1 after 2k steps, for every k≥d. All three parameter groups train. -/
theorem executed_log_horizon_separation (d k : ℕ) (hdk : d ≤ k) :
    1 ≤ |balancedOutput (fun _ => -1) 1 (2 * k) (4 ^ (d * k))
        (1 + 1 / Real.sqrt ((4 ^ (d * k) : ℕ) : ℝ)) (2 * k) -
      balancedOutput (fun _ => -1) 1 (2 * k) (4 ^ (d * k)) 1 (2 * k)| := by
  have h := executed_superexponential_sensitivity
    (show 0 < 4 ^ (d * k) by positivity)
    (show 0 ≤ 1 / Real.sqrt ((4 ^ (d * k) : ℕ) : ℝ) by positivity) k
  refine le_trans ?_ h
  rw [sqrt_four_pow, one_div, ← div_eq_inv_mul]
  apply (le_div_iff₀ (by positivity)).2
  simp only [one_mul]
  exact pow_le_pow_right₀ (by norm_num) (by nlinarith : d * k ≤ k ^ 2)

/-- The preceding widths have exactly logarithmic horizons, with coefficient
    1/(d log 2), which can be made arbitrarily small by increasing d. -/
theorem logarithmic_ray_identity {d : ℕ} (hd : 0 < d) (k : ℕ) :
    (2 * k : ℝ) = Real.log ((4 ^ (d * k) : ℕ) : ℝ) / (d * Real.log 2) := by
  have hd0 : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  have hl0 : Real.log 2 ≠ 0 := ne_of_gt (Real.log_pos (by norm_num))
  have h4 : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ (2 : ℕ) by norm_num, Real.log_pow]
    norm_num
  push_cast
  rw [Real.log_pow, h4]
  push_cast
  field_simp

/-- The widths genuinely diverge and the corresponding executed output
    discrepancies fail to tend to zero along the logarithmic ray. -/
theorem executed_log_horizon_counterexample {d : ℕ} (hd : 0 < d) :
    Tendsto (fun k : ℕ => 4 ^ (d * k)) atTop atTop ∧
    ¬ Tendsto (fun k : ℕ =>
      |balancedOutput (fun _ => -1) 1 (2 * k) (4 ^ (d * k))
          (1 + 1 / Real.sqrt ((4 ^ (d * k) : ℕ) : ℝ)) (2 * k) -
        balancedOutput (fun _ => -1) 1 (2 * k) (4 ^ (d * k)) 1 (2 * k)|) atTop (𝓝 0) := by
  constructor
  · simpa only [← pow_mul] using
      (tendsto_pow_atTop_atTop_of_one_lt (one_lt_pow₀ (by norm_num : (1 : ℕ) < 4) hd.ne'))
  · intro h
    have he := (tendsto_order.1 h).2 1 zero_lt_one
    obtain ⟨k, hk, hlt⟩ := ((eventually_ge_atTop d).and he).exists
    exact not_le_of_gt hlt (executed_log_horizon_separation d k hk)

#print axioms executed_superexponential_sensitivity
#print axioms structured_fixed_horizon_limit
#print axioms executed_initial_separation_le
#print axioms executed_log_horizon_separation
#print axioms logarithmic_ray_identity
#print axioms executed_log_horizon_counterexample
#print axioms instability_regularity

end TensorEngine.LongTraining
