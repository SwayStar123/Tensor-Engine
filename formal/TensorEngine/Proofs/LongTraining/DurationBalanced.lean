/- Joint duration limits and a duration obstruction for the executed all-layer balanced MLP. -/
import TensorEngine.Proofs.LongTraining.BalancedExec
import TensorEngine.Proofs.LongTraining.DurationPower

open Filter

noncomputable section

namespace TensorEngine.LongTraining

open Programs.GenX

/-- The actual `tState` network output on the explicit balanced raw matrices. -/
def balancedOutput (dl : ℝ → ℝ) (η : ℝ) (T n : ℕ) (w : ℝ) (t : ℕ) : ℝ :=
  netOut id (tState id (fun _ => 1) dl η T (balancedWs T n w) t).2.1
    (tState id (fun _ => 1) dl η T (balancedWs T n w) t).1
    (tState id (fun _ => 1) dl η T (balancedWs T n w) t).2.2 ![1, 0]

lemma balancedOutput_eq {n : ℕ} (hn : 0 < n) (dl : ℝ → ℝ) (η w : ℝ) (T t : ℕ) :
    balancedOutput dl η T n w t = (balancedOrbit dl η w t) ^ 3 :=
  tState_balanced_out hn dl η w T t

/-- An explicit finite-width terminal error under the engine's square-root duration exponent.
    This is the structured balanced initialization, not iid Gaussian initialization. -/
theorem balanced_duration_terminal_bound {η w : ℝ} (hη : 0 ≤ η) (hη5 : η ≤ 1 / 5)
    (hw : w ∈ Set.Icc (9 / 10 : ℝ) 1) {T n : ℕ} (hT : 1 ≤ T) (hn : 0 < n) :
    |balancedOutput (fun f => f - 1) (η / Real.sqrt T) T n w T - 1| ≤
      (3 / 10 : ℝ) / (1 + η * Real.sqrt T) := by
  have hnT : (1 : ℝ) ≤ T := by exact_mod_cast hT
  have hs : 1 ≤ Real.sqrt T := (Real.le_sqrt (by norm_num) (by positivity)).2 (by simpa using hnT)
  have hs0 : 0 < Real.sqrt T := by linarith
  have hstep0 : 0 ≤ η / Real.sqrt T := div_nonneg hη hs0.le
  have hstep5 : η / Real.sqrt T ≤ 1 / 5 := (div_le_iff₀ hs0).2 (by nlinarith)
  have hw1 : |w - 1| ≤ 1 / 10 := by
    rw [abs_of_nonpos (by linarith [hw.2])]
    linarith [hw.1]
  have hq : 0 ≤ (1 - η / Real.sqrt T) ^ T := pow_nonneg (by linarith) _
  have h := balancedOrbit_cube_contract hstep0 hstep5 hw
    (show (1 : ℝ) ∈ Set.Icc (9 / 10 : ℝ) 1 by norm_num) T
  rw [balancedOrbit_one, one_pow] at h
  rw [balancedOutput_eq hn]
  calc
    _ ≤ 3 * ((1 - η / Real.sqrt T) ^ T * |w - 1|) := h
    _ ≤ (3 / 10 : ℝ) * (1 - η / Real.sqrt T) ^ T := by
      nlinarith [mul_le_mul_of_nonneg_left hw1 hq]
    _ ≤ (3 / 10 : ℝ) * (1 / (1 + η * Real.sqrt T)) :=
      mul_le_mul_of_nonneg_left (duration_contraction_bound hη (by linarith) hT) (by norm_num)
    _ = _ := by ring

/-- Joint width/duration convergence for the actual all-layer network, uniformly over its
    invariant family. The horizon may grow arbitrarily fast relative to width. -/
theorem balanced_duration_terminal_joint {η : ℝ} (hη : 0 < η) (hη5 : η ≤ 1 / 5)
    {N T : ℕ → ℕ} {w : ℕ → ℝ} (hN : ∀ k, 0 < N k)
    (hw : ∀ k, w k ∈ Set.Icc (9 / 10 : ℝ) 1) (hT : Tendsto T atTop atTop) :
    Tendsto (fun k => balancedOutput (fun f => f - 1) (η / Real.sqrt (T k))
      (T k) (N k) (w k) (T k)) atTop (nhds 1) := by
  have hs : Tendsto (fun k => Real.sqrt (T k : ℝ)) atTop atTop :=
    Real.tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop.comp hT)
  have hd : Tendsto (fun k => 1 + η * Real.sqrt (T k : ℝ)) atTop atTop :=
    tendsto_const_nhds.add_atTop (hs.const_mul_atTop hη)
  have hr : Tendsto (fun k => (3 / 10 : ℝ) / (1 + η * Real.sqrt (T k : ℝ))) atTop (nhds 0) := by
    simpa only [mul_zero, div_eq_mul_inv, Function.comp_def] using
      (tendsto_inv_atTop_zero.comp hd).const_mul (3 / 10 : ℝ)
  apply tendsto_iff_norm_sub_tendsto_zero.2
  simp only [Real.norm_eq_abs]
  apply squeeze_zero' (Filter.Eventually.of_forall fun _ => abs_nonneg _) _ hr
  filter_upwards [hT.eventually (eventually_ge_atTop 1)] with k hk
  exact balanced_duration_terminal_bound hη.le hη5 (hw k) hk (hN k)

lemma balancedOrbit_negative_gradient_lower {η : ℝ} (hη : 0 ≤ η) (t : ℕ) :
    1 + t * η ≤ balancedOrbit (fun _ => -1) η 1 t := by
  induction t with
  | zero => simp [balancedOrbit]
  | succ t ih =>
    have ht : 0 ≤ (t : ℝ) * η := by positivity
    have hw : 1 ≤ balancedOrbit (fun _ => -1) η 1 t := by linarith
    have hs : 1 ≤ (balancedOrbit (fun _ => -1) η 1 t) ^ 2 := by nlinarith
    have hm := mul_le_mul_of_nonneg_left hs hη
    simp only [balancedOrbit, balancedStep, Nat.cast_add, Nat.cast_one]
    nlinarith

/-- All layers train, but the duration schedule alone does not keep the terminal output finite. -/
theorem balanced_duration_unscaled_force_lower {η : ℝ} (hη : 0 ≤ η) {n : ℕ}
    (hn : 0 < n) (T : ℕ) :
    (1 + η * Real.sqrt T) ^ 3 ≤ balancedOutput (fun _ => -1) (η / Real.sqrt T) T n 1 T := by
  rw [balancedOutput_eq hn]
  have h := balancedOrbit_negative_gradient_lower (div_nonneg hη (Real.sqrt_nonneg (T : ℝ))) T
  have he : (T : ℝ) * (η / Real.sqrt T) = η * Real.sqrt T := by
    by_cases hT : T = 0
    · simp [hT]
    have hs : Real.sqrt (T : ℝ) ≠ 0 := Real.sqrt_ne_zero'.2 (by exact_mod_cast Nat.pos_of_ne_zero hT)
    field_simp
    rw [Real.sq_sqrt (by positivity : (0 : ℝ) ≤ T)]
    ring
  rw [he] at h
  exact pow_le_pow_left₀ (by positivity) h 3

/-- Divergence on every joint width/duration ray, for an explicit all-layer initialization and loss. -/
theorem balanced_duration_unscaled_force_diverges {η : ℝ} (hη : 0 < η) {N T : ℕ → ℕ}
    (hN : ∀ k, 0 < N k) (hT : Tendsto T atTop atTop) :
    Tendsto (fun k => balancedOutput (fun _ => -1) (η / Real.sqrt (T k)) (T k) (N k) 1 (T k))
      atTop atTop := by
  have hs : Tendsto (fun k => 1 + η * Real.sqrt (T k : ℝ)) atTop atTop :=
    tendsto_const_nhds.add_atTop
      ((Real.tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop.comp hT)).const_mul_atTop hη)
  apply tendsto_atTop_mono (fun k => ?_) hs
  have hl := balanced_duration_unscaled_force_lower hη.le (hN k) (T k)
  have hx : 1 ≤ 1 + η * Real.sqrt (T k : ℝ) :=
    le_add_of_nonneg_right (mul_nonneg hη.le (Real.sqrt_nonneg _))
  have hp : 1 + η * Real.sqrt (T k : ℝ) ≤ (1 + η * Real.sqrt (T k : ℝ)) ^ 3 := by
    exact le_self_pow₀ hx (by norm_num)
  exact hp.trans hl

#print axioms balanced_duration_unscaled_force_lower
#print axioms balanced_duration_unscaled_force_diverges
#print axioms balanced_duration_terminal_bound
#print axioms balanced_duration_terminal_joint

end TensorEngine.LongTraining
