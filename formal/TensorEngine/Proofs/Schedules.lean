/- Proofs of the generated claim statements of area Schedules (`TensorEngine/Generated/Schedules.lean`, generated
   from `tensor_engine/claims/schedules.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Schedules.lean` checks they use no
   `sorry`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Chebyshev
import TensorEngine.Proofs.SchedulesNoise
import TensorEngine.Proofs.SchedulesWd

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-! ### sde.py: the iso-horizon exponent algebra -/

theorem sde_steps_identity_holds : sde_steps_identity := by
  intro B D hB
  field_simp

theorem sde_steps_scaling_holds : sde_steps_scaling := by
  intro N b d hN
  rw [← Real.rpow_sub hN]
  congr 1
  ring

theorem sde_gradient_noise_identity_holds : sde_gradient_noise_identity := by
  intro Ω _ _ n s ξ hn hL2 hind hmean hvar
  have h := second_moment_weighted n s ξ (fun _ => ((n : ℝ))⁻¹) hL2 hind hmean hvar
  have hint : ∀ ω, (((n : ℝ))⁻¹ * ∑ j, ξ j ω) ^ 2 = (∑ j, ξ j ω * ((n : ℝ))⁻¹) ^ 2 := by
    intro ω
    rw [← Finset.sum_mul, mul_comm]
  simp_rw [hint]
  rw [h]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have : (n : ℝ) ≠ 0 := by positivity
  field_simp

theorem sde_gradient_noise_scaling_holds : sde_gradient_noise_scaling := by
  intro N s b hN
  have h : Real.sqrt (N ^ b) = N ^ (b / 2) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le]
    congr 1
    ring
  rw [Real.sqrt_div (sq_nonneg s), Real.sqrt_sq_eq_abs, h, div_eq_mul_inv, ← Real.rpow_neg hN.le]
  congr 2
  ring

theorem sde_moment_candidate_identity_holds : sde_moment_candidate_identity := by
  intro s n hs hn
  rw [Real.sqrt_div (sq_nonneg s), Real.sqrt_sq hs]

theorem sde_moment_candidate_scaling_holds : sde_moment_candidate_scaling := by
  intro N s n hN
  rw [Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le, ← Real.rpow_sub hN]
  congr 1
  ring

theorem sde_transform_response_identity_holds : sde_transform_response_identity := by
  intro x y
  rw [Real.exp_add]

theorem sde_transform_response_scaling_holds : sde_transform_response_scaling := by
  intro N x y hN
  rw [← Real.rpow_add hN]
  congr 1
  ring

theorem sde_fixed_mean_response_identity_holds : sde_fixed_mean_response_identity := by
  intro A b q
  ring

theorem sde_fixed_mean_response_scaling_holds : sde_fixed_mean_response_scaling := by
  intro N A r hN
  rw [← Real.rpow_add hN]
  congr 1
  ring

theorem sde_fixed_integrated_covariance_identity_holds : sde_fixed_integrated_covariance_identity := by
  intro q b
  ring

theorem sde_fixed_integrated_covariance_scaling_holds : sde_fixed_integrated_covariance_scaling := by
  intro N x hN
  rw [rpow_sq_eq hN]

theorem sde_fixed_matching_identity_holds : sde_fixed_matching_identity := by
  unfold sde_fixed_matching_identity
  intro m Gamma h
  constructor <;> intro h <;> linarith

theorem sde_fixed_matching_scaling_holds : sde_fixed_matching_scaling := by
  intro N m g hN
  simp only [rpow_sq_eq hN, ← Real.rpow_sub hN]
  congr 1
  ring

theorem sde_horizon_response_identity_holds : sde_horizon_response_identity := by
  intro a b c h e l rho M V gamma1 gamma2 theta ha hb hg1 hg2 hV
  have hsqrt : Real.sqrt (b ^ 2 * V / gamma2) = b * Real.sqrt (V / gamma2) := by
    rw [mul_div_assoc, Real.sqrt_mul (sq_nonneg b), Real.sqrt_sq hb.le]
  rw [hsqrt]
  field_simp

theorem sde_horizon_response_scaling_holds : sde_horizon_response_scaling := by
  intro N h r hN
  rw [← Real.rpow_sub hN]
  congr 1
  ring

theorem sde_step_rms_identity_holds : sde_step_rms_identity := by
  intro l x y
  rw [Real.exp_add, Real.exp_add]
  ring

theorem sde_step_rms_scaling_holds : sde_step_rms_scaling := by
  intro N l x y hN
  rw [← Real.rpow_add hN, ← Real.rpow_add hN]
  congr 1
  ring

theorem sde_step_diffusion_identity_holds : sde_step_diffusion_identity := by
  have gain : ∀ (a c r : ℝ), |r| < 1 → a + ∑' k : ℕ, c * r ^ (k + 1) = a + c * r / (1 - r) := by
    intro a c r hr
    have h1 : (1 : ℝ) - r ≠ 0 := by
      have := (abs_lt.mp hr).2
      linarith
    have hs : ∑' k : ℕ, c * r ^ (k + 1) = c * r * ∑' k : ℕ, r ^ k := by
      rw [← tsum_mul_left]
      congr 1
      ext k
      ring
    rw [hs, tsum_geometric_of_abs_lt_one hr]
    field_simp
  refine ⟨gain, ?_, ?_⟩
  · intro β h0 h1
    have hr : |β| < 1 := by
      rw [abs_lt]
      constructor <;> linarith
    rw [gain _ _ _ hr]
    have : (1 : ℝ) - β ≠ 0 := by linarith
    field_simp
    ring
  · intro β h0 h1
    have hr : |β| < 1 := by
      rw [abs_lt]
      constructor <;> linarith
    rw [gain _ _ _ hr]
    have : (1 : ℝ) - β ≠ 0 := by linarith
    field_simp
    ring

theorem sde_step_diffusion_scaling_holds : sde_step_diffusion_scaling := by
  intro N l r g hN
  rw [← Real.rpow_add hN, ← Real.rpow_add hN]
  congr 1
  ring

-- the partial sum of a + c r + ... + c r^(k-1) is S = 1 + r + ... + r^(k-1) between its two coefficients, and
-- r^k (1 + k (1 - r)) <= 1 puts S within a factor 2 of min(k, 1 / (1 - r))
theorem sde_filter_partial_sum_identity_holds : sde_filter_partial_sum_identity := by
  intro a c r k ha hc h0 h1 hk
  obtain ⟨n, rfl⟩ : ∃ n, k = n + 1 := ⟨k - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  have hb : 0 < 1 - r := by linarith
  set S := ∑ j ∈ Finset.range (n + 1), r ^ j with hS
  -- the partial sum is a + c (S - 1)
  have hP : a + ∑ j ∈ Finset.range n, c * r ^ (j + 1) = a + c * (S - 1) := by
    rw [hS, Finset.sum_range_succ', pow_zero, ← Finset.mul_sum]
    ring
  have hG : S * (1 - r) = 1 - r ^ (n + 1) := by
    have := geom_sum_mul r (n + 1)
    rw [← hS] at this
    linarith
  have hS1 : 1 ≤ S := by
    rw [hS, Finset.sum_range_succ', pow_zero]
    have : 0 ≤ ∑ j ∈ Finset.range n, r ^ (j + 1) := Finset.sum_nonneg (fun j _ => pow_nonneg h0 _)
    linarith
  -- r^m (1 + m (1 - r)) ≤ 1
  have hbern : ∀ m : ℕ, r ^ m * (1 + m * (1 - r)) ≤ 1 := by
    intro m
    induction m with
    | zero => simp
    | succ m ih =>
      push_cast
      have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m
      have hrm : 0 ≤ r ^ m := pow_nonneg h0 m
      have step : r * (1 + (m + 1) * (1 - r)) ≤ 1 + m * (1 - r) := by
        have : 1 + m * (1 - r) - r * (1 + (m + 1) * (1 - r)) = (m + 1) * (1 - r) ^ 2 := by ring
        nlinarith [sq_nonneg (1 - r)]
      calc r ^ (m + 1) * (1 + (m + 1) * (1 - r)) = r ^ m * (r * (1 + (m + 1) * (1 - r))) := by ring
        _ ≤ r ^ m * (1 + m * (1 - r)) := mul_le_mul_of_nonneg_left step hrm
        _ ≤ 1 := ih
  set K : ℝ := ((n + 1 : ℕ) : ℝ) with hK
  have hKpos : 0 < K := by rw [hK]; positivity
  -- min (n + 1) (1 / (1 - r)) / 2 ≤ S ≤ min (n + 1) (1 / (1 - r))
  have hup : S ≤ min K (1 / (1 - r)) := by
    apply le_min
    · have := Finset.sum_le_card_nsmul (Finset.range (n + 1)) (fun j => r ^ j) 1
        (fun j _ => pow_le_one₀ h0 h1.le)
      simpa [hS, hK] using this
    · rw [le_div_iff₀ hb, hG]
      have := pow_nonneg h0 (n + 1)
      linarith
  have hlow : min K (1 / (1 - r)) / 2 ≤ S := by
    have hB := hbern (n + 1)
    rw [← hK] at hB
    have hD : 0 < 1 + K * (1 - r) := by positivity
    -- S (1 + K (1 - r)) ≥ K
    have hSK : K ≤ S * (1 + K * (1 - r)) := by nlinarith [hG, hB]
    rcases le_total (K * (1 - r)) 1 with hsmall | hbig
    · calc min K (1 / (1 - r)) / 2 ≤ K / 2 := by gcongr; exact min_le_left _ _
        _ ≤ S := by nlinarith
    · calc min K (1 / (1 - r)) / 2 ≤ 1 / (1 - r) / 2 := by gcongr; exact min_le_right _ _
        _ ≤ S := by
          rw [div_div, div_le_iff₀ (by positivity)]
          nlinarith
  have hm0 : 0 ≤ min K (1 / (1 - r)) := le_min hKpos.le (by positivity)
  rw [hP]
  constructor
  · calc min a c * min K (1 / (1 - r)) / 2 = min a c * (min K (1 / (1 - r)) / 2) := by ring
      _ ≤ min a c * S := mul_le_mul_of_nonneg_left hlow (le_min ha hc)
      _ ≤ a + c * (S - 1) := by nlinarith [min_le_left a c, min_le_right a c]
  · calc a + c * (S - 1) ≤ max a c * S := by nlinarith [le_max_left a c, le_max_right a c]
      _ ≤ max a c * min K (1 / (1 - r)) := mul_le_mul_of_nonneg_left hup (ha.trans (le_max_left a c))

theorem sde_filter_partial_sum_scaling_holds : sde_filter_partial_sum_scaling := by
  intro N c v hN
  rw [← Real.rpow_sub hN]
  congr 1
  ring

theorem sde_beta_clock_identity_holds : sde_beta_clock_identity := by
  refine ⟨fun lam r r' hr => ?_, fun lam a K K' hK hK' => ?_⟩
  · rw [← Real.exp_mul]
    congr 1
    field_simp
  · have h1 : 0 < K ^ a := Real.rpow_pos_of_pos hK a
    have h2 : 0 < K' ^ a := Real.rpow_pos_of_pos hK' a
    rw [← Real.exp_mul, Real.div_rpow hK.le hK'.le, Real.rpow_neg hK.le, Real.rpow_neg hK'.le]
    congr 1
    field_simp

theorem sde_beta_clock_scaling_holds : sde_beta_clock_scaling := by
  intro N c _
  rw [one_mul]

theorem sde_filtered_noise_identity_holds : sde_filtered_noise_identity := by
  intro β k h0 h1 hk
  have hbk : β ^ k < 1 := pow_lt_one₀ h0 h1 hk.ne'
  have hS : 0 < 1 - β ^ k := by linarith
  have hb : 0 < 1 - β := by linarith
  -- G (1 - β) = 1 - β^k for the geometric sum G
  have hG : (∑ j ∈ Finset.range k, β ^ j) * (1 - β) = 1 - β ^ k := by
    have := geom_sum_mul β k
    linarith
  have hG2 : (∑ j ∈ Finset.range k, (β ^ 2) ^ j) * (1 - β ^ 2) = (1 - β ^ k) * (1 + β ^ k) := by
    have := geom_sum_mul (β ^ 2) k
    rw [← pow_mul, mul_comm 2 k, pow_mul] at this
    nlinarith [this]
  have hGpos : 0 < ∑ j ∈ Finset.range k, β ^ j := by
    have := hG
    nlinarith
  set w : ℕ → ℝ := fun j => (1 - β) * β ^ j / (1 - β ^ k) with hw
  have hsum : ∑ j ∈ Finset.range k, w j = 1 := by
    simp only [hw, ← Finset.sum_div, ← Finset.mul_sum]
    rw [div_eq_one_iff_eq hS.ne', mul_comm, hG]
  have hsq : ∑ j ∈ Finset.range k, w j ^ 2
      = (1 - β) * (1 + β ^ k) / ((1 + β) * (1 - β ^ k)) := by
    have h : ∀ j, w j ^ 2 = (1 - β) ^ 2 / (1 - β ^ k) ^ 2 * (β ^ 2) ^ j := by
      intro j
      simp only [hw]
      rw [div_pow, mul_pow, ← pow_mul, ← pow_mul, mul_comm j 2]
      ring
    simp only [h, ← Finset.mul_sum]
    have h1b : 0 < 1 + β := by linarith
    have hden : (1 - β ^ 2) = (1 - β) * (1 + β) := by ring
    have hH : ∑ j ∈ Finset.range k, (β ^ 2) ^ j = (1 - β ^ k) * (1 + β ^ k) / ((1 - β) * (1 + β)) := by
      rw [eq_div_iff (by positivity), ← hden, hG2]
    rw [hH]
    field_simp
  have hw0 : ∀ j ∈ Finset.range k, 0 ≤ w j ∧ w j ≤ (1 - β) / (1 - β ^ k) := by
    intro j _
    simp only [hw]
    refine ⟨by positivity, ?_⟩
    apply div_le_div_of_nonneg_right _ hS.le
    exact mul_le_of_le_one_right hb.le (pow_le_one₀ h0 h1.le)
  refine ⟨hsum, ?_, ?_⟩
  · apply max_le
    · -- Cauchy–Schwarz: 1 = (∑ w)^2 ≤ k ∑ w^2
      have cs := sq_sum_le_card_mul_sum_sq (s := Finset.range k) (f := w)
      rw [hsum, Finset.card_range] at cs
      have hk' : (0 : ℝ) < k := by exact_mod_cast hk
      rw [div_le_iff₀ hk']
      linarith
    · rw [hsq]
      have h1b : 0 < 1 + β := by linarith
      rw [le_div_iff₀ (by positivity)]
      nlinarith [pow_nonneg h0 k, mul_pos hb hS]
  · -- ∑ w^2 ≤ (max w) ∑ w = (1 - β) / (1 - β^k) = 1 / G ≤ 2 max (1/k) (1 - β)
    have hle : ∑ j ∈ Finset.range k, w j ^ 2 ≤ (1 - β) / (1 - β ^ k) := by
      calc ∑ j ∈ Finset.range k, w j ^ 2 ≤ ∑ j ∈ Finset.range k, (1 - β) / (1 - β ^ k) * w j := by
            apply Finset.sum_le_sum
            intro j hj
            obtain ⟨a, b⟩ := hw0 j hj
            nlinarith
        _ = (1 - β) / (1 - β ^ k) := by rw [← Finset.mul_sum, hsum, mul_one]
    refine hle.trans ?_
    rcases le_or_gt (1 / 2) (β ^ k) with hbig | hsmall
    · -- every β^j ≥ β^k ≥ 1/2, so G ≥ k/2
      have hGk : (k : ℝ) / 2 ≤ ∑ j ∈ Finset.range k, β ^ j := by
        have : ∀ j ∈ Finset.range k, (1 : ℝ) / 2 ≤ β ^ j := by
          intro j hj
          exact hbig.trans (pow_le_pow_of_le_one h0 h1.le (Finset.mem_range.mp hj).le)
        have := Finset.card_nsmul_le_sum (Finset.range k) (fun j => β ^ j) (1 / 2) this
        simp only [Finset.card_range, nsmul_eq_mul] at this
        linarith
      have hk' : (0 : ℝ) < k := by exact_mod_cast hk
      have : (1 - β) / (1 - β ^ k) = 1 / ∑ j ∈ Finset.range k, β ^ j := by
        rw [← hG]
        field_simp
      rw [this]
      calc 1 / ∑ j ∈ Finset.range k, β ^ j ≤ 1 / ((k : ℝ) / 2) :=
            one_div_le_one_div_of_le (by positivity) hGk
        _ = 2 * (1 / (k : ℝ)) := by ring
        _ ≤ 2 * max (1 / (k : ℝ)) (1 - β) := by gcongr; exact le_max_left _ _
    · have : (1 - β) / (1 - β ^ k) ≤ 2 * (1 - β) := by
        rw [div_le_iff₀ hS]
        nlinarith
      exact this.trans (by gcongr; exact le_max_right _ _)

theorem sde_filtered_noise_scaling_holds : sde_filtered_noise_scaling := by
  intro N n v hN
  rw [← Real.rpow_natCast (N ^ n) 2, ← Real.rpow_mul hN.le, ← Real.rpow_add hN, Real.sqrt_eq_rpow,
    ← Real.rpow_mul hN.le]
  congr 1
  push_cast
  ring

/-! ### sde.py: McCandlish et al.'s gradient noise scale (proofs in `Proofs/SchedulesNoise.lean`) -/

theorem gradient_noise_scale_identity_holds : gradient_noise_scale_identity := SchedNoise.identity

theorem gradient_noise_scale_scaling_holds : gradient_noise_scale_scaling := SchedNoise.scaling

/-! ### calculus.py: weight decay from the equilibrium radius (proofs in `Proofs/SchedulesWd.lean`) -/

theorem weight_decay_equilibrium_identity_holds : weight_decay_equilibrium_identity := SchedWd.identity

theorem weight_decay_equilibrium_scaling_holds : weight_decay_equilibrium_scaling := SchedWd.scaling

end TensorEngine
