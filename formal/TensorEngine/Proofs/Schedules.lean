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
  intro A γ f b pa pb
  ring

theorem sde_fixed_mean_response_scaling_holds : sde_fixed_mean_response_scaling := by
  intro N A g r f hN
  rw [← Real.rpow_add hN, ← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1
  ring

theorem sde_fixed_integrated_covariance_identity_holds : sde_fixed_integrated_covariance_identity :=
  ⟨fun _ _ => by ring, fun _ _ _ _ => by ring⟩

theorem sde_fixed_integrated_covariance_scaling_holds : sde_fixed_integrated_covariance_scaling := by
  intro N r v hN
  simp only [rpow_sq_eq hN, ← Real.rpow_sub hN]
  congr 1
  ring

theorem sde_fixed_matching_identity_holds : sde_fixed_matching_identity := by
  unfold sde_fixed_matching_identity
  intro m Gamma h
  constructor <;> intro h <;> linarith

theorem sde_fixed_matching_scaling_holds : sde_fixed_matching_scaling := by
  intro N m g hN
  simp only [rpow_sq_eq hN, ← Real.rpow_sub hN]
  congr 1
  ring

theorem horizon_sqrt_factor (b V g₂ : ℝ) :
    Real.sqrt (b ^ 2 * V / g₂) =
      b * (if b < 0 then -Real.sqrt (V / g₂) else Real.sqrt (V / g₂)) := by
  rw [mul_div_assoc, Real.sqrt_mul (sq_nonneg b), Real.sqrt_sq_eq_abs]
  by_cases hb : b < 0
  · rw [if_pos hb, abs_of_neg hb, neg_mul, mul_neg]
  · rw [if_neg hb, abs_of_nonneg (le_of_not_gt hb)]

theorem horizon_cancel_scale (a b x z y : ℝ) (ha : a ≠ 0) (hb : b ≠ 0) :
    (b / a) * ((a * x) / (b * z) + (a / b) * y) = x / z + y := by
  have hscale : (b / a) * (a / b) = 1 := by
    rw [div_mul_div_comm, mul_comm b a, div_self (mul_ne_zero ha hb)]
  have hquot : (a / b) * (x / z) = (a * x) / (b * z) := by rw [div_mul_div_comm]
  rw [← hquot, ← mul_add, ← mul_assoc, hscale, one_mul]

theorem horizon_adamw_total_division (a b c h e l rho M V gamma1 gamma2 theta : ℝ) :
    -(c * h * b / a) * rho *
        (((a * M / gamma1) / (Real.sqrt (b ^ 2 * V / gamma2) + e * b)) +
          (l * a / b) * theta) =
      (if a = 0 ∨ b = 0 then 0 else
        -c * h * rho *
          (((M / gamma1) /
            ((if b < 0 then -Real.sqrt (V / gamma2)
              else Real.sqrt (V / gamma2)) + e)) + l * theta)) := by
  by_cases ha : a = 0
  · simp [ha]
  by_cases hb : b = 0
  · simp [hb]
  rw [if_neg (not_or.mpr ⟨ha, hb⟩), horizon_sqrt_factor]
  let z := (if b < 0 then -Real.sqrt (V / gamma2) else Real.sqrt (V / gamma2)) + e
  have hden :
      b * (if b < 0 then -Real.sqrt (V / gamma2) else Real.sqrt (V / gamma2)) + e * b = b * z := by
    dsimp [z]
    ring
  rw [hden]
  calc
    _ = (-c * h * rho) * ((b / a) * ((a * (M / gamma1)) / (b * z) + (a / b) * (l * theta))) := by
      simp only [div_eq_mul_inv]
      ring
    _ = _ := by rw [horizon_cancel_scale a b (M / gamma1) z (l * theta) ha hb]

theorem sde_horizon_response_identity_holds : sde_horizon_response_identity := by
  constructor
  · intro lr K m dl
    constructor <;> intro h <;> linarith only [h]
  · intro lr K m Gamma dl
    constructor
    · rintro ⟨h1, h2⟩
      constructor <;> linarith only [h1, h2]
    · rintro ⟨h1, h2⟩
      constructor <;> linarith only [h1, h2]

theorem sde_horizon_response_scaling_holds : sde_horizon_response_scaling := by
  intro N h r dl hN
  rw [← Real.rpow_add hN, ← Real.rpow_sub hN]
  congr 1
  ring

theorem sde_decay_displacement_identity_holds : sde_decay_displacement_identity := by
  intro d K s dl
  constructor <;> intro h <;> linarith

theorem sde_decay_displacement_scaling_holds : sde_decay_displacement_scaling := by
  intro N h dl s hN
  rw [← Real.rpow_add hN, ← Real.rpow_sub hN]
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

theorem beta_rate_bounds {β : ℝ} (h0 : 0 < β) :
    1 - β ≤ -Real.log β ∧ -Real.log β ≤ (1 - β) / β := by
  have hdiv : (1 - β) / β = β⁻¹ - 1 := by
    rw [sub_div, div_self h0.ne', one_div]
  refine ⟨?_, ?_⟩
  · linarith [Real.log_le_sub_one_of_pos h0]
  · rw [hdiv]
    linarith [Real.one_sub_inv_le_log_of_pos h0]

/-- Bounded away from 0, the rate -log beta and the clock 1 - beta are Theta of each other. -/
theorem beta_rate_theta {β : ℕ → ℝ} {β₀ : ℝ} (hβ₀ : 0 < β₀)
    (h : ∀ᶠ K in Filter.atTop, 0 < β K ∧ β K < 1) (hb : ∀ᶠ K in Filter.atTop, β₀ ≤ β K) :
    (fun K => -Real.log (β K)) =Θ[Filter.atTop] (fun K => 1 - β K) := by
  refine ⟨Asymptotics.IsBigO.of_bound β₀⁻¹ ?_, Asymptotics.IsBigO.of_bound 1 ?_⟩
  · filter_upwards [h, hb] with K ⟨h0, h1⟩ hK
    obtain ⟨lo, hi⟩ := beta_rate_bounds h0
    rw [Real.norm_of_nonneg (by linarith), Real.norm_of_nonneg (by linarith)]
    calc -Real.log (β K) ≤ (1 - β K) / β K := hi
      _ ≤ (1 - β K) / β₀ := div_le_div_of_nonneg_left (by linarith) hβ₀ hK
      _ = β₀⁻¹ * (1 - β K) := by rw [div_eq_inv_mul]
  · filter_upwards [h] with K ⟨h0, h1⟩
    obtain ⟨lo, -⟩ := beta_rate_bounds h0
    rw [Real.norm_of_nonneg (by linarith), Real.norm_of_nonneg (by linarith), one_mul]
    exact lo

theorem sde_beta_clock_identity_holds : sde_beta_clock_identity := by
  refine ⟨fun β h0 => beta_rate_bounds h0, ?_, ?_, ?_⟩
  · intro β a h hpos hθ
    obtain ⟨β₀, hβ₀, hb⟩ : ∃ β₀ : ℝ, 0 < β₀ ∧ ∀ᶠ K in Filter.atTop, β₀ ≤ β K := by
      rcases hpos with ha | hb
      · -- a > 0: 1 - beta_K = O(K^-a) -> 0, so eventually beta_K >= 1/2
        have hlim : Filter.Tendsto (fun K => 1 - β K) Filter.atTop (nhds 0) :=
          hθ.isBigO.trans_tendsto ((tendsto_rpow_neg_atTop ha).comp tendsto_natCast_atTop_atTop)
        refine ⟨1 / 2, by norm_num, ?_⟩
        filter_upwards [(tendsto_order.1 hlim).2 (1 / 2) (by norm_num)] with K hK
        linarith
      · exact hb
    exact (beta_rate_theta hβ₀ h hb).trans hθ
  · intro β h hθ
    refine ⟨fun hO => ?_, fun ⟨β₀, hβ₀, hb⟩ => (beta_rate_theta hβ₀ h hb).trans hθ⟩
    -- -log beta_K <= c eventually, so beta_K >= exp(-c)
    obtain ⟨c, hc⟩ := hO.isBigO.bound
    refine ⟨Real.exp (-c), Real.exp_pos _, ?_⟩
    filter_upwards [hc, h] with K hK hβ
    rw [norm_one, mul_one, Real.norm_eq_abs] at hK
    have hlog : -c ≤ Real.log (β K) := by linarith [le_abs_self (-Real.log (β K))]
    calc Real.exp (-c) ≤ Real.exp (Real.log (β K)) := Real.exp_le_exp.2 hlog
      _ = β K := Real.exp_log hβ.1
  · have he : 2 < Real.exp 1 := by
      have := Real.add_one_lt_exp (x := 1) one_ne_zero
      linarith
    have hsmall : ∀ K : ℕ, Real.exp (-((K : ℝ) + 1)) < 1 / 2 := by
      intro K
      have h1 : Real.exp (-((K : ℝ) + 1)) ≤ Real.exp (-1) :=
        Real.exp_le_exp.2 (by have := K.cast_nonneg (α := ℝ); linarith)
      have h2 : Real.exp (-1) < 1 / 2 := by
        rw [Real.exp_neg, inv_lt_comm₀ (Real.exp_pos 1) (by norm_num)]
        norm_num
        linarith
      linarith
    refine ⟨fun K => Real.exp (-((K : ℝ) + 1)), fun K => ⟨Real.exp_pos _, by linarith [hsmall K]⟩,
      ⟨Asymptotics.IsBigO.of_bound 1 ?_, Asymptotics.IsBigO.of_bound 2 ?_⟩, ?_⟩
    · refine Filter.Eventually.of_forall fun K => ?_
      have := Real.exp_pos (-((K : ℝ) + 1))
      rw [Real.norm_of_nonneg (by linarith [hsmall K]), norm_one, one_mul]
      linarith
    · refine Filter.Eventually.of_forall fun K => ?_
      show ‖(1 : ℝ)‖ ≤ 2 * ‖1 - Real.exp (-((K : ℝ) + 1))‖
      rw [norm_one, Real.norm_of_nonneg (by linarith [hsmall K])]
      linarith [hsmall K]
    · intro hO
      obtain ⟨c, hc⟩ := hO.bound
      obtain ⟨K, hK, hKc⟩ := (hc.and (Filter.eventually_gt_atTop ⌈c⌉₊)).exists
      simp only [Real.log_exp, neg_neg, norm_one, mul_one] at hK
      rw [Real.norm_of_nonneg (by positivity)] at hK
      have : c < K := lt_of_le_of_lt (Nat.le_ceil c) (by exact_mod_cast hKc)
      linarith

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
