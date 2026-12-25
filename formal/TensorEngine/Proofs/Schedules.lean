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
  refine ⟨fun B D hB => by field_simp, fun B D hB hBD => ?_⟩
  have h1 : 1 ≤ D / B := (one_le_div hB).2 hBD
  exact ⟨Int.le_ceil _, by linarith [Int.ceil_lt_add_one (D / B)]⟩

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
  intro s n
  rw [Real.sqrt_div (sq_nonneg s), Real.sqrt_sq_eq_abs]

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

/-- Integrated covariance of a linear filter of uncorrelated noise: the cross moments of its output summed over
    the lags |τ| ≤ k, outside which they vanish, are the DC gain squared times the per-step second moment. -/
lemma linear_filter_integrated_covariance {Ω : Type*} [MeasureSpace Ω] (k : ℕ) (s : ℝ) (w : ℕ → ℝ) (ξ : ℤ → Ω → ℝ)
    (hint : ∀ a b, Integrable (fun ω => ξ a ω * ξ b ω) volume)
    (hcross : ∀ a b, ∫ ω, ξ a ω * ξ b ω = if a = b then s ^ 2 else 0) :
    ∑ τ ∈ Finset.Icc (-(k : ℤ)) k,
        ∫ ω, (∑ i ∈ Finset.range k, w i * ξ (-(i : ℤ)) ω) * (∑ j ∈ Finset.range k, w j * ξ (τ - j) ω) =
      s ^ 2 * (∑ j ∈ Finset.range k, w j) ^ 2 := by
  have hlag : ∀ τ : ℤ,
      ∫ ω, (∑ i ∈ Finset.range k, w i * ξ (-(i : ℤ)) ω) * (∑ j ∈ Finset.range k, w j * ξ (τ - j) ω) =
        ∑ i ∈ Finset.range k, ∑ j ∈ Finset.range k,
          w i * w j * (if -(i : ℤ) = τ - j then s ^ 2 else 0) := by
    intro τ
    have hterm : ∀ i j : ℕ, Integrable (fun ω => w i * ξ (-(i : ℤ)) ω * (w j * ξ (τ - j) ω)) volume := by
      intro i j
      have := (hint (-(i : ℤ)) (τ - j)).const_mul (w i * w j)
      refine this.congr (Filter.Eventually.of_forall fun ω => ?_)
      show w i * w j * (ξ (-(i : ℤ)) ω * ξ (τ - j) ω) = _
      ring
    simp_rw [Finset.sum_mul_sum]
    rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hterm i j]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_finsetSum _ fun j _ => hterm i j]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← hcross, ← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    show w i * ξ (-(i : ℤ)) ω * (w j * ξ (τ - j) ω) = w i * w j * (ξ (-(i : ℤ)) ω * ξ (τ - j) ω)
    ring
  simp_rw [hlag]
  rw [Finset.sum_comm]
  have hinner : ∀ i ∈ Finset.range k, ∑ τ ∈ Finset.Icc (-(k : ℤ)) k, ∑ j ∈ Finset.range k,
      w i * w j * (if -(i : ℤ) = τ - j then s ^ 2 else 0) = ∑ j ∈ Finset.range k, w i * w j * s ^ 2 := by
    intro i hi
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hi' := Finset.mem_range.mp hi
    have hj' := Finset.mem_range.mp hj
    rw [Finset.sum_eq_single ((j : ℤ) - i)]
    · simp
    · intro τ _ hτ
      simp [show ¬(-(i : ℤ) = τ - j) from fun h => hτ (by linarith)]
    · intro hmem
      exact absurd (Finset.mem_Icc.mpr ⟨by omega, by omega⟩) hmem
  rw [Finset.sum_congr rfl hinner]
  simp only [← Finset.sum_mul, ← Finset.mul_sum]
  ring

theorem sde_fixed_integrated_covariance_identity_holds : sde_fixed_integrated_covariance_identity :=
  ⟨fun _ _ => by ring, fun _ _ _ _ => by ring,
    fun k s w ξ hint hcross => linear_filter_integrated_covariance k s w ξ hint hcross⟩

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

theorem sde_horizon_response_identity_holds : sde_horizon_response_identity := by
  refine ⟨?_, ?_, ?_⟩
  · intro lr K m dl
    constructor <;> intro h <;> linarith only [h]
  · intro lr K m Gamma dl
    constructor
    · rintro ⟨h1, h2⟩
      constructor <;> linarith only [h1, h2]
    · rintro ⟨h1, h2⟩
      constructor <;> linarith only [h1, h2]
  · intro K m dl gainD gammaD
    dsimp
    ring

theorem sde_horizon_response_scaling_holds : sde_horizon_response_scaling := by
  intro N h r dl s hN
  rw [← Real.rpow_add hN, ← Real.rpow_sub hN, ← Real.rpow_add hN]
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
