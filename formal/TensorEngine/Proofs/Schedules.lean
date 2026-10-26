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
import Mathlib.Probability.Independence.Integration
import TensorEngine.Proofs.Sched3.GaussChi
import TensorEngine.Proofs.Sched3.SphereMomentum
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
  intro Ω _ _ n s ξ hL2 hind hmean hvar
  have h := second_moment_weighted n s ξ (fun _ => ((n : ℝ))⁻¹) hL2 hind hmean hvar
  have hint : ∀ ω, (((n : ℝ))⁻¹ * ∑ j, ξ j ω) ^ 2 = (∑ j, ξ j ω * ((n : ℝ))⁻¹) ^ 2 := by
    intro ω
    rw [← Finset.sum_mul, mul_comm]
  simp_rw [hint]
  rw [h]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    simp
  · have : (n : ℝ) ≠ 0 := by positivity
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

theorem anytime_rule_identity_holds : anytime_rule_identity := by
  intro h0 t0 t p ht0 ht
  rw [Real.div_rpow ht.le ht0.le, Real.rpow_neg ht0.le]
  have := Real.rpow_pos_of_pos ht0 p
  field_simp

theorem anytime_rule_scaling_holds : anytime_rule_scaling := by
  intro ρ p hρ
  rw [one_mul]

/-- The harmonic sum over a window `[t0, T]` is squeezed by logarithms. -/
lemma harmonic_window_bounds (t0 : ℕ) (ht0 : 1 ≤ t0) (T : ℕ) (hT : t0 ≤ T) :
    Real.log (((T : ℝ) + 1) / t0) ≤ ∑ s ∈ Finset.Icc t0 T, (1 : ℝ) / s ∧
    ∑ s ∈ Finset.Icc t0 T, (1 : ℝ) / s ≤ 1 / t0 + Real.log ((T : ℝ) / t0) := by
  have ht0pos : (0 : ℝ) < t0 := by exact_mod_cast ht0
  induction T, hT using Nat.le_induction with
  | base =>
    simp only [Finset.Icc_self, Finset.sum_singleton]
    constructor
    · have := Real.log_le_sub_one_of_pos (x := ((t0 : ℝ) + 1) / t0) (by positivity)
      have h2 : ((t0 : ℝ) + 1) / t0 - 1 = 1 / t0 := by field_simp; ring
      linarith
    · rw [div_self ht0pos.ne', Real.log_one]
      linarith
  | succ T hT ih =>
    have hTpos : (0 : ℝ) < T := by
      have : 1 ≤ T := le_trans ht0 hT
      exact_mod_cast this
    rw [Finset.sum_Icc_succ_top (by omega)]
    obtain ⟨ih1, ih2⟩ := ih
    push_cast
    constructor
    · have h1 : Real.log (((T : ℝ) + 1 + 1) / t0)
          = Real.log (((T : ℝ) + 1) / t0) + Real.log (((T : ℝ) + 1 + 1) / ((T : ℝ) + 1)) := by
        rw [← Real.log_mul (by positivity) (by positivity)]
        congr 1
        field_simp
      have h2 := Real.log_le_sub_one_of_pos (x := ((T : ℝ) + 1 + 1) / ((T : ℝ) + 1)) (by positivity)
      have h3 : ((T : ℝ) + 1 + 1) / ((T : ℝ) + 1) - 1 = 1 / ((T : ℝ) + 1) := by field_simp; ring
      linarith
    · have h1 : Real.log (((T : ℝ) + 1) / t0)
          = Real.log ((T : ℝ) / t0) + Real.log (((T : ℝ) + 1) / T) := by
        rw [← Real.log_mul (by positivity) (by positivity)]
        congr 1
        field_simp
      have h2 := Real.log_le_sub_one_of_pos (x := (T : ℝ) / ((T : ℝ) + 1)) (by positivity)
      have h3 : Real.log (((T : ℝ) + 1) / T) = - Real.log ((T : ℝ) / ((T : ℝ) + 1)) := by
        rw [← Real.log_inv, inv_div]
      have h4 : (T : ℝ) / ((T : ℝ) + 1) - 1 = - (1 / ((T : ℝ) + 1)) := by field_simp; ring
      linarith

theorem anytime_injected_noise_scaling_holds : anytime_injected_noise_scaling := by
  intro ρ α hρ
  rw [rpow_sq_eq hρ]

theorem anytime_injected_noise_identity_holds : anytime_injected_noise_identity := by
  intro η0 t0 T hη hlo hT
  have ht0 : (0 : ℝ) < t0 := by exact_mod_cast hlo
  have hterm : ∀ s ∈ Finset.Icc t0 T,
      (η0 * ((s : ℝ) / t0) ^ ((-1 : ℝ) / 2)) ^ 2 = η0 ^ 2 * t0 * (1 / (s : ℝ)) := by
    intro s hs
    have hs1 : 1 ≤ s := le_trans hlo (Finset.mem_Icc.mp hs).1
    have hspos : (0 : ℝ) < s := by exact_mod_cast hs1
    rw [mul_pow, rpow_sq_eq (by positivity)]
    have : (2 : ℝ) * ((-1 : ℝ) / 2) = -1 := by ring
    rw [this, Real.rpow_neg_one]
    field_simp
  rw [Finset.sum_congr rfl hterm, ← Finset.mul_sum]
  obtain ⟨hlow, hup⟩ := harmonic_window_bounds t0 hlo T hT
  have hc : 0 < η0 ^ 2 * t0 := by positivity
  constructor
  · exact mul_le_mul_of_nonneg_left hlow hc.le
  · calc η0 ^ 2 * t0 * ∑ s ∈ Finset.Icc t0 T, (1 : ℝ) / s
        ≤ η0 ^ 2 * t0 * (1 / t0 + Real.log ((T : ℝ) / t0)) := mul_le_mul_of_nonneg_left hup hc.le
      _ = η0 ^ 2 * (1 + t0 * Real.log ((T : ℝ) / t0)) := by field_simp

/-! ### torch_optim.py: the momentum random walk -/

lemma natAbs_sub_eq (t j : ℕ) (hj : j < t) : Int.natAbs ((t : ℤ) - j) = t - j := by omega

lemma natAbs_sub_eq' (t i : ℕ) (hi : i < t) : Int.natAbs ((i : ℤ) - t) = t - i := by omega

/-- `∑_{j<t} β^(t-j) = β (1 - β^t) / (1 - β)`. -/
lemma geom_tail (β : ℝ) (hb : β ≠ 1) (t : ℕ) :
    ∑ j ∈ Finset.range t, β ^ (t - j) = β * (1 - β ^ t) / (1 - β) := by
  have hb' : 1 - β ≠ 0 := sub_ne_zero.mpr (Ne.symm hb)
  induction t with
  | zero => simp
  | succ t ih =>
    have hlast : β ^ (t + 1 - t) = β := by simp
    rw [Finset.sum_range_succ, hlast]
    have : ∀ j ∈ Finset.range t, β ^ (t + 1 - j) = β * β ^ (t - j) := by
      intro j hj
      have : t + 1 - j = (t - j) + 1 := by have := Finset.mem_range.mp hj; omega
      rw [this, pow_succ, mul_comm]
    rw [Finset.sum_congr rfl this, ← Finset.mul_sum, ih]
    field_simp
    ring

theorem momentum_walk_variance_identity_holds : momentum_walk_variance_identity := by
  intro β t h0 h1
  have hb : 1 - β ≠ 0 := by linarith
  have hb1 : β ≠ 1 := by linarith
  induction t with
  | zero => simp
  | succ t ih =>
    have hrow : ∑ j ∈ Finset.range t, β ^ Int.natAbs ((t : ℤ) - j) = β * (1 - β ^ t) / (1 - β) := by
      rw [← geom_tail β hb1 t]
      exact Finset.sum_congr rfl fun j hj => by rw [natAbs_sub_eq t j (Finset.mem_range.mp hj)]
    have hcol : ∑ i ∈ Finset.range t, β ^ Int.natAbs ((i : ℤ) - t) = β * (1 - β ^ t) / (1 - β) := by
      rw [← geom_tail β hb1 t]
      exact Finset.sum_congr rfl fun i hi => by rw [natAbs_sub_eq' t i (Finset.mem_range.mp hi)]
    rw [Finset.sum_range_succ]
    simp only [Finset.sum_range_succ, Finset.sum_add_distrib]
    rw [ih, hrow, hcol]
    simp only [sub_self, Int.natAbs_zero, pow_zero]
    push_cast
    field_simp
    ring

/-! ### torch_optim.py: polynomial averaging -/

/-- The weight of `x_s` in the polynomial average after `T` steps, `c_s ∏_{u=s+1..T} (1 - c_u)`,
    `c_t = (r + 1) / (t + r)`. -/
noncomputable def avgW (r : ℝ) (s T : ℕ) : ℝ :=
  (r + 1) / ((s : ℝ) + r) * ∏ u ∈ Finset.Ioc s T, (1 - (r + 1) / ((u : ℝ) + r))

lemma avgW_succ (r : ℝ) (s T : ℕ) (h : s ≤ T) :
    avgW r s (T + 1) = avgW r s T * (1 - (r + 1) / (((T + 1 : ℕ) : ℝ) + r)) := by
  unfold avgW
  rw [Finset.prod_Ioc_succ_top h]
  ring

lemma avgW_self (r : ℝ) (T : ℕ) : avgW r T T = (r + 1) / ((T : ℝ) + r) := by
  simp [avgW]

lemma one_sub_c_nonneg (r : ℝ) (hr : 0 ≤ r) (u : ℕ) (hu : 1 ≤ u) :
    0 ≤ 1 - (r + 1) / ((u : ℝ) + r) := by
  have hu' : (1 : ℝ) ≤ u := by exact_mod_cast hu
  rw [sub_nonneg, div_le_one (by positivity)]
  linarith

lemma avgW_nonneg (r : ℝ) (hr : 0 ≤ r) (s T : ℕ) (hs : 1 ≤ s) : 0 ≤ avgW r s T := by
  unfold avgW
  have hs' : (1 : ℝ) ≤ s := by exact_mod_cast hs
  refine mul_nonneg (by positivity) (Finset.prod_nonneg fun u hu => ?_)
  exact one_sub_c_nonneg r hr u (by have := (Finset.mem_Ioc.mp hu).1; omega)

lemma pavg_main (r : ℝ) (x a : ℕ → ℝ) (hr : 0 ≤ r)
    (hrec : ∀ t : ℕ, a (t + 1) = (1 - (r + 1) / ((t : ℝ) + 1 + r)) * a t
      + (r + 1) / ((t : ℝ) + 1 + r) * x (t + 1)) (T : ℕ) (hT : 1 ≤ T) :
    a T = ∑ s ∈ Finset.Icc 1 T, avgW r s T * x s ∧ ∑ s ∈ Finset.Icc 1 T, avgW r s T = 1 := by
  induction T, hT using Nat.le_induction with
  | base =>
    have hc : (r + 1) / (((0 : ℕ) : ℝ) + 1 + r) = 1 := by
      push_cast
      rw [zero_add, add_comm 1 r, div_self (by positivity)]
    have h1 := hrec 0
    rw [hc] at h1
    simp only [zero_add, sub_self, zero_mul, one_mul] at h1
    simp only [Finset.Icc_self, Finset.sum_singleton, avgW_self]
    have : (r + 1) / (((1 : ℕ) : ℝ) + r) = 1 := by
      push_cast
      rw [add_comm 1 r, div_self (by positivity)]
    rw [this, one_mul, h1]
    simp
  | succ T hT ih =>
    obtain ⟨ih1, ih2⟩ := ih
    have hc : (r + 1) / (((T + 1 : ℕ) : ℝ) + r) = (r + 1) / ((T : ℝ) + 1 + r) := by
      push_cast
      ring_nf
    have hrecT := hrec T
    set c' := (r + 1) / (((T + 1 : ℕ) : ℝ) + r) with hc'
    have hsplit : ∀ s ∈ Finset.Icc 1 T, avgW r s (T + 1) = avgW r s T * (1 - c') := fun s hs =>
      avgW_succ r s T (Finset.mem_Icc.mp hs).2
    have e1 : ∑ s ∈ Finset.Icc 1 T, avgW r s (T + 1) * x s
        = (1 - c') * ∑ s ∈ Finset.Icc 1 T, avgW r s T * x s := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun s hs => by rw [hsplit s hs]; ring
    have e2 : ∑ s ∈ Finset.Icc 1 T, avgW r s (T + 1) = 1 - c' := by
      rw [Finset.sum_congr rfl hsplit, ← Finset.sum_mul, ih2, one_mul]
    rw [Finset.sum_Icc_succ_top (by omega), avgW_self, e1, ← ih1]
    rw [Finset.sum_Icc_succ_top (by omega), avgW_self, e2]
    constructor
    · rw [hrecT, hc']
      push_cast
      ring_nf
    · ring

theorem polynomial_average_weights_identity_holds : polynomial_average_weights_identity := by
  intro r x a hr hrec T hT
  obtain ⟨h1, h2⟩ := pavg_main r x a hr hrec T hT
  exact ⟨h1, h2, fun s hs => avgW_nonneg r hr s T (Finset.mem_Icc.mp hs).1⟩

/-- `P(a, n) (a + n) = a P(a + 1, n)` for the rising products. -/
lemma rising_shift (a : ℝ) (n : ℕ) :
    (∏ i ∈ Finset.range n, (a + i)) * (a + n) = a * ∏ i ∈ Finset.range n, (a + 1 + i) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.prod_range_succ, Finset.prod_range_succ]
    push_cast
    calc (∏ i ∈ Finset.range n, (a + i)) * (a + n) * (a + (n + 1))
        = (a * ∏ i ∈ Finset.range n, (a + 1 + i)) * (a + (n + 1)) := by rw [ih]
      _ = a * ((∏ i ∈ Finset.range n, (a + 1 + i)) * (a + 1 + n)) := by ring

theorem polynomial_average_power_law_identity_holds : polynomial_average_power_law_identity := by
  intro r s T hs hsT
  have hspos : (0 : ℝ) < s := by exact_mod_cast hs
  have hP : ∀ (a : ℝ) (n : ℕ), 1 ≤ a → 0 < ∏ i ∈ Finset.range n, (a + i) := by
    intro a n ha
    exact Finset.prod_pos fun i _ => by positivity
  induction T, hsT using Nat.le_induction with
  | base =>
    have h1 := hP (s : ℝ) r (by exact_mod_cast hs)
    rw [Finset.Ioc_self, Finset.prod_empty, mul_one, Finset.prod_range_succ]
    field_simp
  | succ T hT ih =>
    have hT1 : (1 : ℝ) ≤ T := by exact_mod_cast le_trans hs hT
    have hden : ((T : ℝ) + 1 + r) ≠ 0 := by positivity
    have hshift := rising_shift (T : ℝ) (r + 1)
    have hshift' : (∏ i ∈ Finset.range (r + 1), ((T : ℝ) + i)) * ((T : ℝ) + 1 + r)
        = T * ∏ i ∈ Finset.range (r + 1), ((T : ℝ) + 1 + i) := by
      rw [← hshift]
      push_cast
      ring
    have hcast : ∏ i ∈ Finset.range (r + 1), (((T + 1 : ℕ) : ℝ) + i)
        = ∏ i ∈ Finset.range (r + 1), ((T : ℝ) + 1 + i) := by
      push_cast
      rfl
    have hkey : 1 - ((r : ℝ) + 1) / (((T + 1 : ℕ) : ℝ) + r) = (T : ℝ) / ((T : ℝ) + 1 + r) := by
      push_cast
      field_simp
      ring
    have hP2 := hP (T : ℝ) (r + 1) hT1
    have hP3 := hP ((T : ℝ) + 1) (r + 1) (by linarith)
    rw [Finset.prod_Ioc_succ_top hT, hcast, ← mul_assoc, ih, hkey]
    set A := ((r : ℝ) + 1) * ∏ i ∈ Finset.range r, ((s : ℝ) + i) with hA
    set P := ∏ i ∈ Finset.range (r + 1), ((T : ℝ) + i) with hPdef
    set Q := ∏ i ∈ Finset.range (r + 1), ((T : ℝ) + 1 + i) with hQdef
    rw [div_mul_div_comm, div_eq_div_iff (mul_ne_zero hP2.ne' hden) hP3.ne']
    linear_combination (-A) * hshift'

theorem polynomial_average_power_law_scaling_holds : polynomial_average_power_law_scaling := by
  intro r s hs
  have hs' : (1 : ℝ) ≤ s := by exact_mod_cast hs
  rw [one_mul, Real.rpow_natCast]
  constructor
  · calc (s : ℝ) ^ r = ∏ _i ∈ Finset.range r, (s : ℝ) := by simp
      _ ≤ ∏ i ∈ Finset.range r, ((s : ℝ) + i) :=
        Finset.prod_le_prod₀ (fun _ _ => by positivity) fun i _ => by
          have : (0 : ℝ) ≤ i := Nat.cast_nonneg i
          linarith
  · calc ∏ i ∈ Finset.range r, ((s : ℝ) + i)
        ≤ ∏ i ∈ Finset.range r, (((i : ℝ) + 1) * s) :=
          Finset.prod_le_prod₀ (fun _ _ => by positivity) fun i _ => by
            have : (0 : ℝ) ≤ i := Nat.cast_nonneg i
            nlinarith
      _ = (r.factorial : ℝ) * (s : ℝ) ^ r := by
          rw [Finset.prod_mul_distrib, Finset.prod_const, Finset.card_range]
          congr 1
          exact_mod_cast Finset.prod_range_add_one_eq_factorial r


/-! ### torch_optim.py: confinement null spread (Gaussian moments, independent sums) -/


lemma deriv_poly_exp (v : ℝ) (p p' : ℝ → ℝ) (hp : ∀ t, HasDerivAt p (p' t) t) :
    deriv (fun t => p t * Real.exp (v * t ^ 2 / 2)) = fun t => (p' t + v * t * p t) * Real.exp (v * t ^ 2 / 2) := by
  funext t
  have h1 : HasDerivAt (fun t : ℝ => Real.exp (v * t ^ 2 / 2)) (Real.exp (v * t ^ 2 / 2) * (v * t)) t := by
    have h2 : HasDerivAt (fun t : ℝ => v * t ^ 2 / 2) (v * t) t := by
      have := ((hasDerivAt_pow 2 t).const_mul v).div_const 2
      convert this using 1
      simp
      ring
    exact h2.exp
  have := (hp t).mul h1
  change deriv (p * fun t => Real.exp (v * t ^ 2 / 2)) t = _
  rw [this.deriv]
  ring

lemma fourth_moment_aux (w : ℝ) :
    iteratedDeriv 4 (fun t : ℝ => Real.exp (w * t ^ 2 / 2)) 0 = 3 * w ^ 2 := by
  have d1 := deriv_poly_exp w (fun _ => 1) (fun _ => 0) (fun t => hasDerivAt_const t 1)
  have d2 := deriv_poly_exp w (fun t => w * t) (fun _ => w) (fun t => by
    simpa using (hasDerivAt_id t).const_mul w)
  have d3 := deriv_poly_exp w (fun t => w + w ^ 2 * t ^ 2) (fun t => 2 * w ^ 2 * t) (fun t => by
    have := ((hasDerivAt_pow 2 t).const_mul (w ^ 2)).const_add w
    convert this using 1
    simp
    ring)
  have d4 := deriv_poly_exp w (fun t => 3 * w ^ 2 * t + w ^ 3 * t ^ 3) (fun t => 3 * w ^ 2 + 3 * w ^ 3 * t ^ 2) (fun t => by
    have h := (((hasDerivAt_id' t).const_mul (3 * w ^ 2)).add ((hasDerivAt_pow 3 t).const_mul (w ^ 3)))
    refine h.congr_deriv ?_
    simp
    ring)
  have e1 : iteratedDeriv 1 (fun t : ℝ => Real.exp (w * t ^ 2 / 2)) = fun t => (w * t) * Real.exp (w * t ^ 2 / 2) := by
    rw [iteratedDeriv_one]
    have := d1
    simp only [one_mul] at this
    simpa using this
  have e2 : iteratedDeriv 2 (fun t : ℝ => Real.exp (w * t ^ 2 / 2)) = fun t => (w + w ^ 2 * t ^ 2) * Real.exp (w * t ^ 2 / 2) := by
    rw [iteratedDeriv_succ, e1, d2]
    funext t
    ring
  have e3 : iteratedDeriv 3 (fun t : ℝ => Real.exp (w * t ^ 2 / 2)) = fun t => (3 * w ^ 2 * t + w ^ 3 * t ^ 3) * Real.exp (w * t ^ 2 / 2) := by
    rw [iteratedDeriv_succ, e2, d3]
    funext t
    ring
  rw [iteratedDeriv_succ, e3, d4]
  simp

lemma sched_gauss_int (v : NNReal) (k : ℕ) : Integrable (fun x : ℝ => x ^ k) (gaussianReal 0 v) := by
  rcases Nat.eq_zero_or_pos k with hk | hk
  · subst hk; simp
  · have h := (memLp_id_gaussianReal' (μ := 0) (v := v) (k : ENNReal) (ENNReal.natCast_ne_top k)).integrable_norm_pow
      (by exact_mod_cast hk.ne')
    refine h.mono' (by fun_prop) (Filter.Eventually.of_forall fun x => ?_)
    simp

lemma sched_gauss_sq (v : NNReal) : ∫ x, x ^ 2 ∂(gaussianReal 0 v) = v := by
  have h := variance_eq_integral (μ := gaussianReal 0 v) (X := fun x : ℝ => x) measurable_id.aemeasurable
  rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at h
  simpa using h.symm

lemma sched_gauss_fourth (v : NNReal) : ∫ x, x ^ 4 ∂(gaussianReal 0 v) = 3 * (v : ℝ) ^ 2 := by
  have h := iteratedDeriv_mgf_zero (X := fun x : ℝ => x) (μ := gaussianReal 0 v) (by simp) 4
  simp only [mgf_fun_id_gaussianReal, zero_mul, zero_add] at h
  rw [fourth_moment_aux] at h
  simpa using h.symm


lemma sum_sq_indep {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (n : ℕ) (Z : Fin n → Ω → ℝ) (hL2 : ∀ j, MemLp (Z j) 2) (hind : iIndepFun Z)
    (hmean : ∀ j, ∫ ω, Z j ω = 0) :
    ∫ ω, (∑ j, Z j ω) ^ 2 = ∑ j, ∫ ω, (Z j ω) ^ 2 := by
  have hcross : ∀ i j, ∫ ω, Z i ω * Z j ω = if i = j then ∫ ω, (Z i ω) ^ 2 else 0 := by
    intro i j
    split_ifs with h
    · subst h
      simp [sq]
    · rw [(hind.indepFun h).integral_fun_mul_eq_mul_integral (hL2 i).aestronglyMeasurable
        (hL2 j).aestronglyMeasurable, hmean i, zero_mul]
  have hint : ∀ i j, Integrable (fun ω => Z i ω * Z j ω) := fun i j => (hL2 i).integrable_mul (hL2 j)
  calc ∫ ω, (∑ j, Z j ω) ^ 2 = ∫ ω, ∑ i, ∑ j, Z i ω * Z j ω := by
        congr 1
        ext ω
        rw [sq, Finset.sum_mul_sum]
    _ = ∑ i, ∑ j, ∫ ω, Z i ω * Z j ω := by
        rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hint i j]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [integral_finsetSum _ fun j _ => hint i j]
    _ = ∑ j, ∫ ω, (Z j ω) ^ 2 := by
        simp only [hcross, Finset.sum_ite_eq, Finset.mem_univ, ite_true]

theorem confinement_null_spread_identity_holds : confinement_null_spread_identity := by
  exact (by
    intro Ω _ _ D v X hlaw hind
    have hX2 : ∀ i, Integrable (fun ω => (X i ω) ^ 2) := fun i => by
      have := (hlaw i).integrable_comp (f := fun x : ℝ => x ^ 2) (sched_gauss_int (v i) 2)
      simpa [Function.comp_def] using this
    have hX4 : ∀ i, Integrable (fun ω => (X i ω) ^ 4) := fun i => by
      have := (hlaw i).integrable_comp (f := fun x : ℝ => x ^ 4) (sched_gauss_int (v i) 4)
      simpa [Function.comp_def] using this
    have hmom2 : ∀ i, ∫ ω, (X i ω) ^ 2 = v i := fun i => by
      have := (hlaw i).integral_comp (f := fun x : ℝ => x ^ 2) (by fun_prop)
      simpa [Function.comp_def, sched_gauss_sq] using this
    have hmom4 : ∀ i, ∫ ω, (X i ω) ^ 4 = 3 * (v i : ℝ) ^ 2 := fun i => by
      have := (hlaw i).integral_comp (f := fun x : ℝ => x ^ 4) (by fun_prop)
      simpa [Function.comp_def, sched_gauss_fourth] using this
    set Z : Fin D → Ω → ℝ := fun i ω => (X i ω) ^ 2 - (v i : ℝ) with hZ
    have hZind : iIndepFun Z := hind.comp (fun i x => x ^ 2 - (v i : ℝ)) (fun i => by fun_prop)
    have hZmeas : ∀ i, AEStronglyMeasurable (Z i) := fun i =>
      (hX2 i).aestronglyMeasurable.sub aestronglyMeasurable_const
    have hZexp : ∀ i, (fun ω => (Z i ω) ^ 2)
        = fun ω => ((X i ω) ^ 4 - 2 * (v i : ℝ) * (X i ω) ^ 2) + (v i : ℝ) ^ 2 := fun i => by
      funext ω
      simp only [hZ]
      ring
    have hZ2int : ∀ i, Integrable (fun ω => (Z i ω) ^ 2) := fun i => by
      rw [hZexp i]
      exact ((hX4 i).sub ((hX2 i).const_mul _)).add (integrable_const _)
    have hZL2 : ∀ i, MemLp (Z i) 2 := fun i => (memLp_two_iff_integrable_sq (hZmeas i)).mpr (hZ2int i)
    have hZmean : ∀ i, ∫ ω, Z i ω = 0 := fun i => by
      simp only [hZ]
      rw [integral_sub (hX2 i) (integrable_const _), hmom2 i]
      simp
    have hZvar : ∀ i, ∫ ω, (Z i ω) ^ 2 = 2 * (v i : ℝ) ^ 2 := fun i => by
      have hint1 : Integrable (fun ω => (X i ω) ^ 4 - 2 * (v i : ℝ) * (X i ω) ^ 2) :=
        (hX4 i).sub ((hX2 i).const_mul _)
      have e : ∫ ω, ((X i ω) ^ 4 - 2 * (v i : ℝ) * (X i ω) ^ 2)
          = 3 * (v i : ℝ) ^ 2 - 2 * (v i : ℝ) * (v i : ℝ) := by
        rw [integral_sub (hX4 i) ((hX2 i).const_mul _), integral_const_mul, hmom4 i, hmom2 i]
      rw [hZexp i, integral_add hint1 (integrable_const _), e]
      simp
      ring
    have hA : ∫ ω, ∑ i, (X i ω) ^ 2 = ∑ i, (v i : ℝ) := by
      rw [integral_finsetSum _ fun i _ => hX2 i]
      exact Finset.sum_congr rfl fun i _ => hmom2 i
    have hsum : ∀ ω, ∑ i, (X i ω) ^ 2 - ∑ i, (v i : ℝ) = ∑ i, Z i ω := fun ω => by
      simp only [hZ, Finset.sum_sub_distrib]
    have hB : ∫ ω, (∑ i, (X i ω) ^ 2 - ∑ i, (v i : ℝ)) ^ 2 = (2 : ℝ) * ∑ i, (v i : ℝ) ^ 2 := by
      simp_rw [hsum]
      rw [sum_sq_indep D Z hZL2 hZind hZmean]
      simp_rw [hZvar]
      rw [Finset.mul_sum]
    -- round 3: tails (`Proofs/Sched3/LowerTail.lean`)
    have hlow : 0 < ∑ i, (v i : ℝ) ^ 2 → ∀ t : ℝ, 0 ≤ t →
        (volume : Measure Ω).real {ω | ∑ i, (X i ω) ^ 2 ≤ ∑ i, (v i : ℝ) - t}
          ≤ Real.exp (-(t ^ 2) / (4 * ∑ i, (v i : ℝ) ^ 2)) := fun hpos t ht =>
      Sched3.gauss_sq_lower_tail v X hlaw hind hpos t ht
    have hop : 0 < ∑ i, (v i : ℝ) ^ 2 → D ≠ 0 →
        (volume : Measure Ω).real {ω | ∑ i, (X i ω) ^ 2 ≤ (∑ i, (v i : ℝ)) * (1 - 3 * Real.sqrt ((2 : ℝ) / D))}
          ≤ Real.exp (-(9 * (∑ i, (v i : ℝ)) ^ 2 / (2 * D * ∑ i, (v i : ℝ) ^ 2))) := by
      intro hpos hD
      have hDpos : (0 : ℝ) < D := by exact_mod_cast Nat.pos_of_ne_zero hD
      have hμ : 0 ≤ ∑ i, (v i : ℝ) := Finset.sum_nonneg fun i _ => (v i).coe_nonneg
      set μ := ∑ i, (v i : ℝ)
      set t := 3 * Real.sqrt ((2 : ℝ) / D) * μ with htdef
      have ht : 0 ≤ t := by positivity
      have hset : {ω | ∑ i, (X i ω) ^ 2 ≤ μ * (1 - 3 * Real.sqrt ((2 : ℝ) / D))}
          = {ω | ∑ i, (X i ω) ^ 2 ≤ μ - t} := by
        ext ω; simp only [Set.mem_ofPred_eq, htdef]; constructor <;> intro h <;> linarith
      rw [hset]
      refine (hlow hpos t ht).trans (le_of_eq ?_)
      congr 1
      have hs : Real.sqrt ((2 : ℝ) / D) ^ 2 = 2 / D := Real.sq_sqrt (by positivity)
      rw [htdef, mul_pow, mul_pow, hs]
      field_simp
      ring
    have hopeq : ∀ w : NNReal, w ≠ 0 → (∀ i, v i = w) → D ≠ 0 →
        (volume : Measure Ω).real {ω | ∑ i, (X i ω) ^ 2 ≤ (∑ i, (v i : ℝ)) * (1 - 3 * Real.sqrt ((2 : ℝ) / D))}
          ≤ Real.exp (-(9 / 2)) := by
      intro w hw hvw hD
      have hw' : (0 : ℝ) < w := lt_of_le_of_ne w.coe_nonneg (by exact_mod_cast (Ne.symm hw))
      have hDpos : (0 : ℝ) < D := by exact_mod_cast Nat.pos_of_ne_zero hD
      have h1 : ∑ i, (v i : ℝ) = D * w := by simp [hvw]
      have h2 : ∑ i, (v i : ℝ) ^ 2 = D * w ^ 2 := by simp [hvw]
      have hpos : 0 < ∑ i, (v i : ℝ) ^ 2 := by rw [h2]; positivity
      refine (hop hpos hD).trans (le_of_eq ?_)
      rw [h1, h2]
      congr 1
      field_simp
    have hup : ∀ δ : ℝ, 0 < δ →
        (volume : Measure Ω).real {ω | ∑ i, (v i : ℝ) + δ ≤ ∑ i, (X i ω) ^ 2}
          ≤ (2 : ℝ) * ∑ i, (v i : ℝ) ^ 2 / δ ^ 2 := by
      intro δ hδ
      have hfint : Integrable (fun ω => (∑ i, (X i ω) ^ 2 - ∑ i, (v i : ℝ)) ^ 2) := by
        have hS : MemLp (fun ω => ∑ i, Z i ω) 2 := by
          have := memLp_finsetSum' (s := Finset.univ) (fun i _ => hZL2 i)
          convert this using 1
          funext ω
          simp [Finset.sum_apply]
        have := hS.integrable_sq
        simpa [hsum] using this
      have hM := mul_meas_ge_le_integral_of_nonneg (μ := volume)
        (Filter.Eventually.of_forall fun ω => sq_nonneg (∑ i, (X i ω) ^ 2 - ∑ i, (v i : ℝ))) hfint (δ ^ 2)
      rw [hB] at hM
      have hsub : {ω | ∑ i, (v i : ℝ) + δ ≤ ∑ i, (X i ω) ^ 2}
          ⊆ {ω | δ ^ 2 ≤ (∑ i, (X i ω) ^ 2 - ∑ i, (v i : ℝ)) ^ 2} := by
        intro ω hω
        simp only [Set.mem_ofPred_eq] at hω ⊢
        have h0 : δ ≤ ∑ i, (X i ω) ^ 2 - ∑ i, (v i : ℝ) := by linarith
        exact pow_le_pow_left₀ hδ.le h0 2
      have hmono := measureReal_mono (μ := volume) hsub
      have hδ2 : 0 < δ ^ 2 := by positivity
      rw [← Finset.sum_div]
      rw [show (2 : ℝ) * ((∑ i, (v i : ℝ) ^ 2) / δ ^ 2) = (2 * ∑ i, (v i : ℝ) ^ 2) / δ ^ 2 by ring,
        le_div_iff₀ hδ2]
      nlinarith [hmono, hM]
    refine ⟨hA, hB, ?_, ?_, ?_, hop, hopeq, hup⟩
    · intro hne hD
      have hDpos : (0 : ℝ) < D := lt_of_le_of_ne (Nat.cast_nonneg D) (Ne.symm hD)
      have hS : 0 < ∑ i, (v i : ℝ) :=
        lt_of_le_of_ne (Finset.sum_nonneg fun i _ => (v i).coe_nonneg) (Ne.symm hne)
      rw [hB, div_le_div_iff₀ hDpos (pow_pos hS 2)]
      have := sq_sum_le_card_mul_sum_sq (s := (Finset.univ : Finset (Fin D))) (f := fun i => (v i : ℝ))
      simp only [Finset.card_univ, Fintype.card_fin] at this
      nlinarith
    · intro w hw hvw hD
      rw [hB]
      simp only [hvw, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have hw' : (w : ℝ) ≠ 0 := by exact_mod_cast hw
      field_simp
    · convert hlow using 1
      all_goals norm_num

  )
/-! ### torch_optim.py: random walk on the sphere -/

lemma cos_le_exp_aux (x : ℝ) (h0 : 0 ≤ x) (h1 : x < Real.pi / 2) : Real.cos x ≤ Real.exp (-(x ^ 2) / 2) := by
  have hcos : ∀ y ∈ Set.Ico (0 : ℝ) (Real.pi / 2), 0 < Real.cos y := fun y hy =>
    Real.cos_pos_of_mem_Ioo ⟨by linarith [hy.1, Real.pi_pos], hy.2⟩
  have hanti : AntitoneOn (fun y : ℝ => Real.log (Real.cos y) + y ^ 2 / 2) (Set.Ico 0 (Real.pi / 2)) := by
    apply antitoneOn_of_deriv_nonpos (convex_Ico 0 (Real.pi / 2))
    · refine ContinuousOn.add ?_ (by fun_prop)
      exact Real.continuousOn_log.comp Real.continuous_cos.continuousOn (fun y hy => (hcos y hy).ne')
    · rw [interior_Ico]
      intro y hy
      have hc : Real.cos y ≠ 0 := (hcos y ⟨hy.1.le, hy.2⟩).ne'
      exact ((Real.hasDerivAt_cos y).log hc |>.add ((hasDerivAt_pow 2 y).div_const 2)).differentiableAt.differentiableWithinAt
    · rw [interior_Ico]
      intro y hy
      have hc : Real.cos y ≠ 0 := (hcos y ⟨hy.1.le, hy.2⟩).ne'
      have hd : HasDerivAt (fun y : ℝ => Real.log (Real.cos y) + y ^ 2 / 2)
          (-Real.sin y / Real.cos y + (↑2 * y ^ (2 - 1)) / 2) y :=
        ((Real.hasDerivAt_cos y).log hc).add ((hasDerivAt_pow 2 y).div_const 2)
      rw [hd.deriv]
      have htan := Real.lt_tan hy.1 hy.2
      rw [Real.tan_eq_sin_div_cos] at htan
      have hcpos := hcos y ⟨hy.1.le, hy.2⟩
      rw [lt_div_iff₀ hcpos] at htan
      have : -Real.sin y / Real.cos y + (↑2 * y ^ (2 - 1)) / 2 = (y * Real.cos y - Real.sin y) / Real.cos y := by
        field_simp
        ring
      rw [this]
      exact div_nonpos_of_nonpos_of_nonneg (by linarith) hcpos.le
  have := hanti ⟨le_refl 0, by linarith [Real.pi_pos]⟩ ⟨h0, h1⟩ h0
  simp at this
  have hc := hcos x ⟨h0, h1⟩
  rw [← Real.exp_log hc]
  apply Real.exp_le_exp.mpr
  linarith

lemma cos_le_exp_sq (x : ℝ) (hx : |x| ≤ Real.pi / 2) : Real.cos x ≤ Real.exp (-(x ^ 2) / 2) := by
  rcases lt_or_eq_of_le hx with h | h
  · have := cos_le_exp_aux |x| (abs_nonneg x) h
    rwa [Real.cos_abs, sq_abs] at this
  · rw [← Real.cos_abs, h, Real.cos_pi_div_two]
    exact (Real.exp_pos _).le

theorem sphere_walk_cosine_identity_holds : sphere_walk_cosine_identity := by
  refine ⟨?_, ?_, ?_⟩
  rotate_left
  · -- any tangent directions, second order (round 3, `Proofs/Sched3/SphereMomentum.lean`)
    intro Ω _ _ D T e x n hxm hnm hx0 hn horth hrec he
    refine ⟨fun ω => ?_, Sched3.sphere_cos_expectation D T e x n hxm hnm hx0 hn horth hrec he⟩
    have hxn := Sched3.sphere_norm e (fun k => x k ω) (fun k => n k ω) (hx0 ω) (fun k => hn k ω)
      (fun k => horth k ω) (fun k => hrec k ω)
    exact Sched3.cos_chord _ _ (hxn T) (hx0 ω)
  · intro Ω _ _ D T e β x n hxm hnm hx0 hn horth hrec he hβ hcorr
    exact Sched3.sphere_cos_momentum D T e β x n hxm hnm hx0 hn horth hrec he hβ hcorr
  intro Ω _ _ T ε c m hm hm0 hc0 hrec
  have hcint : ∀ k, Integrable (c k) := by
    intro k
    induction k with
    | zero =>
      have : c 0 = fun _ => 1 := funext hc0
      rw [this]
      exact integrable_const _
    | succ k ih =>
      have : c (k + 1) = fun ω => Real.cos (ε k) * c k ω + Real.sin (ε k) * m k ω := funext (hrec k)
      rw [this]
      exact (ih.const_mul _).add ((hm k).const_mul _)
  have hprod : ∀ n, ∫ ω, c n ω = ∏ k ∈ Finset.range n, Real.cos (ε k) := by
    intro n
    induction n with
    | zero =>
      have : c 0 = fun _ => 1 := funext hc0
      simp [this]
    | succ n ih =>
      have : c (n + 1) = fun ω => Real.cos (ε n) * c n ω + Real.sin (ε n) * m n ω := funext (hrec n)
      rw [this, integral_add ((hcint n).const_mul _) ((hm n).const_mul _), integral_const_mul,
        integral_const_mul, hm0, ih, Finset.prod_range_succ]
      ring
  refine ⟨hprod T, fun hε => ?_⟩
  rw [hprod T]
  calc ∏ k ∈ Finset.range T, Real.cos (ε k)
      ≤ ∏ k ∈ Finset.range T, Real.exp (-(ε k ^ 2) / 2) := by
        refine Finset.prod_le_prod₀ (fun k hk => ?_) fun k hk => cos_le_exp_sq _ (hε k (Finset.mem_range.mp hk))
        exact Real.cos_nonneg_of_neg_pi_div_two_le_of_le
          (by have := hε k (Finset.mem_range.mp hk); linarith [(abs_le.mp this).1])
          (by have := hε k (Finset.mem_range.mp hk); linarith [(abs_le.mp this).2])
    _ = Real.exp (-(∑ k ∈ Finset.range T, ε k ^ 2) / 2) := by
        rw [← Real.exp_sum]
        congr 1
        rw [← Finset.sum_div, Finset.sum_neg_distrib]

theorem momentum_walk_ema_covariance_identity_holds : momentum_walk_ema_covariance_identity := by
  intro β d h0 h1
  have hb2 : β ^ 2 < 1 := by nlinarith
  have hb : 1 - β ≠ 0 := by linarith
  have hb' : 1 + β ≠ 0 := by linarith
  have := (hasSum_geometric_of_lt_one (by positivity) hb2).mul_left
    ((1 - β) ^ 2 * β ^ d)
  convert this using 1
  · funext l
    rw [pow_add, ← pow_mul, mul_comm 2 l, pow_mul]
    ring
  · have : 1 - β ^ 2 = (1 - β) * (1 + β) := by ring
    rw [this]
    field_simp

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
