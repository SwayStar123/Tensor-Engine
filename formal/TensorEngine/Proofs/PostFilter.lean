/- Proofs for the post-filter clock certificates generated from `tensor_engine/claims/post_filter.py`. -/
import TensorEngine.Generated.PostFilter
import TensorEngine.Proofs.Gelu.Cdf

namespace TensorEngine

open Ops

private lemma tail_sum (μ : ℝ) (p : ℕ) (h0 : 0 ≤ μ) (hμ : μ < 1) (hp : 0 < p) :
    HasSum (fun j : ℕ => ((1 - μ) * μ ^ (j + 2)) ^ p)
      ((1 - μ) ^ p * μ ^ (2 * p) / (1 - μ ^ p)) := by
  have hpow0 : 0 ≤ μ ^ p := pow_nonneg h0 p
  have hpow1 : μ ^ p < 1 := pow_lt_one₀ h0 hμ (Nat.ne_of_gt hp)
  have hs := (hasSum_geometric_of_lt_one hpow0 hpow1).mul_left ((1 - μ) ^ p * μ ^ (2 * p))
  convert hs using 1
  · funext j
    simp only [mul_pow, pow_add]
    ring
  · rw [div_eq_mul_inv]

private lemma complete_sum (μ : ℝ) (p : ℕ) (h0 : 0 ≤ μ) (hμ : μ < 1) (hp : 0 < p) :
    HasSum (fun j => (match j with
      | 0 => 1 - μ ^ 2
      | k + 1 => (1 - μ) * μ ^ (k + 2)) ^ p)
      ((1 - μ ^ 2) ^ p + (1 - μ) ^ p * μ ^ (2 * p) / (1 - μ ^ p)) := by
  rw [← hasSum_nat_add_iff' 1]
  simpa using tail_sum μ p h0 hμ hp

theorem post_filter_moments_identity_holds : post_filter_moments_identity := by
  intro μ B h0 h1 hB
  dsimp
  have hlead : 0 < 1 - μ ^ 2 := by nlinarith [sq_nonneg μ]
  have hS2 : 0 < (1 - μ ^ 2) ^ 2 + (1 - μ) ^ 2 * μ ^ 4 / (1 - μ ^ 2) := by positivity
  have hS3 : 0 < (1 - μ ^ 2) ^ 3 + (1 - μ) ^ 3 * μ ^ 6 / (1 - μ ^ 3) := by
    have : 0 < 1 - μ ^ 3 := by nlinarith [sq_nonneg μ, mul_self_nonneg (1 + μ)]
    positivity
  have hp4 : μ ^ 4 < 1 := pow_lt_one₀ h0 h1 (by norm_num)
  have hS4 : 0 < (1 - μ ^ 2) ^ 4 + (1 - μ) ^ 4 * μ ^ 8 / (1 - μ ^ 4) := by positivity
  refine ⟨complete_sum μ 2 h0 h1 (by norm_num), complete_sum μ 3 h0 h1 (by norm_num),
    complete_sum μ 4 h0 h1 (by norm_num), ?_, ?_, ?_, ?_⟩
  · positivity
  · positivity
  · exact div_mul_cancel₀ _ (ne_of_gt (Real.rpow_pos_of_pos hS2 _))
  · exact div_mul_cancel₀ _ (ne_of_gt hS4)

theorem post_filter_joint_clock_algebra_identity_holds : post_filter_joint_clock_algebra_identity := by
  intro κ _ _
  dsimp
  constructor
  · ring
  constructor
  · ring
  · ring

theorem post_filter_joint_clock_algebra_scaling_holds : post_filter_joint_clock_algebra_scaling := by
  intro κ unit
  ring

theorem post_filter_response_exponent_algebra_identity_holds : post_filter_response_exponent_algebra_identity := by
  intro m g h
  dsimp
  constructor
  · ring
  constructor <;> linarith

theorem post_filter_response_exponent_algebra_scaling_holds : post_filter_response_exponent_algebra_scaling := by
  intro m unit
  ring

theorem post_filter_sign_response_identity_holds : post_filter_sign_response_identity := by
  intro s hs
  have hzero : ∀ f : ℝ, |f| < s → (Real.sign (f + s) + Real.sign (f - s)) / 2 = 0 := by
    intro f hf
    rw [Real.sign_of_pos (by rw [abs_lt] at hf; linarith),
      Real.sign_of_neg (by rw [abs_lt] at hf; linarith)]
    norm_num
  refine ⟨?_, hzero, ?_⟩
  · have hi : HasDerivAt (fun f : ℝ => f / s) (1 / s) 0 := by
      simpa [div_eq_mul_inv, mul_comm] using (hasDerivAt_id 0).div_const s
    have hcdf : HasDerivAt normCdf (normPdf 0) (0 / s) := by
      simpa using Gelu.hasDerivAt_normCdf 0
    have hresp := (hcdf.comp 0 hi).const_mul 2 |>.sub_const 1
    have hconst : 2 * normPdf 0 = Real.sqrt (2 / Real.pi) := by
      rw [normPdf]
      rw [Real.sqrt_div (by positivity), Real.sqrt_mul (by positivity)]
      have h2 : Real.sqrt (2 : ℝ) ^ 2 = 2 := Real.sq_sqrt (by positivity)
      have hp : Real.sqrt Real.pi ≠ 0 := ne_of_gt (Real.sqrt_pos.2 Real.pi_pos)
      have htwo : Real.sqrt (2 : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 (by positivity))
      field_simp
      norm_num at ⊢
    rw [← hconst]
    convert hresp using 1
    · funext x
      simp [div_eq_mul_inv]
    · ring
  · apply (hasDerivAt_const (x := 0) (c := 0)).congr_of_eventuallyEq
    filter_upwards [Metric.ball_mem_nhds 0 hs] with f hf
    rw [Metric.mem_ball, dist_zero_right] at hf
    exact hzero f hf

end TensorEngine
