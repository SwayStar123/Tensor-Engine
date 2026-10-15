/- Proofs for the post-filter clock certificates generated from `tensor_engine/claims/post_filter.py`. -/
import TensorEngine.Generated.PostFilter

namespace TensorEngine

open Ops

private lemma tail_sum (μ : ℝ) (p : ℕ) (h0 : 0 ≤ μ) (hμ : μ < 1) (hp : 0 < p) :
    HasSum (fun j : ℕ => ((1 - μ) * μ ^ (j + 2)) ^ p)
      ((1 - μ) ^ p * μ ^ (2 * p) / (1 - μ ^ p)) := by
  have hpow0 : 0 ≤ μ ^ p := pow_nonneg h0 p
  have hpow1 : μ ^ p < 1 := pow_lt_one₀ h0 hμ (Nat.ne_of_gt hp)
  have hg := hasSum_geometric_of_lt_one hpow0 hpow1
  have hs := hg.mul_left ((1 - μ) ^ p * μ ^ (2 * p))
  convert hs using 1
  · funext j
    simp only [mul_pow, pow_add]
    ring
  · rw [div_eq_mul_inv]

theorem post_filter_moments_identity_holds : post_filter_moments_identity := by
  intro μ B h0 h1
  dsimp
  refine ⟨tail_sum μ 2 h0 h1 (by norm_num), tail_sum μ 3 h0 h1 (by norm_num),
    tail_sum μ 4 h0 h1 (by norm_num), ?_, rfl, rfl⟩
  ring

theorem post_filter_joint_clock_identity_holds : post_filter_joint_clock_identity := by
  intro κ
  dsimp
  constructor
  · ring
  constructor
  · ring
  constructor <;> ring

theorem post_filter_joint_clock_scaling_holds : post_filter_joint_clock_scaling := by
  intro κ unit
  ring

theorem post_filter_two_moment_identity_holds : post_filter_two_moment_identity := by
  intro m Γ h
  dsimp
  constructor
  · ring
  constructor
  · linarith
  constructor
  · ring
  constructor
  · ring
  · linear_combination -h / 2

theorem post_filter_two_moment_scaling_holds : post_filter_two_moment_scaling := by
  intro m unit
  ring

theorem post_filter_sign_response_identity_holds : post_filter_sign_response_identity := by
  intro s hs
  constructor
  · have hi : HasDerivAt (fun f : ℝ => f / s) (1 / s) 0 := by
      simpa [div_eq_mul_inv, mul_comm] using (hasDerivAt_id 0).div_const s
    have hcdf : HasDerivAt normCdf (normPdf 0) (0 / s) := by
      simpa using Gelu.hasDerivAt_normCdf 0
    have hc := hcdf.comp 0 hi
    have hresp := hc.const_mul 2 |>.sub_const 1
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
  · exact hasDerivAt_const (x := 0) (c := 0)

theorem post_filter_linear_surrogate_identity_holds : post_filter_linear_surrogate_identity := by
  intro m Γ η hη hmatch
  constructor
  · linarith
  · linarith

end TensorEngine
