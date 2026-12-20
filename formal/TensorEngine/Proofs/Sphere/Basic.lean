import TensorEngine.Proofs.Sphere.Defs
import Mathlib.Tactic.Module

noncomputable section
namespace TensorEngine.Sphere
open scoped RealInnerProductSpace
variable {E Y : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup Y] [InnerProductSpace ℝ Y]

lemma dir_norm {x : E} (hx : x ≠ 0) : ‖dir x‖ = 1 := by
  rw [dir, norm_smul, Real.norm_of_nonneg (by positivity), inv_mul_cancel₀ (norm_ne_zero_iff.mpr hx)]

lemma dir_scale {x : E} (hx : x ≠ 0) : ‖x‖ • dir x = x :=
  smul_inv_smul₀ (norm_ne_zero_iff.mpr hx) _

lemma dir_ray (x : E) {c : ℝ} (hc : 0 < c) : dir (c • x) = dir x := by
  rw [dir, dir, norm_smul, Real.norm_of_nonneg hc.le, smul_smul, mul_inv_rev,
    mul_assoc, inv_mul_cancel₀ hc.ne', mul_one]

lemma represent {Ω : Set E} (hΩ : Cone Ω) {F : E → Y} (h : Invariant Ω F)
    {x : E} (hx : x ∈ Ω) {a : ℝ} (ha : 0 < a) : F x = a • profile a F (dir x) := by
  rw [profile, smul_inv_smul₀ ha.ne', dir, h x hx _ (inv_pos.mpr (norm_pos_iff.mpr (hΩ.ne x hx)))]

lemma value {Ω : Set E} (hΩ : Cone Ω) {F : E → Y} (h : Invariant Ω F)
    {x : E} (hx : x ∈ Ω) {a b B : ℝ} (ha : 0 < a) (hb : 0 ≤ b)
    (test : b ≤ ‖profile a F (dir x)‖ ∧ ‖profile a F (dir x)‖ ≤ B) :
    ‖F x‖ ^ 2 = a ^ 2 * ‖profile a F (dir x)‖ ^ 2 ∧
    (a * b) ^ 2 ≤ ‖F x‖ ^ 2 ∧ ‖F x‖ ^ 2 ≤ (a * B) ^ 2 := by
  rw [represent hΩ h hx ha, norm_smul, Real.norm_of_nonneg ha.le]
  exact ⟨mul_pow .., pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_left test.1 ha.le) _,
    pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_left test.2 ha.le) _⟩

lemma chord {u v : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) (s p : ℝ) :
    ‖p • v - s • u‖ ^ 2 = (p - s) ^ 2 + p * s * ‖v - u‖ ^ 2 := by
  simp only [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, real_inner_smul_left,
    real_inner_smul_right, hu, hv, mul_one, sq_abs]
  ring

lemma angles {x y : E} (hx : x ≠ 0) (hy : y ≠ 0) :
    transverse x y / (‖y‖ / ‖x‖) ≤ ‖dir y - dir x‖ ∧
    ∀ a : ℝ, 0 < a → a ≤ axial x y → ‖dir y - dir x‖ ≤ transverse x y / a := by
  have hp := norm_pos_iff.mpr hx
  have hq := norm_pos_iff.mpr hy
  have dot : axial x y * ‖x‖ ^ 2 = ⟪x, y⟫ := by
    rw [axial, inner_sub_right, real_inner_self_eq_norm_sq]
    field_simp
    ring
  have expand : ∀ s : ℝ, ‖y - s • x‖ ^ 2 =
      ‖y‖ ^ 2 - 2 * s * (axial x y * ‖x‖ ^ 2) + (s * ‖x‖) ^ 2 := by
    intro s
    rw [norm_sub_sq_real, real_inner_smul_right, real_inner_comm x y, dot, norm_smul,
      Real.norm_eq_abs, mul_pow, sq_abs]
    ring
  constructor
  · rw [transverse, div_div_div_cancel_right₀ hp.ne', div_le_iff₀ hq, mul_comm, ←
      Real.norm_of_nonneg hq.le, ← norm_smul, smul_sub,
      dir_scale hy, dir, smul_smul, ← div_eq_mul_inv]
    apply le_of_sq_le_sq _ (norm_nonneg _)
    rw [expand, expand]
    nlinarith only [sq_nonneg ((‖y‖ / ‖x‖ - axial x y) * ‖x‖)]
  · intro a ha hag
    have hg := ha.trans_le hag
    have H : axial x y * ‖x‖ ≤ ‖y‖ := by
      apply le_of_sq_le_sq _ hq.le
      apply le_of_mul_le_mul_right _ (sq_pos_of_pos hp)
      have cs := real_inner_mul_inner_self_le x y
      rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, ← dot] at cs
      linarith only [cs]
    have eq := chord (dir_norm hx) (dir_norm hy) (axial x y * ‖x‖) ‖y‖
    rw [dir_scale hy, mul_smul, dir_scale hx] at eq
    rw [transverse, le_div_iff₀ ha, le_div_iff₀ hp, mul_assoc]
    apply le_of_sq_le_sq _ (norm_nonneg _)
    rw [eq, mul_pow]
    have h : a * ‖x‖ ≤ axial x y * ‖x‖ := by gcongr
    have h' : (a * ‖x‖) ^ 2 ≤ ‖y‖ * (axial x y * ‖x‖) := by
      rw [sq]
      exact mul_le_mul (h.trans H) h (by positivity) hq.le
    linarith only [mul_le_mul_of_nonneg_left h' (sq_nonneg ‖dir y - dir x‖),
      sq_nonneg (‖y‖ - axial x y * ‖x‖)]

lemma change {Ω : Set E} (hΩ : Cone Ω) {F : E → Y} (h : Invariant Ω F)
    {x y : E} (hx : x ∈ Ω) (hy : y ∈ Ω) {a B J : ℝ} (ha : 0 < a)
    (bx : ‖profile a F (dir x)‖ ≤ B) (by' : ‖profile a F (dir y)‖ ≤ B)
    (lip : ‖profile a F (dir y) - profile a F (dir x)‖ ≤ J * ‖dir y - dir x‖) :
    ‖F y - F x‖ ≤ a * min (2 * B) (J * ‖dir y - dir x‖) ∧
    ‖F y - F x‖ ^ 2 ≤ a ^ 2 * min (4 * B ^ 2) (J ^ 2 * ‖dir y - dir x‖ ^ 2) := by
  rw [represent hΩ h hx ha, represent hΩ h hy ha, ← smul_sub, norm_smul, Real.norm_of_nonneg ha.le]
  have sat := (norm_sub_le _ _).trans ((add_le_add by' bx).trans (two_mul B).ge)
  refine ⟨mul_le_mul_of_nonneg_left (le_min sat lip) ha.le, ?_⟩
  rw [mul_pow]
  apply mul_le_mul_of_nonneg_left _ (sq_nonneg a)
  exact le_min (by linarith only [pow_le_pow_left₀ (norm_nonneg _) sat 2])
    (by simpa only [mul_pow] using pow_le_pow_left₀ (norm_nonneg _) lip 2)

end TensorEngine.Sphere
