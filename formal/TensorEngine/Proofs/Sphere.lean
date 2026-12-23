import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Module

/-! Sphere identities used by the executed quadratic norm transfers. -/
noncomputable section
namespace TensorEngine.Sphere
open scoped RealInnerProductSpace
variable {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def tangent (u : E) := (Submodule.span ℝ ({u} : Set E))ᗮ

def tilt (τ : ℝ) (x w v : E) := v - (τ * ⟪w, v⟫) • x

def remove (w g : E) := g - (⟪w, g⟫ / ‖w‖ ^ 2) • w

def rate (d ε s : ℝ) := (s ^ d + ε) ^ (-d⁻¹)

def weight (d ε s : ℝ) := s ^ d / (s ^ d + ε)

def damp (d ε s : ℝ) := s * rate d ε s

variable {d ε s : ℝ}

/-- High-branch interpolation, also with the executable ops' zero-division convention. -/
lemma damp_weight (hd : 0 < d) (he : 0 ≤ ε) (hs : 0 ≤ s) :
    damp d ε s = weight d ε s ^ d⁻¹ := by
  have ht := Real.rpow_nonneg hs d
  rw [weight, Real.div_rpow ht (add_nonneg ht he), Real.rpow_rpow_inv hs hd.ne', damp, rate,
    Real.rpow_neg (add_nonneg ht he), div_eq_mul_inv]

lemma norm_cut (u v : E) (s : ℝ) :
    ‖u - s • v‖ ^ 2 = ‖u‖ ^ 2 - 2 * s * ⟪v, u⟫ + s ^ 2 * ‖v‖ ^ 2 := by
  rw [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
    real_inner_smul_right, real_inner_comm]
  ring

lemma remove_sq (w g : E) :
    ‖remove w g‖ ^ 2 = ‖g‖ ^ 2 - ⟪w, g⟫ ^ 2 / ‖w‖ ^ 2 := by
  rw [remove, norm_cut]
  by_cases hw : w = 0
  · simp [hw]
  have := norm_pos_iff.mpr hw
  field_simp
  ring

lemma tilt_lower (x w g : E) (τ : ℝ) : ‖remove x g‖ ≤ ‖tilt τ x w g‖ := by
  apply le_of_sq_le_sq _ (norm_nonneg _)
  rw [remove_sq, tilt, norm_cut]
  by_cases hx : x = 0
  · simp [hx]
  have := norm_pos_iff.mpr hx
  field_simp
  linarith only [sq_nonneg (⟪x, g⟫ - τ * ⟪w, g⟫ * ‖x‖ ^ 2)]

variable {x w : E}
variable [FiniteDimensional ℝ E]

lemma product_rule {r : E → ℝ} {τ : ℝ}
    (diff : HasFDerivAt r ((-r x * τ) • innerSL ℝ w) x) :
    let F (z : E) := r z • z
    DifferentiableAt ℝ F x ∧ (∀ v, fderiv ℝ F x v = r x • tilt τ x w v) ∧
    ∀ g, (fderiv ℝ F x).adjoint g = r x • tilt τ w x g := by
  have h := diff.fun_smul (hasFDerivAt_id (𝕜 := ℝ) x)
  simp only [id_eq] at h
  have d (v : E) : fderiv ℝ (fun z => r z • z) x v = r x • tilt τ x w v := by
    rw [h.fderiv]
    simp [tilt]
    module
  refine ⟨h.differentiableAt, d, fun g => ?_⟩
  apply ext_inner_right ℝ
  intro v
  rw [ContinuousLinearMap.adjoint_inner_left, d]
  simp only [tilt, inner_sub_left, inner_sub_right, real_inner_smul_left, real_inner_smul_right,
    real_inner_comm x g]
  ring

end TensorEngine.Sphere
