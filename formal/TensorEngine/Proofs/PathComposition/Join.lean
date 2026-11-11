/- Affine joins have no second difference; a bilinear join or a curved op after a sum does. -/
import TensorEngine.Proofs.PathComposition.Defs
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.LinearAlgebra.AffineSpace.AffineMap
namespace TensorEngine.PathComposition

/-- An affine map of a row with no second difference keeps none. -/
theorem affine_comp {A B V W : Type*} [AddCommGroup V] [Module ℝ V] [AddCommGroup W] [Module ℝ W]
    (Φ : V →ᵃ[ℝ] W) (F : A → B → V) (a₀ : A) (b₀ : B) (a : A) (b : B)
    (h : secondDiff F a₀ b₀ a b = 0) : secondDiff (fun a b => Φ (F a b)) a₀ b₀ a b = 0 := by
  have key : ∀ x y : V, Φ x - Φ y = Φ.linear (x - y) := fun x y => by
    simpa using (AffineMap.linearMap_vsub Φ x y).symm
  have : secondDiff (fun a b => Φ (F a b)) a₀ b₀ a b = Φ.linear (secondDiff F a₀ b₀ a b) := by
    simp only [secondDiff]
    rw [show Φ (F a b) - Φ (F a b₀) - Φ (F a₀ b) + Φ (F a₀ b₀)
      = (Φ (F a b) - Φ (F a b₀)) - (Φ (F a₀ b) - Φ (F a₀ b₀)) by abel, key, key, ← map_sub]
    congr 1
    abel
  rw [this, h, map_zero]

theorem affine_join {A B V W : Type*} [AddCommGroup V] [Module ℝ V] [AddCommGroup W] [Module ℝ W]
    (Ψ : V →ᵃ[ℝ] W) (G : A → V) (H : B → V) (a₀ : A) (b₀ : B) (a : A) (b : B) :
    secondDiff (fun a b => Ψ (G a + H b)) a₀ b₀ a b = 0 := by
  apply affine_comp
  simp only [secondDiff]
  abel

theorem mul_join (a b : ℝ) (ha : a ≠ 0) (hb : b ≠ 0) :
    secondDiff (fun a b : ℝ => a * b) 0 0 a b ≠ 0 := by
  simpa [secondDiff] using mul_ne_zero ha hb

theorem square_after_sum (a b : ℝ) (ha : a ≠ 0) (hb : b ≠ 0) :
    secondDiff (fun a b : ℝ => (a + b) ^ 2) 0 0 a b ≠ 0 := by
  have : secondDiff (fun a b : ℝ => (a + b) ^ 2) 0 0 a b = 2 * (a * b) := by
    simp only [secondDiff]
    ring
  rw [this]
  exact mul_ne_zero two_ne_zero (mul_ne_zero ha hb)

theorem normalise_after_sum {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (a b : E)
    (ha : a ≠ 0) (hb : b ≠ 0) (hab : inner ℝ a b = 0) :
    secondDiff (fun a b : E => ‖a + b‖⁻¹ • (a + b)) 0 0 a b ≠ 0 := by
  intro h
  simp only [secondDiff, add_zero, zero_add, norm_zero, inv_zero, smul_zero] at h
  have hna : 0 < ‖a‖ := norm_pos_iff.mpr ha
  have hnb : 0 < ‖b‖ := norm_pos_iff.mpr hb
  have hsq : ‖a + b‖ ^ 2 = ‖a‖ ^ 2 + ‖b‖ ^ 2 := by
    rw [sq, sq, sq]
    exact norm_add_sq_eq_norm_sq_add_norm_sq_of_inner_eq_zero a b hab
  have hlt : ‖a‖ < ‖a + b‖ := by
    apply lt_of_pow_lt_pow_left₀ 2 (norm_nonneg _)
    rw [hsq]
    nlinarith
  have hpos : 0 < ‖a + b‖ := hna.trans hlt
  have hba : inner ℝ b a = 0 := by rw [real_inner_comm]; exact hab
  have h2 := congrArg (fun v => inner ℝ v a) h
  simp only [inner_sub_left, inner_add_left, inner_smul_left, hba, real_inner_self_eq_norm_sq,
    RCLike.conj_to_real, inner_zero_left, mul_zero, sub_zero, add_zero] at h2
  have h3 : ‖a + b‖⁻¹ * ‖a‖ ^ 2 = ‖a‖⁻¹ * ‖a‖ ^ 2 := by linarith
  have h4 : ‖a + b‖⁻¹ = ‖a‖⁻¹ := mul_right_cancel₀ (pow_ne_zero 2 hna.ne') h3
  have := inv_injective h4
  linarith

end TensorEngine.PathComposition
