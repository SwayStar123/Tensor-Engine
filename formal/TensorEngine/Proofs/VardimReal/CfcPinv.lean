/- The spectral pseudo-inverse G⁺ = cfc (x ↦ x⁻¹) G of a symmetric matrix: the normal equations it solves, its range
   and its contraction property, as used by the coefficients γ⁻¹ G⁺ b of the real-ratio recursion. -/
import Mathlib.Analysis.Matrix.HermitianFunctionalCalculus
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.InnerProductSpace.PiL2

open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.VardimReal

variable {n : Type*} [Fintype n] [DecidableEq n] (G : Matrix n n ℝ)

private theorem cont_spec (f : ℝ → ℝ) : ContinuousOn f (spectrum ℝ G) :=
  (Matrix.finite_spectrum G).continuousOn f

/-- G G⁺ G = G for the spectral pseudo-inverse of a symmetric matrix. -/
theorem mul_cfc_inv_mul (hG : IsSelfAdjoint G) : G * cfc (·⁻¹ : ℝ → ℝ) G * G = G := by
  have hi : ContinuousOn (fun x : ℝ => x) (spectrum ℝ G) := continuousOn_id
  have h1 := cfc_mul (fun x : ℝ => x) (·⁻¹ : ℝ → ℝ) G hi (cont_spec G _)
  have h2 := cfc_mul (fun x : ℝ => x * x⁻¹) (fun x : ℝ => x) G (hi.mul (cont_spec G _)) hi
  rw [cfc_id' ℝ G] at h1 h2
  rw [← h1, ← h2]
  nth_rw 2 [← cfc_id' ℝ G]
  refine cfc_congr fun x _ => ?_
  by_cases hx : x = 0
  · simp [hx]
  · field_simp

/-- G⁺ = G G⁺ G⁺: the pseudo-inverse maps into the range of G. -/
theorem cfc_inv_eq_mul (hG : IsSelfAdjoint G) :
    cfc (·⁻¹ : ℝ → ℝ) G = G * (cfc (·⁻¹ : ℝ → ℝ) G * cfc (·⁻¹ : ℝ → ℝ) G) := by
  have hi : ContinuousOn (fun x : ℝ => x) (spectrum ℝ G) := continuousOn_id
  have h1 := cfc_mul (·⁻¹ : ℝ → ℝ) (·⁻¹ : ℝ → ℝ) G (cont_spec G _) (cont_spec G _)
  have h2 := cfc_mul (fun x : ℝ => x) (fun x : ℝ => x⁻¹ * x⁻¹) G hi ((cont_spec G _).mul (cont_spec G _))
  rw [cfc_id' ℝ G] at h2
  rw [← h1, ← h2]
  refine cfc_congr fun x _ => ?_
  by_cases hx : x = 0
  · simp [hx]
  · field_simp

private theorem cfc_inv_mul_eq (hG : IsSelfAdjoint G) :
    cfc (·⁻¹ : ℝ → ℝ) G * G = cfc (fun x : ℝ => x⁻¹ * x) G := by
  rw [cfc_mul _ _ G (cont_spec G _) (cont_spec G _), cfc_id' ℝ G]

private theorem cfc_inv_mul_transpose (hG : IsSelfAdjoint G) :
    (cfc (·⁻¹ : ℝ → ℝ) G * G)ᵀ = cfc (·⁻¹ : ℝ → ℝ) G * G := by
  have hQ := cfc_inv_mul_eq G hG
  rw [← Matrix.conjTranspose_eq_transpose_of_trivial, hQ]
  exact (IsSelfAdjoint.cfc (f := fun x : ℝ => x⁻¹ * x) (a := G)).star_eq

/-- G⁺G is an orthogonal projection, hence a contraction. -/
theorem norm_cfc_inv_mul_mulVec_le (hG : IsSelfAdjoint G) (x : n → ℝ) :
    ‖WithLp.toLp 2 ((cfc (·⁻¹ : ℝ → ℝ) G * G) *ᵥ x)‖ ≤ ‖WithLp.toLp 2 x‖ := by
  set Q := cfc (·⁻¹ : ℝ → ℝ) G * G
  have hQ : Q = cfc (fun x : ℝ => x⁻¹ * x) G := cfc_inv_mul_eq G hG
  have hQQ : Q * Q = Q := by
    rw [hQ, ← cfc_mul _ _ G (cont_spec G _) (cont_spec G _)]
    refine cfc_congr fun x _ => ?_
    by_cases hx : x = 0
    · simp [hx]
    · field_simp
  have hin : inner ℝ (WithLp.toLp 2 (Q *ᵥ x)) (WithLp.toLp 2 (Q *ᵥ x)) =
      inner ℝ (WithLp.toLp 2 x) (WithLp.toLp 2 (Q *ᵥ x)) := by
    simp only [EuclideanSpace.inner_eq_star_dotProduct, star_trivial]
    rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, cfc_inv_mul_transpose G hG, Matrix.mulVec_mulVec,
      hQQ, dotProduct_comm]
  have key : ‖WithLp.toLp 2 (Q *ᵥ x)‖ ^ 2 ≤ ‖WithLp.toLp 2 x‖ * ‖WithLp.toLp 2 (Q *ᵥ x)‖ := by
    rw [← real_inner_self_eq_norm_sq, hin]
    exact real_inner_le_norm _ _
  nlinarith [norm_nonneg (WithLp.toLp 2 (Q *ᵥ x)), norm_nonneg (WithLp.toLp 2 x)]

variable {G}

/-- With b = G w, the coefficients κ G⁺ b solve the normal equations G a = κ b. -/
theorem mulVec_cfc_inv_normal (hG : IsSelfAdjoint G) {b w : n → ℝ} (hb : b = G *ᵥ w) (κ : ℝ) :
    G *ᵥ (κ • cfc (·⁻¹ : ℝ → ℝ) G *ᵥ b) = κ • b := by
  rw [Matrix.mulVec_smul, hb, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, mul_cfc_inv_mul G hG]

/-- G⁺ b vanishes on every index whose row of G is zero. -/
theorem cfc_inv_mulVec_eq_zero (hG : IsSelfAdjoint G) {i : n} (hi : ∀ j, G i j = 0) (b : n → ℝ) :
    (cfc (·⁻¹ : ℝ → ℝ) G *ᵥ b) i = 0 := by
  rw [cfc_inv_eq_mul G hG, ← Matrix.mulVec_mulVec]
  simp [Matrix.mulVec, dotProduct, hi]

end TensorEngine.VardimReal
