/- One step of the real-ratio recursion unfolded: the stage input X, the masked reverse Gram G, the cross vector b,
   the coefficients γ⁻¹ G⁺ b, and the spectral pseudo-inverse G⁺ they use. -/
import TensorEngine.Proofs.VardimReal.RealRecursionLaw

open MeasureTheory ProbabilityTheory Finset
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.VardimReal

section Pinv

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

theorem cfc_inv_mul_transpose (hG : IsSelfAdjoint G) :
    (cfc (·⁻¹ : ℝ → ℝ) G * G)ᵀ = cfc (·⁻¹ : ℝ → ℝ) G * G := by
  have hQ : cfc (·⁻¹ : ℝ → ℝ) G * G = cfc (fun x : ℝ => x⁻¹ * x) G := by
    rw [cfc_mul _ _ G (cont_spec G _) (cont_spec G _), cfc_id' ℝ G]
  rw [← Matrix.conjTranspose_eq_transpose_of_trivial, hQ]
  exact (IsSelfAdjoint.cfc (f := fun x : ℝ => x⁻¹ * x) (a := G)).star_eq

/-- G⁺G is an orthogonal projection, hence a contraction. -/
theorem norm_cfc_inv_mul_mulVec_le (hG : IsSelfAdjoint G) (x : n → ℝ) :
    ‖WithLp.toLp 2 ((cfc (·⁻¹ : ℝ → ℝ) G * G) *ᵥ x)‖ ≤ ‖WithLp.toLp 2 x‖ := by
  set Q := cfc (·⁻¹ : ℝ → ℝ) G * G
  have hQ : Q = cfc (fun x : ℝ => x⁻¹ * x) G := by
    rw [cfc_mul _ _ G (cont_spec G _) (cont_spec G _), cfc_id' ℝ G]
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

end Pinv

section Step

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ)

/-- The input X_i of instruction i in stage k, as a function of the hats. -/
def Spec.stageInput (k i : ℕ) (h : ℕ → ℝ) : ℝ := S.rowInput (S.row (S.stage ρ k).coef h k) i

/-- The masked reverse-history Gram matrix G of instruction k. -/
def Spec.gram (k : ℕ) : Matrix (Fin k) (Fin k) ℝ := Matrix.of fun i j =>
  if S.reverse k i ∧ S.reverse k j then
    (S.stage ρ k).expect k (fun h => S.stageInput ρ k i h * S.stageInput ρ k j h) else 0

/-- The cross moments b_i = E[ĥ_i X_k] of instruction k with its reverse hats. -/
def Spec.cross (k : ℕ) (i : Fin k) : ℝ :=
  if S.reverse k i then (S.stage ρ k).expect k (fun h => h i * S.stageInput ρ k k h) else 0

/-- The correction coefficients a = γ⁻¹ G⁺ b of instruction k. -/
def Spec.coefVec (k : ℕ) : Fin k → ℝ :=
  (S.aspect ρ k)⁻¹ • cfc (·⁻¹ : ℝ → ℝ) (S.gram ρ k) *ᵥ S.cross ρ k

theorem Spec.stage_succ_coef (k i j : ℕ) : (S.stage ρ (k + 1)).coef i j =
    if i = k then (if hj : j < k then S.coefVec ρ k ⟨j, hj⟩ else 0) else (S.stage ρ k).coef i j := rfl

theorem Spec.stage_succ_cov_new (k : ℕ) {i j : ℕ} (hij : (i = k ∧ j ≤ k) ∨ (j = k ∧ i ≤ k)) :
    (S.stage ρ (k + 1)).cov i j = if S.sameClass i j then
      S.hatScale ρ i * (S.stage ρ k).expect k (fun h => S.stageInput ρ k i h * S.stageInput ρ k j h)
      else 0 := by
  simp only [Spec.stage, Stage.step, hij, ↓reduceIte]
  rfl

theorem Spec.gram_isSelfAdjoint (k : ℕ) : IsSelfAdjoint (S.gram ρ k) :=
  Matrix.IsHermitian.ext fun i j => by
    simp only [Spec.gram, Matrix.of_apply, star_trivial, and_comm, mul_comm]

theorem Spec.gram_row_eq_zero {k : ℕ} {i : Fin k} (hi : ¬S.reverse k i) (j : Fin k) :
    S.gram ρ k i j = 0 := by
  simp only [Spec.gram, Matrix.of_apply, ite_eq_right (fun h : _ ∧ _ => hi h.1)]

/-- X_i read from the rows of length k is X_i read from its own prefix. -/
theorem Spec.stageInput_eq {k i : ℕ} (hik : i ≤ k) (h : ℕ → ℝ) :
    S.stageInput ρ k i h = S.rowInput (S.row (S.stage ρ k).coef h i) i :=
  rowInput_row_of_le S _ h hik

/-- The stage-k hat covariance: t_i E_k[X_i X_l] within a class, 0 across classes. -/
theorem Spec.stage_cov_eq {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (hρ : ∀ c, 0 < ρ c) {k : ℕ}
    (hk : k ≤ T) {i l : ℕ} (hi : i < k) (hl : l < k) :
    (S.stage ρ k).cov i l = if S.sameClass i l then
      S.hatScale ρ i * (S.stage ρ k).expect k (fun h => S.stageInput ρ k i h * S.stageInput ρ k l h)
      else 0 := by
  set m := max i l
  rw [cov_eq S ρ (T := k) (m := m) (by omega) (by omega) (by omega) (by omega)]
  simp_rw [S.stageInput_eq ρ hi.le, S.stageInput_eq ρ hl.le]
  set a := (S.stage ρ k).coef
  have hc : ∀ {j}, j ≤ m → j < k →
      Continuous fun v : EuclideanSpace ℝ (Fin m) => S.rowInput (S.row a (padHats v) j) j :=
    fun {j} hjm hjk => by
      obtain ⟨K, hK, hX⟩ := S.exists_prefixLip_rowInput P a (k := j) (i := j) (by omega) le_rfl (by omega)
      exact hX.continuous hK m
  rw [S.expect_stage_of_le ρ (P.mono hk) hρ (k := m) (by omega)]
  · intro h h' hh
    have hrow : ∀ {j}, j ≤ m → S.row a h j = S.row a h' j := fun hj =>
      S.row_congr (fun _ _ _ => rfl) fun i' hi' => hh i' (by omega)
    simp only [hrow (le_max_left i l), hrow (le_max_right i l)]
  · exact ((hc (le_max_left i l) hi).mul (hc (le_max_right i l) hl)).aestronglyMeasurable

end Step

end TensorEngine.VardimReal
