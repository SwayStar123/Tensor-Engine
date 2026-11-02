/- One step of the real-ratio recursion unfolded: the next coefficients and covariances in terms of the stage input
   X, the masked reverse Gram G and the cross vector b, and the stage covariance written through those inputs. -/
import TensorEngine.Proofs.VardimReal.RealRecursionLaw

open MeasureTheory ProbabilityTheory Finset
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ)

theorem Spec.stage_succ_coef (k i j : ℕ) : (S.stage ρ (k + 1)).coef i j =
    if i = k then (if hj : j < k then (S.stage ρ k).coefVec S ρ k ⟨j, hj⟩ else 0) else (S.stage ρ k).coef i j :=
  rfl

theorem Spec.stage_succ_cov_new (k : ℕ) {i j : ℕ} (hij : (i = k ∧ j ≤ k) ∨ (j = k ∧ i ≤ k)) :
    (S.stage ρ (k + 1)).cov i j = if S.sameClass i j then S.hatScale ρ i * (S.stage ρ k).expect k
      (fun h => (S.stage ρ k).input S k i h * (S.stage ρ k).input S k j h) else 0 := by
  simp only [Spec.stage, Stage.step, hij, ↓reduceIte]

theorem Stage.gram_isSelfAdjoint (st : Stage) (k : ℕ) : IsSelfAdjoint (st.gram S k) :=
  Matrix.IsHermitian.ext fun i j => by
    simp only [Stage.gram, Matrix.of_apply, star_trivial, and_comm, mul_comm]

theorem Stage.gram_row_eq_zero (st : Stage) {k : ℕ} {i : Fin k} (hi : ¬S.reverse k i) (j : Fin k) :
    st.gram S k i j = 0 := by
  simp only [Stage.gram, Matrix.of_apply, ite_eq_right (fun h : _ ∧ _ => hi h.1)]

/-- X_i read from the rows of length k is X_i read from its own prefix. -/
theorem Stage.input_eq (st : Stage) {k i : ℕ} (hik : i ≤ k) (h : ℕ → ℝ) :
    st.input S k i h = S.rowInput (S.row st.coef h i) i :=
  Spec.rowInput_row_of_le S _ h hik

/-- The stage-k hat covariance: t_i E_k[X_i X_l] within a class, 0 across classes. -/
theorem Spec.stage_cov_eq {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) (hρ : ∀ c, 0 < ρ c) {k : ℕ}
    (hk : k ≤ T) {i l : ℕ} (hi : i < k) (hl : l < k) :
    (S.stage ρ k).cov i l = if S.sameClass i l then S.hatScale ρ i * (S.stage ρ k).expect k
      (fun h => (S.stage ρ k).input S k i h * (S.stage ρ k).input S k l h) else 0 := by
  set m := max i l
  rw [Spec.cov_eq S ρ (T := k) (m := m) (by omega) (by omega) (by omega) (by omega)]
  simp_rw [(S.stage ρ k).input_eq S hi.le, (S.stage ρ k).input_eq S hl.le]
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

end TensorEngine.VardimReal
