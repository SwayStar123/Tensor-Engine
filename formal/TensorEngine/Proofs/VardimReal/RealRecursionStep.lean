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

/-- X_i depends only on the first k hats. -/
theorem Stage.input_congr (st : Stage) {k : ℕ} (i : ℕ) {h h' : ℕ → ℝ} (hh : ∀ j < k, h j = h' j) :
    st.input S k i h = st.input S k i h' := by
  unfold Stage.input
  rw [S.row_congr (fun _ _ _ => rfl) hh]

/-- The cross vector b lies in the range of the Gram matrix G once it does on the reverse history (off it both
    vanish). -/
theorem Stage.cross_eq_gram_mulVec (st : Stage) {k : ℕ} {w : Fin k → ℝ}
    (hw : ∀ i : Fin k, S.reverse k i → st.cross S k i = (st.gram S k *ᵥ w) i) : st.cross S k = st.gram S k *ᵥ w := by
  funext i
  by_cases hi : S.reverse k i
  · exact hw i hi
  · simp only [Stage.cross, ite_eq_right hi, Matrix.mulVec, dotProduct, st.gram_row_eq_zero S hi, zero_mul,
      Finset.sum_const_zero]

/-- Hats H whose first m coordinates have the stage-m law: a function F of those coordinates has the stage
    expectation. -/
theorem Stage.integral_eq_expect {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (st : Stage) {m : ℕ}
    {H : Ω → ℕ → ℝ} (hH : AEMeasurable (fun ω => WithLp.toLp 2 fun t : Fin m => H ω t) μ)
    (hmap : μ.map (fun ω => WithLp.toLp 2 fun t : Fin m => H ω t) = multivariateGaussian 0 (st.hatCov m))
    {F : (ℕ → ℝ) → ℝ} (hF : ∀ h h', (∀ i < m, h i = h' i) → F h = F h')
    (hFm : AEStronglyMeasurable (fun v : EuclideanSpace ℝ (Fin m) => F (padHats v))
      (multivariateGaussian 0 (st.hatCov m))) :
    ∫ ω, F (H ω) ∂μ = st.expect m F := by
  have he : ∀ ω, F (H ω) = F (padHats (WithLp.toLp 2 fun t : Fin m => H ω t)) := fun ω =>
    hF _ _ fun i hi => by simp [padHats, hi]
  simp_rw [he]
  rw [Stage.expect, ← hmap, integral_map hH (hmap ▸ hFm)]

/-- The stage-k hat covariance: t_i E_k[X_i X_l] within a class, 0 across classes. -/
theorem Spec.stage_cov_eq {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c) {k : ℕ}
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
      obtain ⟨K, e, hX⟩ := S.exists_prefixPL_rowInput P a (k := j) (i := j) (by omega) le_rfl (by omega)
      exact hX.continuous m
  rw [S.expect_stage_of_le ρ (P.mono hk) hρ (k := m) (by omega)]
  · intro h h' hh
    have hrow : ∀ {j}, j ≤ m → S.row a h j = S.row a h' j := fun hj =>
      S.row_congr (fun _ _ _ => rfl) fun i' hi' => hh i' (by omega)
    simp only [hrow (le_max_left i l), hrow (le_max_right i l)]
  · exact ((hc (le_max_left i l) hi).mul (hc (le_max_right i l) hl)).aestronglyMeasurable

end TensorEngine.VardimReal
