import TensorEngine.Proofs.LongTraining.PivotConditional
import TensorEngine.Proofs.LongTraining.PivotBoundsStates

/-! Fresh-coordinate offsets inherit the physical preactivation moment bounds. -/

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX Limits

lemma plx_update_zero {k : ℕ} {F : (Fin k → ℝ) → ℝ} (hF : Plx F) (j : Fin k) :
    Plx (fun ξ => F (Function.update ξ j 0)) := by
  obtain ⟨L, p, hp⟩ := hF.pl
  apply LocPL.comp_pl hp (F := fun i (_ : ℝ) ξ => Function.update ξ j 0 i)
  intro i
  change Plx (fun ξ => Function.update ξ j 0 i)
  by_cases hi : i = j
  · subst i
    simpa using (plx_const (m := k) 0)
  · simpa only [Function.update_of_ne hi] using plx_coord i

lemma memLp_two_of_plx {k : ℕ} {F : (Fin k → ℝ) → ℝ} (hF : Plx F) :
    MemLp F 2 (stdPi k) := by
  obtain ⟨L, p, hp⟩ := hF.pl
  exact memLp_two_of_pl hp

lemma plx_forwardOffset (η : ℝ) (T t : ℕ) : Plx (forwardOffset η T t) := by
  exact plx_update_zero
    (plx_h1F_of_row lip_tanh lip_dtanh η T _ _
      (plx_tanh_row η T (fIdx T (t + 1))) (t + 1)) (forwardFresh T t)

lemma plx_backwardOffset (η : ℝ) (T t : ℕ) : Plx (backwardOffset η T t) := by
  exact plx_update_zero
    (plx_h2F_of_row lip_tanh lip_dtanh η T _ _
      (plx_tanh_row η T (bIdx T t)) t) (backwardFresh T t)

lemma plx_forwardSlope (η : ℝ) (T t : ℕ) : Plx (forwardSlope η T t) := by
  exact (plx_const _).mul ((plx_update_zero
    (plx_h1F_of_row lip_tanh lip_dtanh η T _ _
      (plx_tanh_row η T (fIdx T (t + 1))) t) (forwardFresh T t)).comp lip_dtanh)

lemma plx_backwardScale (η : ℝ) (T t : ℕ) : Plx (backwardScale η T t) := by
  exact (plx_const _).mul (plx_vF_of_row lip_tanh lip_dtanh η T _ _
    (plx_tanh_row η T (bIdx T t)) t)

lemma training_pg_diag (η : ℝ) (T : ℕ) {k j : ℕ} (hj : j < k) :
    pg (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) 0 j j =
      trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T j := by
  rw [pg_star_chol (tMat T) (tTr T) (fun _ => 1)
    (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
    (jointPL_tPhi lip_tanh lip_dtanh lip_dlogistic) hj le_rfl,
    piv_stage (jointPL_tPhi lip_tanh lip_dtanh lip_dlogistic) hj]
  rfl

lemma forwardSlope_eq (η : ℝ) (T t : ℕ) (ξ : Fin (fIdx T (t + 1)) → ℝ) :
    forwardSlope η T t ξ = -η * trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t) *
      (1 - Real.tanh (h1F Real.tanh (fun x => 1 - Real.tanh x ^ 2) η T
        (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T (t + 1)) ξ)
        (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T (t + 1))) t) ^ 2) := by
  unfold forwardSlope
  rw [training_pg_diag η T (bIdx_lt_fIdx_succ T t),
    h1F_fresh_invariant _ _ _ _ _ (forwardFresh T t) rfl]

lemma backwardSlope_eq (η : ℝ) (T t : ℕ) :
    backwardSlope η T t = trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T t) :=
  training_pg_diag η T (fIdx_lt_bIdx T t)

lemma fresh_affine_offset_second_moment_le {k : ℕ} (j : Fin k)
    {H A B : (Fin k → ℝ) → ℝ} (hH : Integrable (fun ξ => H ξ ^ 2) (stdPi k))
    (hA : ∀ ξ z, A (Function.update ξ j z) = A ξ)
    (heq : ∀ ξ z, H (Function.update ξ j z) = A ξ + B ξ * z) :
    (∫ ξ, A ξ ^ 2 ∂stdPi k) ≤ ∫ ξ, H ξ ^ 2 ∂stdPi k := by
  apply integral_lower_of_fresh_coordinate j hH (fun _ => sq_nonneg _)
    (fun ξ z => congrArg (fun x : ℝ => x ^ 2) (hA ξ z))
  intro ξ
  simp_rw [heq]
  rw [gaussian_affine_second_moment]
  nlinarith [sq_nonneg (B ξ)]

theorem forwardOffset_second_moment_le (η : ℝ) {T t : ℕ} (ht : t + 1 ≤ T) :
    (∫ ξ, forwardOffset η T t ξ ^ 2 ∂stdPi (fIdx T (t + 1))) ≤ mlpH1MomentBound η T (t + 1) := by
  let H := fun ξ => h1F Real.tanh (fun x => 1 - Real.tanh x ^ 2) η T
    (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T (t + 1)) ξ)
    (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T (t + 1))) (t + 1)
  have hH : Integrable (fun ξ => H ξ ^ 2) (stdPi (fIdx T (t + 1))) :=
    (memLp_two_of_plx (plx_h1F_of_row lip_tanh lip_dtanh η T _ _
      (plx_tanh_row η T (fIdx T (t + 1))) (t + 1))).integrable_sq
  have h := fresh_affine_offset_second_moment_le (forwardFresh T t) hH
    (A := forwardOffset η T t) (B := forwardSlope η T t)
    (by intro ξ z; simp only [forwardOffset, Function.update_idem])
    (fun ξ z => h1F_fresh_affine _ _ _ _ _ (forwardFresh T t) rfl ξ z)
  exact h.trans (tanh_h1_second_moment_le η T (fIdx_lt_tK T ht).le (t + 1))

theorem backwardOffset_second_moment_le (η : ℝ) {T t : ℕ} (ht : t < T) :
    (∫ ξ, backwardOffset η T t ξ ^ 2 ∂stdPi (bIdx T t)) ≤ mlpH2MomentBound η T t := by
  let H := fun ξ => h2F Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T
    (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t) ξ)
    (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t)) t
  have hH : Integrable (fun ξ => H ξ ^ 2) (stdPi (bIdx T t)) :=
    (memLp_two_of_plx (plx_h2F_of_row lip_tanh lip_dtanh η T _ _
      (plx_tanh_row η T (bIdx T t)) t)).integrable_sq
  have h := fresh_affine_offset_second_moment_le (backwardFresh T t) hH
    (A := backwardOffset η T t) (B := fun _ => backwardSlope η T t)
    (by intro ξ z; simp only [backwardOffset, Function.update_idem])
    (fun ξ z => h2F_fresh_affine _ _ _ _ _ (backwardFresh T t) rfl ξ z)
  exact h.trans (tanh_h2_second_moment_le η T (bIdx_lt_tK T ht.le).le t)

#print axioms forwardOffset_second_moment_le
#print axioms backwardOffset_second_moment_le

end TensorEngine.LongTraining
