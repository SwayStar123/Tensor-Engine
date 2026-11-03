import TensorEngine.Proofs.LearningRateTransfer.Instance.IdentifyTwo
import TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Reduce

/-! Instructions 15–19 of the two-step program and the identification `limitingOutput … 2 2 = f2`. -/

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs.GenX
open TensorEngine.Programs (eg cls oppClass stdPi cholRec usedLater cholRec_diag cholRec_lt_same)

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

namespace IdentifyTwo

attribute [local fun_prop] Instance.continuous_tanh continuous_H continuous_d continuous_u continuous_X continuous_Hplus

variable (η : ℝ)

/-- The sign of F − 1: |1 − F| = (F − 1) sgnF. -/
def sgnF : ℝ := if F η < 1 then -1 else 1

lemma sgnF_cases : sgnF η = 1 ∨ sgnF η = -1 := by
  unfold sgnF
  split_ifs
  · exact Or.inr rfl
  · exact Or.inl rfl

lemma sgnF_sq : sgnF η * sgnF η = 1 := by
  rcases sgnF_cases η with h | h <;> rw [h] <;> norm_num

lemma abs_one_sub_F : |1 - F η| = (F η - 1) * sgnF η := by
  unfold sgnF
  split_ifs with h
  · rw [abs_of_pos (by linarith)]
    ring
  · rw [abs_of_nonpos (by linarith)]
    ring

/-- The column coordinates ((U, Y), N) of the program. -/
abbrev colPt (ζ : Fin 19 → ℝ) : (ℝ × ℝ) × ℝ := ((eg ζ 0, -eg ζ 8), sgnF η * eg ζ 15)

lemma continuous_b1 : Continuous (b1 η) := by
  unfold b1
  fun_prop

lemma integral_col {f : (ℝ × ℝ) × ℝ → ℝ} (hf : Measurable f) :
    ∫ ζ, f (colPt η ζ) ∂stdPi 19 = ∫ w, f w ∂columnLaw3 :=
  integral_column (k := 19) (i := 0) (j := 8) (l := 15) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (sgnF_cases η) hf

lemma integral_row {f : (ℝ × ℝ) × ℝ → ℝ} (hf : Measurable f) :
    ∫ ζ, f (rowPt ζ) ∂stdPi 19 = ∫ w, f w ∂rowLaw :=
  integral_eg_three (k := 19) (i := 4) (j := 11) (l := 1) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) hf

/-! ### Instruction 15: the second transposed use -/

lemma gram_fifteen : gram η 15 8 = (1 - F η) * rho η ∧ gram η 15 15 = (F η - 1) ^ 2 * S11 η := by
  have hp := (continuous_p1 η).measurable
  constructor
  · change ∫ ζ, inp η ζ 15 * inp η ζ 8 ∂stdPi 19 = _
    have he : ∀ ζ : Fin 19 → ℝ, inp η ζ 15 * inp η ζ 8 =
        (1 - F η) * ((rowPt ζ).2 * d (H (rowPt ζ).1.1) * p1 η (rowPt ζ)) := by
      intro ζ
      rw [inp_fifteen, inp_eight_row]
      ring
    simp only [he]
    rw [integral_row (f := fun w => (1 - F η) * (w.2 * d (H w.1.1) * p1 η w)) (measurable_const.mul
      ((measurable_snd.mul (continuous_d.measurable.comp (continuous_H.measurable.comp
        (measurable_fst.comp measurable_fst)))).mul hp)), integral_const_mul]
    rfl
  · change ∫ ζ, inp η ζ 15 * inp η ζ 15 ∂stdPi 19 = _
    have he : ∀ ζ : Fin 19 → ℝ, inp η ζ 15 * inp η ζ 15 = (F η - 1) ^ 2 * p1 η (rowPt ζ) ^ 2 := by
      intro ζ
      rw [inp_fifteen]
      ring
    simp only [he]
    rw [integral_row (f := fun w => (F η - 1) ^ 2 * p1 η w ^ 2) (measurable_const.mul (hp.pow_const 2)),
      integral_const_mul]
    rfl

lemma cholRec_eight : cholRec (cls (tMat 2) (tTr 2)) (gram η) 8 8 = Real.sqrt beta := by
  rw [← chol_eq η (by norm_num) le_rfl, chol_eight]

lemma chol_fifteen_eight : chol η 15 8 = (1 - F η) * rho η / Real.sqrt beta := by
  have hc : ∀ t : Fin 8, cls (tMat 2) (tTr 2) t ≠ cls (tMat 2) (tTr 2) 15 := by decide
  rw [chol_eq η (by norm_num) (by norm_num), cholRec_lt_same _ _ (by norm_num) (by decide), sum_ite_none _ _ hc,
    sub_zero, cholRec_eight, (gram_fifteen η).1]

lemma chol_fifteen : chol η 15 15 = |1 - F η| * Real.sqrt (omega η) := by
  have hs : ∀ t : Fin 15, cls (tMat 2) (tTr 2) t = cls (tMat 2) (tTr 2) 15 ↔ (t : ℕ) = 8 := by decide
  rw [chol_eq η (by norm_num) le_rfl, cholRec_diag,
    sum_ite_one (by norm_num) _ (fun t => cholRec (cls (tMat 2) (tTr 2)) (gram η) 15 t ^ 2) hs,
    ← chol_eq η (by norm_num) (by norm_num), chol_fifteen_eight, (gram_fifteen η).2, div_pow,
    Real.sq_sqrt beta_pos.le, ← Real.sqrt_sq_eq_abs, ← Real.sqrt_mul (sq_nonneg _)]
  congr 1
  unfold omega
  field_simp [beta_pos.ne']
  ring

lemma tau_eq : tau η = Real.sqrt q * ∫ w, w.1.1 * p1 η w ∂rowLaw := by
  rw [tau, ← integral_const_mul]
  congr 1
  funext w
  unfold H
  ring

lemma cx_fifteen : cx η 15 4 = (F η - 1) * ∫ w, w.1.1 * p1 η w ∂rowLaw ∧
    cx η 15 11 = (F η - 1) * epsE η := by
  have hp := (continuous_p1 η).measurable
  constructor
  · change ∫ ζ, eg ζ 4 * inp η ζ 15 ∂stdPi 19 = _
    have he : ∀ ζ : Fin 19 → ℝ, eg ζ 4 * inp η ζ 15 = (F η - 1) * ((rowPt ζ).1.1 * p1 η (rowPt ζ)) := by
      intro ζ
      rw [inp_fifteen]
      ring
    simp only [he]
    rw [integral_row (f := fun w => (F η - 1) * (w.1.1 * p1 η w))
      (measurable_const.mul ((measurable_fst.comp measurable_fst).mul hp)), integral_const_mul]
  · change ∫ ζ, eg ζ 11 * inp η ζ 15 ∂stdPi 19 = _
    have he : ∀ ζ : Fin 19 → ℝ, eg ζ 11 * inp η ζ 15 = (F η - 1) * ((rowPt ζ).1.2 * p1 η (rowPt ζ)) := by
      intro ζ
      rw [inp_fifteen]
      ring
    simp only [he]
    rw [integral_row (f := fun w => (F η - 1) * (w.1.2 * p1 η w))
      (measurable_const.mul ((measurable_snd.comp measurable_fst).mul hp)), integral_const_mul]
    rfl

/-- The transposed state δx1_1 = W₀ᵀδh2_1 − η⟨δh2_0, δh2_1⟩ x1_0 is (F − 1) b₁ (P5e (22)). -/
lemma back_one (ζ : Fin 19 → ℝ) :
    eg (rowZ η ζ) 15 - η * (mom η 13 * Real.tanh (eg (rowZ η ζ) 0)) = (F η - 1) * b1 η (colPt η ζ) := by
  have hs : ∀ t : Fin 15, cls (tMat 2) (tTr 2) t = cls (tMat 2) (tTr 2) 15 ↔ (t : ℕ) = 8 := by decide
  have ho : ∀ t : Fin 15, cls (tMat 2) (tTr 2) t = oppClass (tMat 2) (tTr 2) 15 ↔ (t : ℕ) = 4 ∨ (t : ℕ) = 11 := by
    decide
  rw [row_decomp η (by norm_num), sum_ite_one (by norm_num) _ (fun t => chol η 15 t * eg ζ t) hs,
    sum_ite_two (by norm_num) (by norm_num) (by norm_num) _ (fun t => cx η 15 t * dirZ η ζ t) ho,
    chol_fifteen_eight, chol_fifteen, (cx_fifteen η).1, (cx_fifteen η).2, dir_four, dir_eleven,
    row_placeholder η (show 0 < 19 by norm_num) (by decide), mom_thirteen, abs_one_sub_F]
  unfold b1 kappa0 kappa1
  rw [tau_eq]
  have hb := (Real.sqrt_pos.mpr beta_pos).ne'
  have hq := (Real.sqrt_pos.mpr q_pos).ne'
  have hb2 := Real.sq_sqrt beta_pos.le
  have hq2 := Real.sq_sqrt q_pos.le
  set b := Real.sqrt beta
  set r := Real.sqrt q
  rw [← hb2, ← hq2]
  field_simp
  ring

end IdentifyTwo

end TensorEngine.LearningRateTransfer.Instance
