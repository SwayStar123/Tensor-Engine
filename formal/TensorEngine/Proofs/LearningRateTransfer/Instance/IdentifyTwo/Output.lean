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

/-! ### Instructions 16–18: the overlaps with h1_2 and the final forward use -/

lemma preact_first (ζ : Fin 19 → ℝ) :
    eg (rowZ η ζ) 0 - η * eg (rowZ η ζ) 8 * d (eg (rowZ η ζ) 0) = u η (eg ζ 0, -eg ζ 8) := by
  rw [row_placeholder η (show 0 < 19 by norm_num) (by decide), row_eight]
  unfold u
  ring

/-- h1_2 = u₁ + α d(u₁) b₁. -/
lemma preact_second (ζ : Fin 19 → ℝ) :
    u η (eg ζ 0, -eg ζ 8) - η * (eg (rowZ η ζ) 15 - η * (mom η 13 * Real.tanh (eg (rowZ η ζ) 0))) *
      d (u η (eg ζ 0, -eg ζ 8)) = u2 η (colPt η ζ) := by
  rw [back_one]
  unfold u2 disp2
  ring

lemma inp_eighteen (ζ : Fin 19 → ℝ) : inp η ζ 18 = Real.tanh (u2 η (colPt η ζ)) := by
  rw [inp_eq η (by norm_num), phi_eighteen _ _ rfl]
  simp (disch := norm_num) only [eg_row_fin, eg_mom_fin]
  simp only [preact_first, preact_second]

lemma measurable_tanh_u2 : Measurable fun w => Real.tanh (u2 η w) :=
  (continuous_tanh.comp (continuous_u2 η)).measurable

lemma mom_sixteen : mom η 16 = k0 η := by
  rw [mom_eq η (by norm_num)]
  simp only [psi_sixteen _ _ rfl]
  simp (disch := norm_num) only [eg_row_fin, eg_mom_fin]
  simp only [preact_first, preact_second]
  have he : ∀ ζ : Fin 19 → ℝ, Real.tanh (eg (rowZ η ζ) 0) * Real.tanh (u2 η (colPt η ζ)) =
      Real.tanh (colPt η ζ).1.1 * Real.tanh (u2 η (colPt η ζ)) := by
    intro ζ
    rw [row_placeholder η (show 0 < 19 by norm_num) (by decide)]
  simp only [he]
  exact integral_col η ((continuous_tanh.measurable.comp (measurable_fst.comp measurable_fst)).mul
    (measurable_tanh_u2 η))

lemma mom_seventeen : mom η 17 = kh η := by
  rw [mom_eq η (by norm_num)]
  simp only [psi_seventeen _ _ rfl]
  simp (disch := norm_num) only [eg_row_fin, eg_mom_fin]
  simp only [preact_first, preact_second]
  exact integral_col η (f := fun w => X η w.1 * Real.tanh (u2 η w))
    (((continuous_X η).measurable.comp measurable_fst).mul (measurable_tanh_u2 η))

lemma gram_eighteen : gram η 18 4 = k0 η ∧ gram η 18 11 = kh η ∧ gram η 18 18 = Q2 η := by
  refine ⟨?_, ?_, ?_⟩
  · change ∫ ζ, inp η ζ 18 * inp η ζ 4 ∂stdPi 19 = _
    simp only [inp_eighteen, inp_four, mul_comm (Real.tanh (u2 η _))]
    exact integral_col η (f := fun w => Real.tanh w.1.1 * Real.tanh (u2 η w))
      ((continuous_tanh.measurable.comp (measurable_fst.comp measurable_fst)).mul (measurable_tanh_u2 η))
  · change ∫ ζ, inp η ζ 18 * inp η ζ 11 ∂stdPi 19 = _
    simp only [inp_eighteen, inp_eleven, mul_comm (Real.tanh (u2 η _))]
    exact integral_col η (f := fun w => X η w.1 * Real.tanh (u2 η w))
      (((continuous_X η).measurable.comp measurable_fst).mul (measurable_tanh_u2 η))
  · change ∫ ζ, inp η ζ 18 * inp η ζ 18 ∂stdPi 19 = _
    simp only [inp_eighteen, ← sq]
    exact integral_col η (f := fun w => Real.tanh (u2 η w) ^ 2) ((measurable_tanh_u2 η).pow_const 2)

lemma chol_eighteen_four : chol η 18 4 = k0 η / Real.sqrt q := by
  have hc : ∀ t : Fin 4, cls (tMat 2) (tTr 2) t ≠ cls (tMat 2) (tTr 2) 18 := by decide
  rw [chol_eq η (by norm_num) (by norm_num), cholRec_lt_same _ _ (by norm_num) (by decide), sum_ite_none _ _ hc,
    sub_zero, cholRec_four, (gram_eighteen η).1]

lemma chol_eighteen_eleven : chol η 18 11 = kperp η / Real.sqrt (sigmaSq η) := by
  have hs : ∀ t : Fin 11, cls (tMat 2) (tTr 2) t = cls (tMat 2) (tTr 2) 18 ↔ (t : ℕ) = 4 := by decide
  rw [chol_eq η (by norm_num) (by norm_num), cholRec_lt_same _ _ (by norm_num) (by decide),
    sum_ite_one (by norm_num) _ (fun t => cholRec (cls (tMat 2) (tTr 2)) (gram η) 11 t *
      cholRec (cls (tMat 2) (tTr 2)) (gram η) 18 t) hs, ← chol_eq η (by norm_num) (by norm_num),
    ← chol_eq η (by norm_num) (by norm_num), ← chol_eq η (by norm_num) le_rfl, (chol_eleven η).1,
    (chol_eleven η).2, chol_eighteen_four, (gram_eighteen η).2.1, div_mul_div_comm, Real.mul_self_sqrt q_pos.le]
  unfold kperp
  ring

lemma chol_eighteen : chol η 18 18 = Real.sqrt (v2 η) := by
  have hs : ∀ t : Fin 18, cls (tMat 2) (tTr 2) t = cls (tMat 2) (tTr 2) 18 ↔ (t : ℕ) = 4 ∨ (t : ℕ) = 11 := by
    decide
  rw [chol_eq η (by norm_num) le_rfl, cholRec_diag,
    sum_ite_two (by norm_num) (by norm_num) (by norm_num) _
      (fun t => cholRec (cls (tMat 2) (tTr 2)) (gram η) 18 t ^ 2) hs,
    ← chol_eq η (by norm_num) (by norm_num), ← chol_eq η (by norm_num) (by norm_num), chol_eighteen_four,
    chol_eighteen_eleven, (gram_eighteen η).2.2, div_pow, div_pow, Real.sq_sqrt q_pos.le,
    Real.sq_sqrt (Window.sigmaSq_nonneg η)]
  unfold v2
  ring_nf

lemma cx_eighteen : cx η 18 8 = -(mB η / Real.sqrt beta) ∧ cx η 18 15 = sgnF η * mN η := by
  have hm : Measurable fun w : (ℝ × ℝ) × ℝ => w.1.2 * Real.tanh (u2 η w) :=
    (measurable_snd.comp measurable_fst).mul (measurable_tanh_u2 η)
  constructor
  · change ∫ ζ, eg ζ 8 * inp η ζ 18 ∂stdPi 19 = _
    have he : ∀ ζ : Fin 19 → ℝ, eg ζ 8 * inp η ζ 18 =
        -((colPt η ζ).1.2 * Real.tanh (u2 η (colPt η ζ))) := by
      intro ζ
      rw [inp_eighteen]
      ring
    have hB : mB η = Real.sqrt beta * ∫ w, w.1.2 * Real.tanh (u2 η w) ∂columnLaw3 := by
      rw [mB, ← integral_const_mul]
      congr 1
      funext w
      ring
    simp only [he, integral_neg]
    rw [integral_col η hm, hB]
    field_simp [(Real.sqrt_pos.mpr beta_pos).ne']
  · change ∫ ζ, eg ζ 15 * inp η ζ 18 ∂stdPi 19 = _
    have he : ∀ ζ : Fin 19 → ℝ, eg ζ 15 * inp η ζ 18 =
        sgnF η * ((colPt η ζ).2 * Real.tanh (u2 η (colPt η ζ))) := by
      intro ζ
      rw [inp_eighteen]
      linear_combination (-(eg ζ 15 * Real.tanh (u2 η (colPt η ζ)))) * sgnF_sq η
    simp only [he]
    rw [integral_const_mul, integral_col η (f := fun w => w.2 * Real.tanh (u2 η w))
      (measurable_snd.mul (measurable_tanh_u2 η))]
    rfl

lemma dir_fifteen (ζ : Fin 19 → ℝ) : dirZ η ζ 15 = (|1 - F η| * Real.sqrt (omega η))⁻¹ *
    ((F η - 1) * p1 η (rowPt ζ) - (1 - F η) * rho η / Real.sqrt beta *
      ((Real.sqrt beta)⁻¹ * -(eg ζ 1 * d (H (eg ζ 4))))) := by
  have hs : ∀ t : Fin 15, cls (tMat 2) (tTr 2) t = cls (tMat 2) (tTr 2) 15 ↔ (t : ℕ) = 8 := by decide
  rw [dir_rec η (by norm_num), sum_ite_one (by norm_num) _ (fun t => chol η 15 t * dirZ η ζ t) hs,
    lam_eq η (by norm_num), ite_eq_left (by decide), chol_fifteen, chol_fifteen_eight, inp_fifteen, dir_eight]

/-- The final row coordinates (((x, E), V), Z). -/
abbrev rowPt4 (ζ : Fin 19 → ℝ) : ((ℝ × ℝ) × ℝ) × ℝ := (rowPt ζ, eg ζ 18)

variable {η}

/-- h2_2 = H₂ (P5e (27), (28)). -/
lemma preact_final (hF : F η ≠ 1) (hω : 0 < omega η) (ζ : Fin 19 → ℝ) :
    eg (rowZ η ζ) 18 - η * (mom η 16 * ((mom η 5 - 1) * eg (rowZ η ζ) 1 * d (eg (rowZ η ζ) 4)) +
      mom η 17 * ((mom η 12 - 1) * (eg (rowZ η ζ) 1 - η * ((mom η 5 - 1) * Real.tanh (eg (rowZ η ζ) 4))) *
        d (eg (rowZ η ζ) 11 - η * (mom η 9 * ((mom η 5 - 1) * eg (rowZ η ζ) 1 * d (eg (rowZ η ζ) 4)))))) =
      H2 η (rowPt4 ζ) := by
  have hs : ∀ t : Fin 18, cls (tMat 2) (tTr 2) t = cls (tMat 2) (tTr 2) 18 ↔ (t : ℕ) = 4 ∨ (t : ℕ) = 11 := by
    decide
  have ho : ∀ t : Fin 18, cls (tMat 2) (tTr 2) t = oppClass (tMat 2) (tTr 2) 18 ↔ (t : ℕ) = 8 ∨ (t : ℕ) = 15 := by
    decide
  rw [readout_one, preact_one, row_decomp η (by norm_num),
    sum_ite_two (by norm_num) (by norm_num) (by norm_num) _ (fun t => chol η 18 t * eg ζ t) hs,
    sum_ite_two (by norm_num) (by norm_num) (by norm_num) _ (fun t => cx η 18 t * dirZ η ζ t) ho,
    chol_eighteen_four, chol_eighteen_eleven, chol_eighteen, (cx_eighteen η).1, (cx_eighteen η).2, dir_eight,
    dir_fifteen, mom_sixteen, mom_seventeen, mom_twelve, mom_five,
    row_placeholder η (show 1 < 19 by norm_num) (by decide), row_four, abs_one_sub_F]
  unfold H2 ell0 ell1 p1 disp2 H
  have hb := (Real.sqrt_pos.mpr beta_pos).ne'
  have hq := (Real.sqrt_pos.mpr q_pos).ne'
  have hw := (Real.sqrt_pos.mpr hω).ne'
  have hF1 : F η - 1 ≠ 0 := sub_ne_zero.mpr hF
  have hb2 := Real.sq_sqrt beta_pos.le
  have hq2 := Real.sq_sqrt q_pos.le
  set b := Real.sqrt beta
  set r := Real.sqrt q
  rw [← hb2, ← hq2]
  rcases sgnF_cases η with h | h <;> rw [h] <;> field_simp <;> ring

/-! ### Instruction 19: the output -/

attribute [local fun_prop] continuous_a1 continuous_p1

lemma output_integrand (hF : F η ≠ 1) (hω : 0 < omega η) (ζ : Fin 19 → ℝ) :
    ψ2 η 19 (fun c : Fin 19 => mom η c) (rowZ η ζ) =
      (a1 η (rowPt4 ζ).1 + disp2 η * Real.tanh (Hplus η (rowPt4 ζ).1)) * Real.tanh (H2 η (rowPt4 ζ)) := by
  rw [psi_nineteen _ _ rfl]
  simp (disch := norm_num) only [eg_mom_fin]
  rw [preact_final hF hω, preact_one, mom_twelve, mom_five, row_placeholder η (show 1 < 19 by norm_num) (by decide),
    row_four]
  unfold a1 disp2
  ring

lemma continuous_output :
    Continuous fun w => (a1 η w.1 + disp2 η * Real.tanh (Hplus η w.1)) * Real.tanh (H2 η w) := by
  unfold H2
  fun_prop

end IdentifyTwo

/-- The repo's two-step limit output at target 1 is the closed law `f2` (P5e (29)). -/
theorem limitingOutput_two_step {η : ℝ} (hF : F η ≠ 1) (hω : 0 < omega η) :
    limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 2 2 η = f2 η := by
  change ∫ ζ, IdentifyTwo.ψ2 η 19 (fun c : Fin 19 => IdentifyTwo.mom η c) (IdentifyTwo.rowZ η ζ) ∂stdPi 19 = f2 η
  simp only [IdentifyTwo.output_integrand hF hω]
  exact IdentifyTwo.integral_eg_four (k := 19) (i := 4) (j := 11) (l := 1) (r := 18)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) IdentifyTwo.continuous_output.measurable

end TensorEngine.LearningRateTransfer.Instance

#print axioms TensorEngine.LearningRateTransfer.Instance.limitingOutput_two_step
