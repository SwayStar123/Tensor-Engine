/- Polynomial Gaussian moments of the tanh/logistic training program. -/
import TensorEngine.Proofs.LongTraining.PivotBounds
import TensorEngine.Proofs.LongTraining.RateMoments

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

lemma abs_dtanh_le_one (x : ℝ) : |1 - Real.tanh x ^ 2| ≤ 1 := by
  have h := Real.abs_tanh_lt_one x
  have hh : Real.tanh x ^ 2 ≤ 1 := by
    nlinarith [sq_abs (Real.tanh x), abs_nonneg (Real.tanh x),
      mul_nonneg (sub_nonneg.mpr h.le) (show 0 ≤ 1 + |Real.tanh x| by positivity)]
  rw [abs_of_nonneg (by linarith : 0 ≤ 1 - Real.tanh x ^ 2)]
  nlinarith [sq_nonneg (Real.tanh x)]

/-- A shared elementary second-moment envelope for the bounded-activation program. -/
def mlpMomentEnvelope (η : ℝ) (T : ℕ) : ℝ := 2 * (1 + (1 + |η| * T) ^ 2)

lemma mlpMomentEnvelope_one_le (η : ℝ) (T : ℕ) : 1 ≤ mlpMomentEnvelope η T := by
  unfold mlpMomentEnvelope
  nlinarith [sq_nonneg (1 + |η| * (T : ℝ))]

lemma bounded_d2F {act dact dl : ℝ → ℝ} (ha : ∀ x, |act x| ≤ 1)
    (hd : ∀ x, |dact x| ≤ 1) (hl : ∀ x, |dl x| ≤ 1)
    (η : ℝ) (T : ℕ) (u m : ℕ → ℝ) (t : ℕ) :
    |d2F act dact dl η T u m t| ≤ |u 1| + |η| * t := by
  unfold d2F
  rw [abs_mul, abs_mul]
  calc |dl (m (outIdx T t))| * |vF act dact dl η T u m t| *
        |dact (h2F act dact dl η T u m t)|
      ≤ 1 * |vF act dact dl η T u m t| * 1 := by gcongr; exact hl _; exact hd _
    _ ≤ |u 1| + |η| * t := by simpa using bounded_vF ha hl η T u m t

lemma stepOf_le_of_lt_tK {T k : ℕ} (hk : k < tK T) : stepOf T k ≤ T := by
  apply Nat.lt_succ_iff.mp
  apply (Nat.div_lt_iff_lt_mul (bsz_pos T)).mpr
  unfold tK at hk
  have hp : 0 < bsz T * (T + 1) := Nat.mul_pos (bsz_pos T) (Nat.succ_pos T)
  simpa only [Nat.succ_eq_add_one, Nat.mul_comm] using
    (show k - 2 < bsz T * (T + 1) by omega)

lemma tanh_input_abs_envelope (η : ℝ) (T k : ℕ) (hk : 2 ≤ k) (ξ : Fin k → ℝ) :
    |inpM (fun _ => 1) (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
      (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) k k
      (zG (tMat T) (tTr T) (fun _ => 1)
        (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) k
        (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) ξ)| ≤
      |ξ ⟨1, by omega⟩| + (1 + |η| * T) := by
  rw [t_inp]
  unfold tPhi
  split_ifs with hf hb
  · exact (Real.abs_tanh_lt_one _).le.trans (by
      nlinarith [abs_nonneg (ξ ⟨1, by omega⟩),
        mul_nonneg (abs_nonneg η) (Nat.cast_nonneg (α := ℝ) T)])
  · have h := bounded_d2F (fun x => (Real.abs_tanh_lt_one x).le) abs_dtanh_le_one
      abs_dlogistic_le_one η T
      (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k ξ)
      (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) (stepOf T k)
    rw [tRow_first _ _ _ _ _ (by norm_num) (by omega)] at h
    have ht : (stepOf T k : ℝ) ≤ T := by exact_mod_cast hb.2.2.le
    exact h.trans (by nlinarith [mul_le_mul_of_nonneg_left ht (abs_nonneg η)])
  · simp only [abs_one]
    nlinarith [abs_nonneg (ξ ⟨1, by omega⟩),
      mul_nonneg (abs_nonneg η) (Nat.cast_nonneg (α := ℝ) T)]

/-- Input variances of every tanh/logistic instruction have a polynomial bound
    which does not depend on any pivot or inverse pivot. -/
theorem tanh_input_second_moment_le (η : ℝ) (T k : ℕ) :
    gramG (tMat T) (tTr T) (fun _ => 1)
      (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) k
      (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) k k ≤
      mlpMomentEnvelope η T := by
  by_cases hk : 2 ≤ k
  · let i : Fin k := ⟨1, by omega⟩
    have hi : Integrable (fun ξ : Fin k → ℝ => ξ i * ξ i) (stdPi k) := by
      rw [← stdG_fin]
      exact (memLp_coord i).integrable_mul (memLp_coord i)
    have henv : Integrable (fun ξ : Fin k → ℝ =>
        2 * (ξ i * ξ i) + 2 * (1 + |η| * T) ^ 2) (stdPi k) :=
      (hi.const_mul 2).add (integrable_const _)
    have hbound := integral_mono_of_nonneg (μ := stdPi k)
      (Filter.Eventually.of_forall fun ξ => mul_self_nonneg
        (inpM (fun _ => 1) (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
          (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) k k
          (zG (tMat T) (tTr T) (fun _ => 1)
            (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) k
            (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) ξ))) henv
      (Filter.Eventually.of_forall fun ξ => by
        have h := tanh_input_abs_envelope η T k hk ξ
        have hsq := sq_le_sq₀ (abs_nonneg _) (by positivity) |>.mpr h
        nlinarith [sq_abs (ξ i), sq_abs
          (inpM (fun _ => 1) (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
            (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) k k
            (zG (tMat T) (tTr T) (fun _ => 1)
              (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) k
              (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) ξ)),
          sq_nonneg (|ξ i| - (1 + |η| * T))])
    change _ ≤ mlpMomentEnvelope η T
    refine hbound.trans_eq ?_
    rw [integral_add (hi.const_mul 2) (integrable_const _), integral_const_mul,
      integral_coord_mul]
    simp [mlpMomentEnvelope]
    ring
  · have hi : ∀ ξ : Fin k → ℝ,
        inpM (fun _ => 1) (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
          (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) k k
          (zG (tMat T) (tTr T) (fun _ => 1)
            (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) k
            (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) ξ) = 1 := by
      intro ξ
      rw [t_inp]
      simp [tPhi, hk]
    simp only [GenX.gramG, hi, one_mul]
    simpa using mlpMomentEnvelope_one_le η T

/-- No training pivot exceeds the elementary input-variance envelope. -/
theorem tanh_trainingPivot_sq_le (η : ℝ) (T k : ℕ) :
    trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k ^ 2 ≤
      mlpMomentEnvelope η T := by
  unfold trainingPivot
  rw [cholRec_diag, Real.sq_sqrt']
  apply (max_le _ _).trans (tanh_input_second_moment_le η T k)
  · exact sub_le_self _ (Finset.sum_nonneg fun s _ => by split_ifs <;> positivity)
  · exact integral_nonneg fun ξ => mul_self_nonneg _

/-- All raw Gaussian program coordinates have an explicit polynomial second
    moment, even with arbitrarily ill-conditioned Gram--Schmidt pivots. -/
theorem tanh_row_second_moment_le (η : ℝ) (T : ℕ) {u : ℕ} (hu : u ≤ tK T) (k : ℕ) :
    (∫ ξ, tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u ξ k *
      tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u ξ k ∂stdPi u) ≤
      (2 * (tK T : ℝ) + 1) ^ 2 * mlpMomentEnvelope η T := by
  by_cases hk : k < u
  · simp only [tRow, eg, dif_pos hk]
    have h := gvar_second_moment_le (tMat T) (tTr T) (fun _ => 1)
      (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
      (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
      (jointPL_tPhi lip_tanh lip_dtanh lip_dlogistic) hu hk
    refine h.trans ?_
    have hkk : (k : ℝ) ≤ tK T := by exact_mod_cast hk.le.trans hu
    have hγ := tanh_input_second_moment_le η T k
    have hγ0 : 0 ≤ gramG (tMat T) (tTr T) (fun _ => 1)
        (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) k
        (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) k k :=
      integral_nonneg fun ξ => mul_self_nonneg _
    exact mul_le_mul (by gcongr) hγ hγ0 (by positivity)
  · simp only [tRow, eg, dif_neg hk, zero_mul, integral_zero]
    exact mul_nonneg (sq_nonneg _) ((mlpMomentEnvelope_one_le η T).trans' (by norm_num))

lemma tanh_psi_abs_envelope (η : ℝ) (T k : ℕ) (hk : 2 ≤ k) (hkT : k < tK T)
    (ξ : Fin k → ℝ) :
    |tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k
      (fun b : Fin k => pg (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) 4 b b)
      (zG (tMat T) (tTr T) (fun _ => 1)
        (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) k
        (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) ξ)| ≤
      (|ξ ⟨1, by omega⟩| + (1 + |η| * T)) ^ 2 := by
  let row := tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k ξ
  let mom := tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k
  let C := |ξ ⟨1, by omega⟩| + (1 + |η| * T)
  have hC : 1 ≤ C := by
    dsimp [C]
    nlinarith [abs_nonneg (ξ ⟨1, by omega⟩),
      mul_nonneg (abs_nonneg η) (Nat.cast_nonneg (α := ℝ) T)]
  have hfirst : row 1 = ξ ⟨1, by omega⟩ := tRow_first _ _ _ _ _ (by norm_num) (by omega) ξ
  have hstep : stepOf T k ≤ T := stepOf_le_of_lt_tK hkT
  have hv (s : ℕ) (hs : s ≤ T) :
      |vF Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T row mom s| ≤ C := by
    have h := bounded_vF (dact := fun x => 1 - Real.tanh x ^ 2)
      (fun x => (Real.abs_tanh_lt_one x).le) abs_dlogistic_le_one η T row mom s
    rw [hfirst] at h
    have hst : (s : ℝ) ≤ T := by exact_mod_cast hs
    dsimp [C]
    exact h.trans (by nlinarith [mul_le_mul_of_nonneg_left hst (abs_nonneg η)])
  have hd (s : ℕ) (hs : s ≤ T) :
      |d2F Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T row mom s| ≤ C := by
    have h := bounded_d2F (fun x => (Real.abs_tanh_lt_one x).le) abs_dtanh_le_one
      abs_dlogistic_le_one η T row mom s
    rw [hfirst] at h
    have hst : (s : ℝ) ≤ T := by exact_mod_cast hs
    dsimp [C]
    exact h.trans (by nlinarith [mul_le_mul_of_nonneg_left hst (abs_nonneg η)])
  change _ ≤ C ^ 2
  unfold tPsi
  split_ifs with hp ho hq
  · rw [abs_mul]
    have h : |Real.tanh (h1F Real.tanh (fun x => 1 - Real.tanh x ^ 2) η T row mom (posOf T k))| *
        |Real.tanh (h1F Real.tanh (fun x => 1 - Real.tanh x ^ 2) η T row mom (stepOf T k))| ≤ 1 := by
      exact (mul_le_mul (Real.abs_tanh_lt_one _).le (Real.abs_tanh_lt_one _).le
        (abs_nonneg _) (by norm_num)).trans_eq (by ring)
    exact h.trans (by nlinarith)
  · rw [abs_mul]
    have h := mul_le_mul (hv (stepOf T k) hstep)
      (Real.abs_tanh_lt_one (h2F Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T row mom (stepOf T k))).le
      (abs_nonneg _) (hC.trans' (by norm_num))
    exact h.trans (by nlinarith)
  · rw [abs_mul]
    exact (mul_le_mul (hd _ (hq.2.2.2.le.trans hstep)) (hd _ hstep)
      (abs_nonneg _) (hC.trans' (by norm_num))).trans_eq (by ring)
  · simpa only [abs_zero] using sq_nonneg C

/-- All stored moments of the actual tanh/logistic program have a common
    polynomial bound, independent of the pivot floor. -/
theorem tanh_moment_abs_le (η : ℝ) (T : ℕ) {u : ℕ} (hu : u ≤ tK T) (k : ℕ) :
    |tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u k| ≤
      mlpMomentEnvelope η T := by
  by_cases hk : k < u
  · simp only [tMom, eg, dif_pos hk]
    rw [pg_thetaStarGM_stage (tMat T) (tTr T) (fun _ => 1)
      (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
      (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
      (Nat.succ_le_of_lt hk) 4 (Nat.lt_succ_self k) (Nat.lt_succ_self k)]
    change |pg (growP (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) _) 4 k k| ≤ _
    rw [pg_growP_new _ _ 4 (Nat.lt_succ_self k)]
    simp only [GenX.newRowStar, Matrix.cons_val_succ, Matrix.cons_val_zero, ite_true]
    change |∫ ξ, tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k
      (fun b : Fin k => pg (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) 4 b b)
      (zG (tMat T) (tTr T) (fun _ => 1)
        (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) k
        (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T k) ξ) ∂stdPi k| ≤ _
    by_cases hk2 : 2 ≤ k
    · let i : Fin k := ⟨1, by omega⟩
      have hi : Integrable (fun ξ : Fin k → ℝ => ξ i * ξ i) (stdPi k) := by
        rw [← stdG_fin]
        exact (memLp_coord i).integrable_mul (memLp_coord i)
      have henv : Integrable (fun ξ : Fin k → ℝ =>
          2 * (ξ i * ξ i) + 2 * (1 + |η| * T) ^ 2) (stdPi k) :=
        (hi.const_mul 2).add (integrable_const _)
      rw [← Real.norm_eq_abs]
      have h := norm_integral_le_of_norm_le henv (Filter.Eventually.of_forall fun ξ => by
        rw [Real.norm_eq_abs]
        exact (tanh_psi_abs_envelope η T k hk2 (hk.trans_le hu) ξ).trans (by
          nlinarith [sq_abs (ξ i), sq_nonneg (|ξ i| - (1 + |η| * T))]))
      refine h.trans_eq ?_
      rw [integral_add (hi.const_mul 2) (integrable_const _), integral_const_mul,
        integral_coord_mul]
      simp [mlpMomentEnvelope]
      ring
    · simp only [tPsi, hk2, false_and, ite_false, integral_zero, abs_zero]
      exact (mlpMomentEnvelope_one_le η T).trans' (by norm_num)
  · simp only [tMom, eg, dif_neg hk, abs_zero]
    exact (mlpMomentEnvelope_one_le η T).trans' (by norm_num)

/-- Every logistic multiplier read by this program is uniformly bounded away
    from zero by an elementary function of the training duration. -/
theorem tanh_moment_loss_lower (η : ℝ) (T : ℕ) {u : ℕ} (hu : u ≤ tK T) (k : ℕ) :
    1 / (1 + Real.exp (mlpMomentEnvelope η T)) ≤
      |dlogistic (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u k)| := by
  have hb := tanh_moment_abs_le η T hu k
  have hle := (le_abs_self (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u k)).trans hb
  simp only [dlogistic, abs_neg, abs_inv,
    abs_of_pos (show 0 < 1 + Real.exp
      (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u k) by positivity), one_div]
  exact inv_le_inv₀ (by positivity) (by positivity) |>.2 (by linarith [Real.exp_le_exp.mpr hle])

#print axioms tanh_input_second_moment_le
#print axioms tanh_row_second_moment_le
#print axioms tanh_moment_abs_le

end TensorEngine.LongTraining
