/- A linear-in-time output bound for the actual tanh/logistic tensor-program limit. -/
import TensorEngine.Proofs.LongTraining.RateHorizon
import TensorEngine.Proofs.Programs.Kernel

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX

lemma abs_dlogistic_le_one (x : ℝ) : |dlogistic x| ≤ 1 := by
  have he := Real.exp_pos x
  simp only [dlogistic, abs_neg, abs_inv, abs_of_pos (show 0 < 1 + Real.exp x by positivity)]
  exact (inv_le_one₀ (by positivity)).2 (by linarith)

lemma bounded_vF {act dact dl : ℝ → ℝ} (ha : ∀ x, |act x| ≤ 1)
    (hl : ∀ x, |dl x| ≤ 1) (η : ℝ) (T : ℕ) (u m : ℕ → ℝ) (t : ℕ) :
    |vF act dact dl η T u m t| ≤ |u 1| + |η| * t := by
  have hterm : ∀ s : Fin t,
      |dl (m (outIdx T s)) * act (h2F act dact dl η T u m s)| ≤ 1 := by
    intro s
    rw [abs_mul]
    exact (mul_le_mul (hl _) (ha _) (abs_nonneg _) (by norm_num)).trans_eq (by norm_num)
  have hs : |∑ s : Fin t, dl (m (outIdx T s)) * act (h2F act dact dl η T u m s)| ≤ t := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    simpa using Finset.sum_le_sum (fun s (_ : s ∈ Finset.univ) => hterm s)
  unfold vF
  rw [sub_eq_add_neg]
  refine (abs_add_le _ _).trans ?_
  rw [abs_neg, abs_mul]
  have hm := mul_le_mul_of_nonneg_left hs (abs_nonneg η)
  linarith

/-- The Gaussian limit output grows at most linearly in training time, independently
    of the pivot conditioning and width-rate certificate. -/
theorem tanh_logistic_limitOutput_bound (η : ℝ) (T t : ℕ) :
    |limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T t| ≤ 1 + |η| * t := by
  let j : Fin (outIdx T t) := ⟨1, by unfold outIdx; omega⟩
  have hsq : Integrable (fun ξ : Fin (outIdx T t) → ℝ => ξ j ^ 2) (stdPi (outIdx T t)) := by
    rw [← stdG_fin]
    convert (memLp_coord j).integrable_mul (memLp_coord j) using 1
    ext ξ
    simp [sq]
  have hsum : Integrable (fun ξ : Fin (outIdx T t) → ℝ => ξ j ^ 2 + 1) (stdPi (outIdx T t)) := by
    exact hsq.add (integrable_const (1 : ℝ))
  have hhalf : Integrable (fun ξ : Fin (outIdx T t) → ℝ => (ξ j ^ 2 + 1) / 2)
      (stdPi (outIdx T t)) := hsum.div_const 2
  have hq : Integrable (fun ξ : Fin (outIdx T t) → ℝ => (ξ j ^ 2 + 1) / 2 + |η| * t)
      (stdPi (outIdx T t)) :=
    hhalf.add (integrable_const _)
  have hb : |limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T t| ≤
      ∫ ξ : Fin (outIdx T t) → ℝ, (ξ j ^ 2 + 1) / 2 + |η| * t ∂(stdPi (outIdx T t)) := by
    rw [← Real.norm_eq_abs]
    apply norm_integral_le_of_norm_le hq
    apply Filter.Eventually.of_forall
    intro ξ
    rw [Real.norm_eq_abs]
    simp only [tPsi, posOf_outIdx, stepOf_outIdx,
      show ¬ T + 1 < T by omega, show 2 ≤ outIdx T t by unfold outIdx; omega,
      false_and, and_false, true_and, and_true, ite_false, ite_true]
    let u := tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (outIdx T t) ξ
    let m := tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (outIdx T t)
    change |vF Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u m t *
      Real.tanh (h2F Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u m t)| ≤ _
    have hv := bounded_vF (dact := fun x => 1 - Real.tanh x ^ 2)
      (fun x => (Real.abs_tanh_lt_one x).le) abs_dlogistic_le_one η T u m t
    have hfirst := tRow_first Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T
      (k := 1) (u := outIdx T t) (by omega) j.isLt ξ
    change u 1 = ξ j at hfirst
    rw [hfirst] at hv
    have hm : |vF Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u m t *
        Real.tanh (h2F Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u m t)| ≤
        |vF Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T u m t| := by
      rw [abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) (Real.abs_tanh_lt_one _).le
    refine hm.trans (hv.trans ?_)
    nlinarith [sq_nonneg (|ξ j| - 1), sq_abs (ξ j)]
  refine hb.trans_eq ?_
  rw [integral_add hhalf (integrable_const (|η| * (t : ℝ))), integral_div,
    integral_add hsq (integrable_const (1 : ℝ))]
  have hsecond : ∫ ξ : Fin (outIdx T t) → ℝ, ξ j ^ 2 ∂(stdPi (outIdx T t)) = 1 := by
    simpa only [sq, ite_true] using integral_coord_mul (outIdx T t) j j
  simp [hsecond]

/-- The limit loss derivative has an explicit positive lower bound at each time. -/
theorem tanh_logistic_limit_loss_lower (η : ℝ) (T t : ℕ) :
    1 / (1 + Real.exp (1 + |η| * t)) ≤
      |dlogistic (limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T t)| := by
  have hb := tanh_logistic_limitOutput_bound η T t
  have hle := (le_abs_self (limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T t)).trans hb
  simp only [dlogistic, abs_neg, abs_inv,
    abs_of_pos (show 0 < 1 + Real.exp (limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T t) by positivity),
    one_div]
  exact inv_le_inv₀ (by positivity) (by positivity) |>.2 (by linarith [Real.exp_le_exp.mpr hle])

/-- The actual Gaussian-initialized executed network obeys the same output envelope
    up to the proved finite-width tail, with every rate hypothesis discharged. -/
theorem tanh_logistic_executed_output_tail {η : ℝ} (hη : η ≠ 0) {T t n : ℕ}
    (ht : t ≤ T) (hn : 1 ≤ n) {ε : ℝ} (hε : 0 < ε) :
    matsLaw (tK T + 1) n {Ws | 1 + |η| * t + ε ≤
      |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T n t Ws|} ≤
    ENNReal.ofReal ((trainingRate Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 η T).A /
      (n * ε ^ 2) + (trainingRate Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 η T).B / n) := by
  obtain ⟨ha, hd, hl, ha0, hdb, hl0⟩ := tanh_logistic_regularity
  obtain ⟨hinj, hdact, hdact2, hdl, hbd⟩ := tanh_logistic_T_hyps
  have hND := mlpT_nonDegenerate (T := T) lip_tanh lip_dtanh lip_dlogistic hη hinj hdact hdact2 hdl hbd
  have hr := executedOutput_rate ha hd hl ha0 hdb hl0 hND ht hn hε
  refine (measure_mono ?_).trans hr
  intro Ws hWs
  change 1 + |η| * t + ε ≤
    |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T n t Ws| at hWs
  change ε ≤ |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T n t Ws -
    limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T t|
  have hb := tanh_logistic_limitOutput_bound η T t
  have htri := abs_add_le
    (executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T n t Ws -
      limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T t)
    (limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T t)
  rw [sub_add_cancel] at htri
  linarith

#print axioms tanh_logistic_limitOutput_bound
#print axioms tanh_logistic_limit_loss_lower
#print axioms tanh_logistic_executed_output_tail

end TensorEngine.LongTraining
