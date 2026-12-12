import TensorEngine.Proofs.VardimRate.BorelTails.TrialTilt

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
  {c β M t : ℝ} {m : ℕ}

/-- Conditional row envelope, retaining its individual moment costs until integrating over the past. -/
def trialCost (M c β t : ℝ) (U : Fin m → ℝ) : ℝ :=
  (∑ i, U i) / (M^2 * Real.exp (c*M^β)) +
    (∏ i, (1+t^2 * U i)) / Real.exp (t*M)

lemma trialCost_nonneg (M c β t : ℝ) (U : Fin m → ℝ) (hu : ∀ i, 0 ≤ U i) :
    0 ≤ trialCost M c β t U := by
  unfold trialCost
  have : 0 ≤ ∏ i, (1+t^2 * U i) := prod_nonneg fun i _ =>
    add_nonneg zero_le_one (mul_nonneg (sq_nonneg _) (hu i))
  have := sum_nonneg (s := univ) (fun i _ => hu i)
  positivity

lemma trial_section (μ : Measure Ω) [IsProbabilityMeasure μ]
    (hc : 0 < c) (hβ : 0 < β) (hβ₁ : β ≤ 1) (hM : 0 < M)
    (ht : 0 ≤ t) (ht' : t ≤ c*M^(β-1)) (U : Fin m → ℝ) (hu : ∀ i, 0 ≤ U i)
    (X : Fin m → Ω → ℝ) (hm : ∀ i, Measurable (X i))
    (hi : ∀ i, Integrable (X i) μ ∧ (∫ y, X i y ∂μ) = 0 ∧
      Integrable (fun y => trialWeight c β (X i y)) μ ∧
      (∫ y, trialWeight c β (X i y) ∂μ) ≤ U i) :
    Measure.pi (fun _ : Fin m => μ) {y | M ≤ ∑ i, X i (y i)} ≤
      ENNReal.ofReal (trialCost M c β t U) := by
  let P := Measure.pi fun _ : Fin m => μ
  let D := M^2 * Real.exp (c*M^β)
  have hd : 0 < D := by
    unfold D
    positivity
  let F := fun i x => trialFactor M t (X i x)
  let E := ⋃ i, {y : Fin m → Ω | M < |X i (y i)|}
  have hE : P E ≤ ENNReal.ofReal ((∑ i, U i) / D) := by
    refine (measure_iUnion_fintype_le P _).trans ?_
    rw [sum_div, ENNReal.ofReal_sum_of_nonneg (fun i _ => div_nonneg (hu i) hd.le)]
    refine sum_le_sum fun i _ => ?_
    have he := (measurePreserving_eval (fun _ : Fin m => μ) i).measure_preimage
      (measurableSet_lt (measurable_const (a := M)) (continuous_abs.measurable.comp (hm i))).nullMeasurableSet
    refine he.le.trans (le_trans (measure_mono ?_) ((Programs.Univ.meas_ge_le_ofReal_integral
      (hi i).2.2.1 (fun _ => trialWeight_nonneg _ _ _) hd).trans
        (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right (hi i).2.2.2 hd.le))))
    intro x hx
    change M < |X i x| at hx
    change D ≤ trialWeight c β (X i x)
    unfold D trialWeight
    rw [← sq_abs (X i x)]
    exact mul_le_mul (pow_le_pow_left₀ hM.le hx.le _) (Real.exp_le_exp.2
      (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hM.le hx.le hβ.le) hc.le))
      (Real.exp_pos _).le (sq_nonneg _)
  have hF (i) := trial_tilt hc hβ hβ₁ hM ht ht' (hm i) (hi i).1 (hi i).2.1 (hi i).2.2.1
  have hf (i x) : 0 ≤ F i x := trialFactor_nonneg _ _ _
  have hG : Integrable (fun y : Fin m → Ω => ∏ i, F i (y i)) P :=
    Integrable.fintype_prod (μ := fun _ => μ) (f := F) fun i => (hF i).1
  have hg : P {y | Real.exp (t*M) ≤ ∏ i, F i (y i)} ≤
      ENNReal.ofReal ((∏ i, (1+t^2*U i)) / Real.exp (t*M)) := by
    refine (Programs.Univ.meas_ge_le_ofReal_integral hG
      (fun _ => prod_nonneg fun i _ => hf i _) (Real.exp_pos _)).trans
        (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right ?_ (Real.exp_pos _).le))
    unfold P
    rw [integral_fintype_prod_eq_prod F]
    exact prod_le_prod₀ (fun i _ => integral_nonneg (hf i)) fun i _ =>
      (hF i).2.trans (add_le_add_right (mul_le_mul_of_nonneg_left (hi i).2.2.2 (sq_nonneg _)) _)
  have hs : {y : Fin m → Ω | M ≤ ∑ i, X i (y i)} ⊆
      E ∪ {y | Real.exp (t*M) ≤ ∏ i, F i (y i)} := by
    intro y hy
    by_cases he : y ∈ E
    · exact Or.inl he
    right
    have heq (i) : F i (y i) = Real.exp (t*X i (y i)) :=
      ite_eq_left (show |X i (y i)| ≤ M from
        le_of_not_gt fun h => he (Set.mem_iUnion.2 ⟨i,h⟩))
    simp only [Set.mem_ofPred, heq, ← Real.exp_sum, ← mul_sum]
    exact Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left hy ht)
  refine (measure_mono hs).trans ((measure_union_le _ _).trans ((add_le_add hE hg).trans ?_))
  exact (ENNReal.ofReal_add (div_nonneg (sum_nonneg fun i _ => hu i) hd.le)
    (div_nonneg (prod_nonneg fun i _ => add_nonneg zero_le_one
      (mul_nonneg (sq_nonneg _) (hu i))) (Real.exp_pos _).le)).symm.le

end TensorEngine.VardimReal.BorelTails
