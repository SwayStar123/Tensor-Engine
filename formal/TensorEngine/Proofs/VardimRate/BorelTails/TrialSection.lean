import TensorEngine.Proofs.VardimRate.BetaStar.TruncatedMGF
import TensorEngine.Proofs.VardimRate.BorelTails.TrialMoment

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

variable {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
  {c β M t : ℝ} {m : ℕ}

/-- Integrating the tilt only over the no-spike event avoids a conditional truncation bias. -/
private lemma trial_tilt (hc : 0 < c) (hβ : 0 < β) (hβ₁ : β ≤ 1) (hM : 0 < M)
    (ht : 0 ≤ t) (ht' : t ≤ c*M^(β-1)) {X : Ω → ℝ} (hm : Measurable X)
    (hi : Integrable X μ) (hz : ∫ x, X x ∂μ = 0)
    (hw : Integrable (fun x => trialWeight c β (X x)) μ) :
    let F := {x | |X x| ≤ M}.indicator (fun x => Real.exp (t*X x))
    Integrable F μ ∧ (∫ x, F x ∂μ) ≤ 1 + t^2 * ∫ x, trialWeight c β (X x) ∂μ := by
  let S := {x | |X x| ≤ M}
  let F := S.indicator (fun x => Real.exp (t*X x))
  let G := fun x => 1 + t*X x + t^2*trialWeight c β (X x)
  have hg : Integrable G μ :=
    ((integrable_const 1).fun_add (hi.const_mul _)).fun_add (hw.const_mul _)
  have hpos (x) : 0 ≤ F x := Set.indicator_nonneg (fun _ _ => (Real.exp_pos _).le) x
  have hle (x) : F x ≤ G x := by
    by_cases hx : x ∈ S
    · have h := BetaStar.truncate_mul_abs_le X hM (show 0 < 2*c by positivity) hβ hβ₁
        (show t ≤ 2*c/2*M^(β-1) by linarith) x
      rw [BetaStar.truncate, Set.indicator_of_mem hx, show 2*c/2 = c by ring] at h
      rw [show F x = Real.exp (t*X x) from Set.indicator_of_mem hx _]
      refine (BetaStar.exp_quadratic _).trans ?_
      unfold G trialWeight
      rw [abs_mul, abs_of_nonneg ht]
      linarith [mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 h) (sq_nonneg (t*X x)),
        mul_nonneg (sq_nonneg (t*X x)) (Real.exp_pos (t*|X x|)).le]
    · rw [show F x = 0 from Set.indicator_of_notMem hx _]
      have h := Real.one_le_exp_iff.2 (by positivity : 0 ≤ c * |X x|^β)
      unfold G trialWeight
      linarith [mul_le_mul_of_nonneg_left h (sq_nonneg (t*X x)),sq_nonneg (1/2+t*X x)]
  have hiF : Integrable F μ := hg.mono'
    (((hm.const_mul t).exp.indicator (measurableSet_le (continuous_abs.measurable.comp hm) measurable_const)).aestronglyMeasurable)
    (ae_of_all _ fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hpos _)]
      exact hle x)
  refine ⟨hiF, (integral_mono hiF hg hle).trans_eq ?_⟩
  unfold G
  rw [integral_add ((integrable_const _).fun_add (hi.const_mul t)) (hw.const_mul _),
    integral_add (integrable_const _) (hi.const_mul _), integral_const_mul, integral_const_mul, hz]
  simp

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
  let S := fun i => {x | |X i x| ≤ M}
  let F := fun i => (S i).indicator (fun x => Real.exp (t*X i x))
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
  have hf (i x) : 0 ≤ F i x := Set.indicator_nonneg (fun _ _ => (Real.exp_pos _).le) x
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
      Set.indicator_of_mem (show y i ∈ S i from show |X i (y i)| ≤ M from
        le_of_not_gt fun h => he (Set.mem_iUnion.2 ⟨i,h⟩)) _
    simp only [Set.mem_ofPred, heq, ← Real.exp_sum, ← mul_sum]
    exact Real.exp_le_exp.2 (mul_le_mul_of_nonneg_left hy ht)
  refine (measure_mono hs).trans ((measure_union_le _ _).trans ((add_le_add hE hg).trans ?_))
  exact (ENNReal.ofReal_add (div_nonneg (sum_nonneg fun i _ => hu i) hd.le)
    (div_nonneg (prod_nonneg fun i _ => add_nonneg zero_le_one
      (mul_nonneg (sq_nonneg _) (hu i))) (Real.exp_pos _).le)).symm.le

end TensorEngine.VardimReal.BorelTails
