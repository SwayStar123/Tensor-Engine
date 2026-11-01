/- Gaussian-hidden, zero-readout instance of the executed nonlinear MLP. -/
import TensorEngine.Proofs.LearningRateTransfer.ZeroReadout
import TensorEngine.Proofs.Programs.General.X.MlpTanh
import TensorEngine.Proofs.Programs.InProb.Prob

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer.ZeroReadout

open Programs Programs.GenX Programs.InProb

abbrev tanhDerivative (x : ℝ) : ℝ := 1 - Real.tanh x ^ 2
abbrev initPhi := mlpPhi Real.tanh tanhDerivative (fun f => f - 1) 1 0 1
abbrev initPsi := mlpPsi Real.tanh tanhDerivative (fun f => f - 1) 1 0 1
abbrev initTheta := thetaStarG mlpMat mlpTr (fun _ => 1) initPhi initPsi 7 7

/-- The Gaussian input weights used by the existing NETSOR MLP. -/
def gaussianU {n : ℕ} (Ws : Idx 5 n → ℝ) : Fin n → Fin 2 → ℝ :=
  mlpNetU (mlpG Real.tanh tanhDerivative (fun f => f - 1) 1 0 1 Ws)

/-- The squared hidden-feature average before training. -/
def gaussianMoment (n : ℕ) (Ws : Idx 5 n → ℝ) : ℝ :=
  featureMoment Real.tanh (blk Ws 3) (gaussianU Ws) ![1, 0]

/-- The first hidden Gaussian pivot. -/
def hiddenPivot : ℝ := pg initTheta 0 3 3

/-- The deterministic limit of the hidden-feature second moment. -/
def limitMoment : ℝ := ∫ ξ : Fin 7 → ℝ, Real.tanh (hiddenPivot * ξ 3) ^ 2 ∂stdPi 7

lemma init_nondegenerate : NonDegenerateG mlpMat mlpTr (fun _ => 1) initPhi initPsi 7 :=
  (mlp_step_limit 1 0 1 lip_tanh lip_dtanh (squared_loss_hyps 1 one_ne_zero).2.1
    tanh_ne_zero_somewhere dtanh_ne_zero_somewhere (squared_loss_hyps 1 one_ne_zero).2.2).1

lemma hiddenPivot_ne_zero : hiddenPivot ≠ 0 := by
  have h := init_nondegenerate 3 5 (by norm_num) (by norm_num) (by decide)
  unfold hiddenPivot initTheta
  rw [pivotStar_first _ _ _ _ _ (show 3 < 7 by norm_num) (mlp_first_cls (by simp))]
  rw [cholRec_first _ _ (mlp_first_cls (by simp))] at h
  exact h

lemma init_row3 (ξ : Fin 7 → ℝ) :
    zG mlpMat mlpTr (fun _ => 1) initPhi 7 initTheta ξ 3 = hiddenPivot * ξ 3 := by
  exact zG_first_use mlpMat mlpTr (fun _ => 1) initPhi
    (k := 3) (by intro s hs; interval_cases s <;> decide) 7 (by norm_num) initTheta ξ

/-- The limit loss is genuinely curved: its hidden-feature moment is strictly positive. -/
theorem limitMoment_pos : 0 < limitMoment := by
  have hplx : Plx (fun ξ : Fin 7 → ℝ => Real.tanh (hiddenPivot * ξ 3)) :=
    ((plx_const hiddenPivot).mul (plx_coord 3)).comp lip_tanh
  obtain ⟨L, p, hpl⟩ := hplx.pl
  have := isOpenPosMeasure_stdPi 7
  have hn : Real.tanh (hiddenPivot * (hiddenPivot⁻¹)) ≠ 0 := by
    rw [mul_inv_cancel₀ hiddenPivot_ne_zero]
    exact fun h => one_ne_zero (Real.tanh_injective (h.trans Real.tanh_zero.symm))
  have h := integral_pos_of_integrable_nonneg_nonzero
    (μ := stdPi 7) (x := fun _ => hiddenPivot⁻¹)
    (hpl.continuous.mul hpl.continuous) (integrable_sq_of_pl hpl)
    (fun ξ => mul_self_nonneg _) (mul_ne_zero hn hn)
  simpa only [limitMoment, sq, Pi.mul_apply] using h

/-- Gaussian initialization supplies the feature-moment LLN, with no loss-error hypothesis. -/
theorem gaussianMoment_limit : ToConst gaussianMoment limitMoment := by
  obtain ⟨L, p, hpl⟩ := ((plx_coord (3 : Fin 7)).comp lip_tanh).pl
  have hm := (mlp_step_limit 1 0 1 lip_tanh lip_dtanh (squared_loss_hyps 1 one_ne_zero).2.1
    tanh_ne_zero_somewhere dtanh_ne_zero_somewhere (squared_loss_hyps 1 one_ne_zero).2.2).2.1
  intro ε hε
  have h := hm (fun u => Real.tanh (u 3) ^ 2) _ _ hpl.sq ε hε
  change Tendsto (fun n => matsLaw 5 n {Ws | ε ≤ |gaussianMoment n Ws - limitMoment|}) atTop (𝓝 0)
  simp only [gaussianMoment, featureMoment, gaussianU, net_h2, limitMoment]
  simpa only [mlpG, init_row3] using h

/-- Arbitrary deterministic hidden-group rates; each may depend on width and the candidate base LR. -/
def gaussianLoss (rateU rateW : ℕ → ℝ → ℝ) (n : ℕ) (Ws : Idx 5 n → ℝ) (η : ℝ) : ℝ :=
  loss Real.tanh tanhDerivative 1 (rateU n η) (rateW n η) η (blk Ws 3) (gaussianU Ws) ![1, 0]

lemma gaussianLoss_eq (rateU rateW : ℕ → ℝ → ℝ) (n : ℕ) (Ws : Idx 5 n → ℝ) (η : ℝ) :
    gaussianLoss rateU rateW n Ws η = (η * gaussianMoment n Ws - 1) ^ 2 / 2 := by
  simp only [gaussianLoss, loss, stepOutput_eq, mul_one, gaussianMoment]

/-- The reciprocal feature moment, an explicit global optimizer. -/
def gaussianOptimal (n : ℕ) (Ws : Idx 5 n → ℝ) : ℝ := (gaussianMoment n Ws)⁻¹

lemma gaussianMoment_nonneg (n : ℕ) (Ws : Idx 5 n → ℝ) : 0 ≤ gaussianMoment n Ws :=
  div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)

/-- The explicit optimizer is a global minimizer, including the zero-feature event. -/
theorem gaussianOptimal_minimizes (rateU rateW : ℕ → ℝ → ℝ) (n : ℕ) (Ws : Idx 5 n → ℝ) :
    ∀ η, gaussianLoss rateU rateW n Ws (gaussianOptimal n Ws) ≤ gaussianLoss rateU rateW n Ws η := by
  intro η
  simp only [gaussianLoss_eq, gaussianOptimal]
  by_cases hq : gaussianMoment n Ws = 0
  · simp [hq]
  · rw [inv_mul_cancel₀ hq]
    simpa using div_nonneg (sq_nonneg (η * gaussianMoment n Ws - 1)) (by norm_num : (0 : ℝ) ≤ 2)

lemma inv_bad_subset {q ε x : ℝ} (hq : 0 < q) (hε : 0 < ε)
    (hx : ε ≤ |x⁻¹ - q⁻¹|) : min (q / 2) (ε * q ^ 2 / 2) ≤ |x - q| := by
  by_contra hb
  have hb' : |x - q| < min (q / 2) (ε * q ^ 2 / 2) := lt_of_not_ge hb
  have hsmall := lt_of_lt_of_le hb' (min_le_left _ _)
  have hsmall' := lt_of_lt_of_le hb' (min_le_right _ _)
  have hxq : q / 2 < x := by linarith [(abs_lt.mp hsmall).1]
  have hxpos : 0 < x := by linarith
  have he : x⁻¹ - q⁻¹ = -(x - q) / (x * q) := by
    field_simp
    ring
  rw [he, abs_div, abs_neg, abs_of_pos (mul_pos hxpos hq)] at hx
  have hprod := (le_div_iff₀ (mul_pos hxpos hq)).mp hx
  have hmul := mul_lt_mul_of_pos_left hxq (mul_pos hε hq)
  nlinarith

/-- The optimal base learning rate converges to a strictly positive finite constant. -/
theorem gaussianOptimal_limit : ToConst gaussianOptimal limitMoment⁻¹ := by
  intro ε hε
  refine Programs.Stab.tendsto_measure_zero_of_subset' (fun n Ws hw => ?_)
    (gaussianMoment_limit (min (limitMoment / 2) (ε * limitMoment ^ 2 / 2)) (by
      exact lt_min (by positivity [limitMoment_pos]) (by positivity [limitMoment_pos])))
  exact inv_bad_subset limitMoment_pos hε hw

/-- On a nonzero-feature sample, every global minimizer is the reciprocal feature moment. -/
lemma gaussian_argmin_eq (rateU rateW : ℕ → ℝ → ℝ) (n : ℕ) (Ws : Idx 5 n → ℝ) (η : ℝ)
    (hq : 0 < gaussianMoment n Ws)
    (harg : ∀ a, gaussianLoss rateU rateW n Ws η ≤ gaussianLoss rateU rateW n Ws a) :
    η = gaussianOptimal n Ws := by
  have hmin := (unique_argmin Real.tanh tanhDerivative one_ne_zero 0 0 (blk Ws 3)
    (gaussianU Ws) ![1, 0] hq).2.2 η
  apply hmin.mp
  simpa only [loss, stepOutput_eq, mul_one, gaussianLoss_eq, gaussianOptimal, gaussianMoment]
    using harg (gaussianOptimal n Ws)

/-- Every global argmin transfers, despite arbitrary hidden LR scaling. No convergence hypothesis is assumed. -/
theorem gaussian_any_argmin_limit (rateU rateW : ℕ → ℝ → ℝ) (η : RV 5)
    (harg : ∀ n Ws a, gaussianLoss rateU rateW n Ws (η n Ws) ≤ gaussianLoss rateU rateW n Ws a) :
    ToConst η limitMoment⁻¹ := by
  apply toConst_of_eq_off gaussianOptimal_limit
    (gaussianMoment_limit (limitMoment / 2) (by positivity [limitMoment_pos]))
  intro n Ws hgood
  have hs : |gaussianMoment n Ws - limitMoment| < limitMoment / 2 := lt_of_not_ge hgood
  have hq : 0 < gaussianMoment n Ws := by linarith [(abs_lt.mp hs).1, limitMoment_pos]
  exact gaussian_argmin_eq rateU rateW n Ws (η n Ws) hq (harg n Ws)

lemma gaussianMoment_le_one (n : ℕ) (Ws : Idx 5 n → ℝ) : gaussianMoment n Ws ≤ 1 := by
  by_cases hn : n = 0
  · subst n
    simp [gaussianMoment, featureMoment]
  have hnpos : 0 < (n : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  unfold gaussianMoment featureMoment
  apply (div_le_iff₀ hnpos).mpr
  calc
    _ ≤ ∑ _ : Fin n, (1 : ℝ) := sum_le_sum fun i _ => tanh_sq_le_one _
    _ = 1 * (n : ℝ) := by simp

lemma limitMoment_le_one : limitMoment ≤ 1 :=
  le_of_toConst gaussianMoment_limit (toConst_const 1) gaussianMoment_le_one

/-- Explicit uniform bound for the executed loss on any bounded LR set. -/
theorem gaussianLoss_error_bound (rateU rateW : ℕ → ℝ → ℝ) (n : ℕ) (Ws : Idx 5 n → ℝ)
    {B η : ℝ} (hB : 0 ≤ B) (hη : |η| ≤ B) :
    |gaussianLoss rateU rateW n Ws η - (η * limitMoment - 1) ^ 2 / 2| ≤
      B * (B + 1) * |gaussianMoment n Ws - limitMoment| := by
  have hq0 := gaussianMoment_nonneg n Ws
  have hq1 := gaussianMoment_le_one n Ws
  have hQ0 := limitMoment_pos.le
  have hQ1 := limitMoment_le_one
  have hsum : 0 ≤ gaussianMoment n Ws + limitMoment := add_nonneg hq0 hQ0
  have hsum2 : gaussianMoment n Ws + limitMoment ≤ 2 := by linarith
  have hterm : |η * (gaussianMoment n Ws + limitMoment) - 2| ≤ 2 * (B + 1) := by
    calc
      _ ≤ |η * (gaussianMoment n Ws + limitMoment)| + |(2 : ℝ)| := abs_sub _ _
      _ = |η| * (gaussianMoment n Ws + limitMoment) + 2 := by
        rw [abs_mul, abs_of_nonneg hsum]
        norm_num
      _ ≤ B * 2 + 2 := by gcongr
      _ = 2 * (B + 1) := by ring
  rw [gaussianLoss_eq]
  have he : (η * gaussianMoment n Ws - 1) ^ 2 / 2 - (η * limitMoment - 1) ^ 2 / 2 =
      η * (gaussianMoment n Ws - limitMoment) * (η * (gaussianMoment n Ws + limitMoment) - 2) / 2 := by ring
  rw [he, abs_div, abs_mul, abs_mul]
  rw [abs_two]
  calc
    _ ≤ B * |gaussianMoment n Ws - limitMoment| * (2 * (B + 1)) / 2 := by gcongr
    _ = _ := by ring

/-- Uniform convergence in probability of the executed nonlinear loss, allowing arbitrary hidden LR exponents. -/
theorem gaussianLoss_uniform_limit (rateU rateW : ℕ → ℝ → ℝ) {B : ℝ} (hB : 0 ≤ B)
    {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n => matsLaw 5 n {Ws | ∃ η : ℝ, |η| ≤ B ∧
      ε ≤ |gaussianLoss rateU rateW n Ws η - (η * limitMoment - 1) ^ 2 / 2|}) atTop (𝓝 0) := by
  have hC : 0 < B * (B + 1) + 1 := by positivity
  refine Programs.Stab.tendsto_measure_zero_of_subset' (fun n Ws hw => ?_)
    (gaussianMoment_limit (ε / (B * (B + 1) + 1)) (by positivity))
  obtain ⟨η, hη, herr⟩ := hw
  change ε / (B * (B + 1) + 1) ≤ |gaussianMoment n Ws - limitMoment|
  apply (div_le_iff₀ hC).mpr
  have hb := gaussianLoss_error_bound rateU rateW n Ws hB hη
  nlinarith [abs_nonneg (gaussianMoment n Ws - limitMoment)]

set_option maxHeartbeats 1000000 in
lemma measurable_gaussianMoment (n : ℕ) : Measurable (gaussianMoment n) := by
  have hm := measurable_gvarsTM mlpMat mlpTr (fun _ => 1) (n := n)
    (meas_xM (fun _ => 1)
      (jointPL_mlpPhi 1 0 1 lip_tanh lip_dtanh (squared_loss_hyps 1 one_ne_zero).2.1)
      (jointPL_mlpPsi 1 0 1 lip_tanh lip_dtanh (squared_loss_hyps 1 one_ne_zero).2.1)) 7
  unfold gaussianMoment featureMoment gaussianU
  simp only [net_h2]
  simp only [mlpG]
  exact (Finset.measurable_sum _ fun i _ =>
    (lip_tanh.continuous.measurable.comp
      ((measurable_pi_apply (3 : Fin 7)).comp ((measurable_pi_apply i).comp hm))).pow_const 2).div_const _

/-- A measurable optimizer exists; its positive deterministic limit has nonzero loss curvature. -/
theorem gaussian_witness :
    (∀ n, Measurable (gaussianOptimal n)) ∧ 0 < limitMoment⁻¹ ∧
    (∀ η : ℝ, (η * limitMoment - 1) ^ 2 / 2 =
      (limitMoment ^ 2 / 2) * |η - limitMoment⁻¹| ^ 2) ∧ 0 < limitMoment ^ 2 / 2 := by
  refine ⟨fun n => (measurable_gaussianMoment n).inv, inv_pos.mpr limitMoment_pos, ?_, by positivity [limitMoment_pos]⟩
  intro η
  rw [sq_abs]
  field_simp [limitMoment_pos.ne']

end TensorEngine.LearningRateTransfer.ZeroReadout

#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.limitMoment_pos
#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.gaussianMoment_limit

#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.gaussianOptimal_limit
#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.gaussian_any_argmin_limit

#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.gaussianLoss_uniform_limit

#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.gaussian_witness
