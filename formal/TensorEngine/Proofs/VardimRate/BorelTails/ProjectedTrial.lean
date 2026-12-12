import TensorEngine.Proofs.Programs.Measurable.CondLaw
import TensorEngine.Proofs.Programs.Measurable.RowConcentration
import TensorEngine.Proofs.VardimRate.BorelTails.MarginalSpike
import TensorEngine.Proofs.VardimRate.BorelTails.ProductTilt
import TensorEngine.Proofs.VardimRate.BorelTails.TrialSection

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable

open Matrix

variable {m : ℕ} {M t β c : ℝ}

/-- Chernoff on the standardized projected Gaussian, with costs under the unprojected law. -/
lemma projected_trial (P : Matrix (Fin m) (Fin m) ℝ)
    (hs : P.transpose = P) (hP : P * P = P) (hd : ∀ i, P i i ≤ 1/4)
    (hc : 0 < c) (hβ : 0 < β) (hβ₁ : β ≤ 1) (hM : 0 < M)
    (ht : 0 ≤ t) (ht' : t ≤ c*M^(β-1)) (U : Fin m → ℝ) (hu : ∀ i, 0 ≤ U i)
    (X : Fin m → ℝ → ℝ) (hm : ∀ i, Measurable (X i))
    (hi : ∀ i, Integrable (X i) (gaussianReal 0 1) ∧ (∫ y, X i y ∂gaussianReal 0 1) = 0 ∧
      Integrable (fun y => trialWeight (2*c) β (X i y)) (gaussianReal 0 1) ∧
      4*(∫ y, trialWeight (2*c) β (X i y) ∂gaussianReal 0 1) ≤ U i) :
    stdPi m {e | M ≤ ∑ i, X i (e i - (P *ᵥ e) i)} ≤
      ENNReal.ofReal (Real.exp P.trace * trialCost M c β t U) := by
  let p := fun i => P i i
  have hp (i) : 0 ≤ p i := by
    change 0 ≤ P i i
    rw [← hP,Matrix.mul_apply]
    exact sum_nonneg fun j _ => by
      rw [show P j i = P i j from congrArg (fun Q : Matrix (Fin m) (Fin m) ℝ => Q i j) hs]
      exact mul_self_nonneg _
  have hl (i) : P i i < 1 := (hd i).trans_lt (by norm_num)
  let μ := multivariateGaussian 0 (projCorr P)
  let L := toEuclideanCLM (𝕜 := ℝ) (projStd P) ∘ WithLp.toLp 2
  have hLm : Measurable L := (toEuclideanCLM (𝕜 := ℝ) (projStd P)).continuous.measurable.comp
    (WithLp.measurable_toLp 2 _)
  have hlaw : (stdPi m).map L = μ := by
    unfold L μ
    rw [← Measure.map_map (toEuclideanCLM (𝕜 := ℝ) (projStd P)).continuous.measurable
      (WithLp.measurable_toLp 2 _), stdPi, map_pi_eq_stdGaussian, map_stdGaussian_projStd hs hP]
  have hpos := projCorr_posSemidef hs hP
  have hdg : ∀ i, projCorr P i i = 1 := fun i => projCorr_diag (hl i)
  have hprod := prodIneq_multivariateGaussian hpos hdg (projCorr_le_two hs hP
    (fun i => (hd i).trans (by norm_num)))
  have ht2 : 2*t ≤ 2*c*M^(β-1) := by linarith
  have hF (i) := trial_tilt (by positivity : 0 < 2*c) hβ hβ₁ hM (by positivity : 0 ≤ 2*t)
    ht2 (hm i) (hi i).1 (hi i).2.1 (hi i).2.2.1
  let s := fun i => Real.sqrt (1-p i)
  let B := {y : EuclideanSpace ℝ (Fin m) | M ≤ ∑ i, X i (s i*y i)}
  have hb : MeasurableSet B := measurableSet_le measurable_const
    (measurable_sum _ fun i _ => (hm i).comp (measurable_const.mul (measurable_coord i)))
  have he (e) (i) : s i * L e i = e i - (P *ᵥ e) i := by
    rw [show s i = Real.sqrt (1-P i i) from rfl]
    have he := (projStd_row_scale (hl i) e).symm
    simp only [sub_mulVec,one_mulVec] at he
    exact he
  have hB : stdPi m {e | M ≤ ∑ i, X i (e i - (P *ᵥ e) i)} = μ B := by
    rw [← hlaw,Measure.map_apply hLm hb]
    simp only [B,Set.preimage_ofPred_eq,he]
  rw [hB]
  have hh := product_tilt hprod p hp hd ht X hm U hu fun i => ⟨(hF i).1, (hF i).2.trans
    (by linarith [mul_le_mul_of_nonneg_left (hi i).2.2.2 (sq_nonneg t)])⟩
  let D := M^2 * Real.exp (c*M^β)
  have hd₀ : 0 < D := by
    unfold D
    positivity
  have hsp : μ {y | ∃ i, M < |X i (s i*y i)|} ≤ ENNReal.ofReal ((∑ i, U i)/D) := by
    rw [Set.ofPred_exists]
    refine (measure_iUnion_fintype_le _ _).trans ?_
    rw [sum_div, ENNReal.ofReal_sum_of_nonneg (fun i _ => div_nonneg (hu i) hd₀.le)]
    refine sum_le_sum fun i _ => ?_
    have h := marginal_spike i (map_eval_multivariateGaussian hpos hdg i) (p i) (hp i) (hd i)
      (by positivity : 0 < 2*c) hβ hM (X i) (hm i) (hi i).2.2.1
    refine h.trans (ENNReal.ofReal_le_ofReal (div_le_div₀ (hu i) ?_ hd₀ ?_))
    · linarith [hu i,(hi i).2.2.2]
    · exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2
        (mul_le_mul_of_nonneg_right (by linarith : c ≤ 2*c) (by positivity))) (sq_nonneg _)
  refine hh.trans ((add_le_add hsp le_rfl).trans ?_)
  have ha := div_nonneg (sum_nonneg (s := univ) (fun i _ => hu i)) hd₀.le
  have htr : 1 ≤ Real.exp P.trace := Real.one_le_exp_iff.2 (sum_nonneg fun i _ => hp i)
  rw [← ENNReal.ofReal_add ha (div_nonneg (mul_nonneg (Real.exp_pos _).le (prod_nonneg
    (fun i _ => add_nonneg zero_le_one (mul_nonneg (sq_nonneg _) (hu i))))) (Real.exp_pos _).le)]
  apply ENNReal.ofReal_le_ofReal
  unfold trialCost
  rw [mul_add, mul_div_assoc]
  exact add_le_add (le_mul_of_one_le_left ha htr) le_rfl

end TensorEngine.VardimReal.BorelTails
