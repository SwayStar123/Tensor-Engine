import TensorEngine.Proofs.Programs.Measurable.CondStep
import TensorEngine.Proofs.VardimRate.BorelTails.TrialAverage

open MeasureTheory ProbabilityTheory Matrix Finset
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {n r : ℕ}

lemma projU_trace (x : ℕ → Fin n → ℝ) (S : Finset ℕ) (hD : IsUnit (gramOn x S).det) :
    (projU x S).trace = S.card := by
  rw [gramOn_eq_smul,det_smul] at hD
  have hd := isUnit_of_mul_isUnit_right hD
  rw [projU,trace_mul_comm,← Matrix.mul_assoc,Matrix.mul_nonsing_inv _ hd, Matrix.trace_one]
  simp

/-- The forward window has no opposite projection, so Hoeffding applies to independent rows. -/
lemma independent_window (hr : r ≤ n) (hr₀ : 0 < r)
    {M t : ℝ} (hM : 0 < M) (ht : 0 < t) (f : Fin n → ℝ → ℝ)
    (hf : ∀ i, Measurable (f i)) (hb : ∀ i x, |f i x| ≤ M) :
    stdPi n {e | t ≤ |winAvg r fun i => f i (e i) - ∫ z, f i z ∂gaussianReal 0 1|} ≤
      ENNReal.ofReal (2*Real.exp (-((r:ℝ)*t^2/(2*M^2)))) := by
  let g (i : Fin r) := f (Fin.castLE hr i)
  let μ := gaussianReal 0 1
  let X (i : Fin r) (y : ℝ) := g i y - ∫ z, g i z ∂μ
  let S (e : Fin r → ℝ) := ∑ i, X i (e i)
  have hm (i) : Measurable (X i) := (hf _).sub_const _
  have hind := iIndepFun_pi (μ := fun _ : Fin r => μ) (X := X) (fun i => (hm i).aemeasurable)
  let c := (‖M - -M‖₊ / 2) ^ 2
  have hc : (c : ℝ) = M^2 := by
    simp only [c, NNReal.coe_pow, NNReal.coe_div, coe_nnnorm, Real.norm_eq_abs, sub_neg_eq_add, NNReal.coe_ofNat]
    rw [abs_of_nonneg (by positivity)]
    ring
  have hg : HasSubgaussianMGF S (∑ _ : Fin r, c) (stdPi r) := by
    refine HasSubgaussianMGF.sum_of_iIndepFun hind (c := fun _ => c) (fun i _ => ?_)
    have he := integral_comp_eval (μ := fun _ : Fin r => μ) (i := i) (hf (Fin.castLE hr i)).aestronglyMeasurable
    have h := hasSubgaussianMGF_of_mem_Icc (μ := stdPi r) (X := fun e => g i (e i))
      ((hf _).comp (measurable_pi_apply i)).aemeasurable (a := -M) (b := M)
      (ae_of_all _ fun e => abs_le.mp (hb _ (e i)))
    change (∫ e, g i (e i) ∂stdPi r) = ∫ y, g i y ∂μ at he
    rw [he] at h
    exact h
  have hR : 0 < (r : ℝ) := Nat.cast_pos.2 hr₀
  let B := {e : Fin r → ℝ | (r:ℝ)*t ≤ |S e|}
  have hB : MeasurableSet B := measurableSet_le measurable_const
    (measurable_sum _ fun i _ => (hm i).comp (measurable_pi_apply i)).abs
  have hw := (trial_window μ hr).measure_preimage hB.nullMeasurableSet
  refine le_trans (measure_mono ?_) (hw.le.trans ?_)
  · intro e he
    change t ≤ |winAvg r _| at he
    rw [winAvg_eq hr, abs_mul, abs_inv, Nat.abs_cast, le_inv_mul_iff₀ hR] at he
    exact he
  change stdPi r B ≤ _
  rw [← ENNReal.ofReal_toReal (measure_ne_top _ _)]
  apply ENNReal.ofReal_le_ofReal
  have hsub : B ⊆ {e | (r:ℝ)*t ≤ S e} ∪ {e | (r:ℝ)*t ≤ -S e} :=
    fun e he => le_abs.1 (show (r:ℝ)*t ≤ |S e| from he)
  refine (measureReal_mono (μ := stdPi r) hsub).trans ((measureReal_union_le _ _).trans ?_)
  have heq : -((r:ℝ)*t)^2 / (2 * ((∑ _ : Fin r, c : ℝ≥0):ℝ)) = -((r:ℝ)*t^2/(2*M^2)) := by
    rw [NNReal.coe_sum]
    simp only [hc, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  rw [two_mul, ← heq]
  exact add_le_add (hg.measure_ge_le (by positivity)) (hg.neg.measure_ge_le (by positivity))

end TensorEngine.Programs.Measurable
