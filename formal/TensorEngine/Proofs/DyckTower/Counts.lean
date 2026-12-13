import TensorEngine.Proofs.Programs.Measurable.RowConcentration
import Mathlib.Analysis.Complex.ExponentialBounds

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable

open Real

variable {n : ℕ} {A : Set ℝ}

/-- Projection on the constant vector in the closing class. -/
def ones (n : ℕ) : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun _ _ => (n : ℝ)⁻¹

/-- Standardized innovations at the closing use (true), or iid innovations downstream (false). -/
def noise (first : Bool) (n : ℕ) : Measure (Fin n → ℝ) :=
  if first then (multivariateGaussian 0 (projCorr (ones n))).map WithLp.ofLp else stdPi n

instance (first : Bool) : IsProbabilityMeasure (noise first n) := by
  unfold noise
  split
  · exact (Measure.isProbabilityMeasure_map_iff (WithLp.measurable_ofLp _ _).aemeasurable).mpr inferInstance
  infer_instance

lemma ones_idem (m : ℕ) : (ones m).transpose = ones m ∧ ones m * ones m = ones m := by
  have hs : (ones m).transpose = ones m := by
    ext
    rfl
  have hp : ones m * ones m = ones m := by
    ext i j
    have h : (m:ℝ) ≠ 0 := Nat.cast_ne_zero.mpr i.pos.ne'
    simp [ones, Matrix.mul_apply]
    field_simp
  exact ⟨hs,hp⟩

private lemma projection (hn : 2 ≤ n) :
    ProdIneq (multivariateGaussian 0 (projCorr (ones n))) ∧
    ∀ i, (multivariateGaussian 0 (projCorr (ones n))).map (fun x => x i) = gaussianReal 0 1 := by
  obtain ⟨hs,hp⟩ := ones_idem n
  have hl (i : Fin n) : ones n i i ≤ 1/2 := by
    change (n : ℝ)⁻¹ ≤ _
    rw [← one_div]
    exact one_div_le_one_div_of_le (by norm_num) (by exact_mod_cast hn)
  have hd (i : Fin n) := projCorr_diag ((hl i).trans_lt (by norm_num : (1:ℝ)/2 < 1))
  have h := projCorr_posSemidef hs hp
  exact ⟨prodIneq_multivariateGaussian h hd (projCorr_le_two hs hp hl), map_eval_multivariateGaussian h hd⟩

/-- Number of rows activating the next input. -/
def hits (A : Set ℝ) (x : Fin n → ℝ) := ∑ i, A.indicator (1 : ℝ → ℝ) (x i)

lemma hitsMeas (hA : MeasurableSet A) : Measurable (hits (n := n) A) :=
  Finset.measurable_sum _ fun i _ => (measurable_const.indicator hA).comp (measurable_pi_apply i)

lemma hitsNN (A : Set ℝ) (x : Fin n → ℝ) : 0 ≤ hits A x :=
  sum_nonneg fun _ _ => Set.indicator_nonneg (fun _ _ => zero_le_one) _

lemma hitsBound (A : Set ℝ) (x : Fin n → ℝ) : hits A x ≤ n := by
  have h (i : Fin n) : A.indicator (1 : ℝ → ℝ) (x i) ≤ 1 := by
    by_cases h : x i ∈ A <;> simp [h]
  simpa [hits] using sum_le_sum (s := univ) (fun i _ => h i)

lemma hitsZero (x : Fin n → ℝ) (h : hits A x < 1) : hits A x = 0 := by
  refine sum_eq_zero fun i _ => Set.indicator_of_notMem (fun hi => h.not_ge ?_) _
  have he := single_le_sum (s := univ) (f := fun i => A.indicator (1 : ℝ → ℝ) (x i))
    (fun _ _ => Set.indicator_nonneg (fun _ _ => zero_le_one) _) (mem_univ i)
  simpa [hi, hits] using he

variable {first : Bool}

lemma markov (hn : 2 ≤ n) (hA : MeasurableSet A) {p : ℝ} (hp : (gaussianReal 0 1).real A ≤ p) (t : ℝ) :
    t * (noise first n).real {x | t ≤ hits A x} ≤ n * p := by
  have he (i : Fin n) : (noise first n).map (fun x => x i) = gaussianReal 0 1 := by
    cases first
    · exact (measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) i).map_eq
    simp only [noise, ↓reduceIte]
    rw [Measure.map_map (measurable_pi_apply _) (WithLp.measurable_ofLp _ _)]
    exact (projection hn).2 i
  have hi (i : Fin n) : Integrable (fun x => A.indicator (1 : ℝ → ℝ) (x i)) (noise first n) :=
    ((integrable_const 1).indicator ((measurable_pi_apply i) hA)).congr (ae_of_all _ fun x => by
      by_cases h : x i ∈ A <;> simp [h])
  refine (mul_meas_ge_le_integral_of_nonneg (ae_of_all _ (hitsNN A))
    (integrable_finsetSum _ fun i _ => hi i) t).trans ?_
  unfold hits
  rw [integral_finsetSum _ fun i _ => hi i]
  have hi' (i : Fin n) : (∫ x, A.indicator (1 : ℝ → ℝ) (x i) ∂noise first n) ≤ p := by
    rw [← integral_map (measurable_pi_apply i).aemeasurable
      (measurable_const.indicator hA).aestronglyMeasurable, he, integral_indicator_one hA]
    exact hp
  simpa using sum_le_sum (s := univ) (fun i _ => hi' i)

private lemma bernoulli (hA : MeasurableSet A) (a : ℝ) :
    (∫ x, exp (a * A.indicator (1 : ℝ → ℝ) x) ∂gaussianReal 0 1) =
      1 + (exp a - 1) * (gaussianReal 0 1).real A := by
  have he (x : ℝ) : exp (a * A.indicator (1 : ℝ → ℝ) x) = 1 + A.indicator (fun _ => exp a - 1) x := by
    by_cases h : x ∈ A <;> simp [h]
  simp_rw [he]
  rw [integral_add (integrable_const _) ((integrable_const _).indicator hA),
    integral_indicator_const _ hA]
  simp [mul_comm]

private lemma mgfBound (hn : 2 ≤ n) (hA : MeasurableSet A) {p : ℝ} (hp : (gaussianReal 0 1).real A ≤ p) :
    (∫ x, exp (hits A x) ∂noise first n) ≤ exp (n * (3.2*p)) := by
  let g := fun x => exp (A.indicator (1 : ℝ → ℝ) x)
  have hg : Measurable g := (measurable_const.indicator hA).exp
  have h₀ := measureReal_nonneg.trans hp
  have h₁ : exp 1 < 2.719 := by linarith [exp_one_lt_d9]
  have h₂ : exp 2 < 7.4 := by
    rw [show (2:ℝ) = 1+1 by norm_num, exp_add]
    nlinarith [exp_pos 1]
  unfold hits
  simp_rw [exp_sum]
  rw [exp_nat_mul]
  cases first
  · change (∫ x, ∏ i, g (x i) ∂Measure.pi (fun _ : Fin n => gaussianReal 0 1)) ≤ _
    rw [integral_fintype_prod_eq_prod (fun _ => g), prod_const, card_univ, Fintype.card_fin]
    have hb := bernoulli hA 1
    simp only [one_mul] at hb
    apply pow_le_pow_left₀ (integral_nonneg fun _ => (exp_pos _).le)
    rw [show (∫ x, g x ∂gaussianReal 0 1) = _ from hb]
    nlinarith [add_one_le_exp (3.2*p), measureReal_nonneg (μ := gaussianReal 0 1) (s := A)]
  · have h := (projection hn).1 (fun _ => g) (fun _ => hg) 1 (exp 1) one_pos fun i x => by
      by_cases hx : x ∈ A <;> simp [g, hx]
    simp only [prod_const, card_univ, Fintype.card_fin] at h
    change (∫ x, ∏ i, g (x i) ∂noise true n) ≤ _
    simp only [noise, ↓reduceIte]
    rw [integral_map (f := fun x : Fin n → ℝ => ∏ i, g (x i)) (WithLp.measurable_ofLp _ _).aemeasurable
      (Finset.measurable_prod _ fun i _ => hg.comp (measurable_pi_apply i)).aestronglyMeasurable]
    apply h.trans
    apply pow_le_pow_left₀ (sqrt_nonneg _)
    apply sqrt_le_iff.mpr
    refine ⟨(exp_pos _).le, ?_⟩
    have he (x : ℝ) : g x ^ 2 = exp (2 * A.indicator (1 : ℝ → ℝ) x) := by
      rw [two_mul, exp_add, sq]
    simp_rw [he]
    rw [bernoulli hA, sq, ← exp_add]
    nlinarith [add_one_le_exp (3.2*p + 3.2*p), measureReal_nonneg (μ := gaussianReal 0 1) (s := A)]

/-- Product-inequality Chernoff at the window, iid Binomial Chernoff at every later evaluation. -/
lemma chernoff (hn : 2 ≤ n) (hA : MeasurableSet A) {p t : ℝ}
    (hp : (gaussianReal 0 1).real A ≤ p) (ht : exp 2 * p * n ≤ t) :
    (noise first n).real {x | t ≤ hits A x} ≤ exp (-0.56*t) := by
  have hi : Integrable (fun x => exp (hits A x)) (noise first n) :=
    Integrable.of_bound (hitsMeas hA).exp.aestronglyMeasurable (exp n) (ae_of_all _ fun x => by
      rw [norm_of_nonneg (exp_pos _).le]
      exact exp_le_exp.mpr (hitsBound A x))
  have h := mul_meas_ge_le_integral_of_nonneg (ae_of_all _ fun _ => (exp_pos _).le) hi (exp t)
  simp only [exp_le_exp] at h
  apply le_of_mul_le_mul_left _ (exp_pos t)
  rw [← exp_add]
  apply (h.trans (mgfBound hn hA hp)).trans
  apply exp_le_exp.mpr
  have he : 7.3 ≤ exp 2 := by
    rw [show (2:ℝ) = 1+1 by norm_num, exp_add]
    nlinarith [exp_one_gt_d9]
  have h₀ := measureReal_nonneg.trans hp
  linarith [show 0 ≤ p*n by positivity, mul_le_mul_of_nonneg_right he (show 0 ≤ p*n by positivity)]

end TensorEngine.BorelFeedback.VarDim.Tower
