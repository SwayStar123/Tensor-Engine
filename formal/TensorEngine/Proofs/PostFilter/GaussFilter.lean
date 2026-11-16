/- A linear filter of iid centred Gaussians is Gaussian with the variance scaled by the filter's power: a filter
   w over T iid N(0, V) taps gives N(0, (Σ w²) V), entrywise on a matrix of independent histories, and the scaling
   g ↦ c g multiplies the variance by c². -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.ProductMeasure

open MeasureTheory ProbabilityTheory

namespace TensorEngine.PostFilter

variable {T : ℕ}

private lemma mk_sq (c : ℝ) : (NNReal.mk (c ^ 2) (sq_nonneg c)) = (c ^ 2).toNNReal :=
  NNReal.eq (by simp [Real.coe_toNNReal _ (sq_nonneg c)])

private lemma law_term (w : Fin T → ℝ) (V : NNReal) (a : Fin T) :
    (Measure.pi fun _ : Fin T => gaussianReal 0 V).map (fun x => w a * x a)
      = gaussianReal 0 ((w a ^ 2).toNNReal * V) := by
  have h1 : (Measure.pi fun _ : Fin T => gaussianReal 0 V).map (fun x => x a) = gaussianReal 0 V :=
    (measurePreserving_eval _ a).map_eq
  have h2 := Measure.map_map (μ := Measure.pi fun _ : Fin T => gaussianReal 0 V)
    (measurable_const_mul (w a)) (measurable_pi_apply a)
  rw [show (fun x : Fin T → ℝ => w a * x a) = (fun y : ℝ => w a * y) ∘ (fun x => x a) from rfl, ← h2, h1,
    gaussianReal_map_const_mul, mk_sq, mul_zero]

/-- The filter's law on one history of T taps. -/
lemma filter_law_finset (w : Fin T → ℝ) (V : NNReal) (S : Finset (Fin T)) :
    (Measure.pi fun _ : Fin T => gaussianReal 0 V).map (fun x => ∑ t ∈ S, w t * x t)
      = gaussianReal 0 ((∑ t ∈ S, w t ^ 2).toNNReal * V) := by
  classical
  induction S using Finset.induction_on with
  | empty => simp [Measure.map_const, gaussianReal_zero_var]
  | insert a S ha ih =>
    have hind := (iIndepFun_pi (μ := fun _ : Fin T => gaussianReal 0 V) (X := fun t (y : ℝ) => w t * y)
      fun t => (measurable_const_mul (w t)).aemeasurable).indepFun_finsetSum_of_notMem
      (fun t => (measurable_const_mul (w t)).comp (measurable_pi_apply t)) ha
    have hX : HasLaw (fun x : Fin T → ℝ => w a * x a) (gaussianReal 0 ((w a ^ 2).toNNReal * V))
        (Measure.pi fun _ : Fin T => gaussianReal 0 V) :=
      ⟨((measurable_const_mul (w a)).comp (measurable_pi_apply a)).aemeasurable, law_term w V a⟩
    have hY : HasLaw (fun x : Fin T → ℝ => ∑ t ∈ S, w t * x t) (gaussianReal 0 ((∑ t ∈ S, w t ^ 2).toNNReal * V))
        (Measure.pi fun _ : Fin T => gaussianReal 0 V) :=
      ⟨(Finset.measurable_sum _ fun t _ => (measurable_const_mul (w t)).comp (measurable_pi_apply t)).aemeasurable,
        ih⟩
    have := gaussianReal_add_gaussianReal_of_indepFun (by simpa [Finset.sum_fn] using hind.symm) hX hY
    rw [add_zero] at this
    simp only [Finset.sum_insert ha]
    rw [Real.toNNReal_add (sq_nonneg _) (Finset.sum_nonneg fun t _ => sq_nonneg _), add_mul]
    exact this

/-- The filter over all T taps. -/
lemma filter_law (w : Fin T → ℝ) (V : NNReal) :
    (Measure.pi fun _ : Fin T => gaussianReal 0 V).map (fun x => ∑ t, w t * x t)
      = gaussianReal 0 ((∑ t, w t ^ 2).toNNReal * V) :=
  filter_law_finset w V Finset.univ

variable {m n : ℕ}

/-- The filter, entrywise, on a matrix of independent N(0, V) histories. -/
lemma matrix_filter_law (w : Fin T → ℝ) (V : NNReal) :
    (Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => Measure.pi fun _ : Fin T => gaussianReal 0 V).map
        (fun z a b => ∑ t, w t * z a b t)
      = Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => gaussianReal 0 ((∑ t, w t ^ 2).toNNReal * V) := by
  have hin : (Measure.pi fun _ : Fin n => Measure.pi fun _ : Fin T => gaussianReal 0 V).map
        (fun y b => ∑ t, w t * y b t)
      = Measure.pi fun _ : Fin n => gaussianReal 0 ((∑ t, w t ^ 2).toNNReal * V) := by
    rw [Measure.pi_map_pi (f := fun _ (x : Fin T → ℝ) => ∑ t, w t * x t)
      fun _ => (Finset.measurable_sum _ fun t _ =>
        (measurable_const_mul (w t)).comp (measurable_pi_apply t)).aemeasurable]
    simp only [filter_law]
  rw [Measure.pi_map_pi (f := fun _ (y : Fin n → Fin T → ℝ) b => ∑ t, w t * y b t)
    fun _ => (measurable_pi_iff.2 fun b => Finset.measurable_sum _ fun t _ =>
      (measurable_const_mul (w t)).comp ((measurable_pi_apply t).comp (measurable_pi_apply b))).aemeasurable]
  simp only [hin]

/-- Scaling every entry by c scales the variance by c². -/
lemma matrix_scale_law (c : ℝ) (V : NNReal) :
    (Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => gaussianReal 0 V).map (fun g a b => c * g a b)
      = Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => gaussianReal 0 ((c ^ 2).toNNReal * V) := by
  have hin : (Measure.pi fun _ : Fin n => gaussianReal 0 V).map (fun y b => c * y b)
      = Measure.pi fun _ : Fin n => gaussianReal 0 ((c ^ 2).toNNReal * V) := by
    rw [Measure.pi_map_pi (f := fun _ (x : ℝ) => c * x) fun _ => (measurable_const_mul c).aemeasurable]
    simp only [gaussianReal_map_const_mul, mul_zero, mk_sq]
  rw [Measure.pi_map_pi (f := fun _ (y : Fin n → ℝ) b => c * y b)
    fun _ => (measurable_pi_iff.2 fun b => (measurable_const_mul c).comp (measurable_pi_apply b)).aemeasurable]
  simp only [hin]

end TensorEngine.PostFilter
