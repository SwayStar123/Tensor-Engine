import TensorEngine.Proofs.BorelFeedback.Program
import TensorEngine.Proofs.Programs.ClipMom.Seed

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- A normalized Gaussian matrix applied to the constant-one vector. -/
def gaussianColumn {M n : ℕ} (w : Fin M) (W : Idx M n → ℝ) (i : Fin n) : ℝ :=
  (1/Real.sqrt n) * ∑ j, W (w,i,j)

lemma measurable_gaussianColumn {M n : ℕ} (w : Fin M) :
    Measurable (gaussianColumn (n := n) w) :=
  measurable_pi_iff.2 fun i => (Finset.measurable_sum _ fun j _ =>
    measurable_pi_apply (w,i,j)).const_mul _

/-- The entries in a normalized constant-input Gaussian column are iid standard normals. -/
lemma gaussianColumn_law {M n : ℕ} (w : Fin M) (hn : 0 < n) :
    (matsLaw M n).map (gaussianColumn w) = stdPi n := by
  let v : Fin n → ℝ := fun _ => (Real.sqrt n)⁻¹
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  have hv : ∑ j, v j ^ 2 = 1 := by
    simp only [v, inv_pow, Real.sq_sqrt hn'.le, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    exact mul_inv_cancel₀ hn'.ne'
  have h₁ : Measurable (rowMap w v) := (LinearMap.continuous_of_finiteDimensional _).measurable
  have h₂ : Measurable (restMap w v) := (LinearMap.continuous_of_finiteDimensional _).measurable
  haveI := (Measure.isProbabilityMeasure_map_iff h₂.aemeasurable).2
    (inferInstance : IsProbabilityMeasure (matsLaw M n))
  have he : gaussianColumn (n := n) w = rowMap w v := by
    funext W i
    simpa [gaussianColumn, rowMap, v, one_div, Finset.mul_sum, mul_comm]
  rw [he]
  have h := congrArg (Measure.map Prod.fst) (rank_one w v hv)
  rw [Measure.map_map measurable_fst (h₁.prodMk h₂), Measure.map_fst_prod, measure_univ, one_smul] at h
  exact h

lemma gaussianColumn_coordinate_law {M n : ℕ} (w : Fin M) (i : Fin n) :
    (matsLaw M n).map (fun W => gaussianColumn w W i) = gaussianReal 0 1 := by
  have hEval : Measurable (fun u : Row n => u i) := measurable_pi_apply i
  change (matsLaw M n).map ((fun u : Row n => u i) ∘ gaussianColumn w) = _
  rw [← Measure.map_map hEval (measurable_gaussianColumn w), gaussianColumn_law w i.isLt.pos]
  exact (measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) i).map_eq

end TensorEngine.BorelFeedback
