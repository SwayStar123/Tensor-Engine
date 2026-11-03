import Mathlib.MeasureTheory.Measure.OpenPos
import TensorEngine.Proofs.CLT.NetworkMlp

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

/-- A continuous nonconstant test has positive variance under every Gaussian with positive variance. -/
theorem gaussian_variance_pos {f : ℝ → ℝ} (hc : Continuous f) {m : ℝ} {v : NNReal}
    (hv : 0 < v) (h2 : MemLp f 2 (gaussianReal m v))
    (hne : ∃ x y, f x ≠ f y) : 0 < Var[f; gaussianReal m v] := by
  let : (gaussianReal m v).IsOpenPosMeasure :=
    ⟨fun U hU hU0 hzero =>
      (hU.measure_ne_zero volume hU0) (gaussianReal_absolutelyContinuous' m hv.ne' hzero)⟩
  have hnonzero : Var[f; gaussianReal m v] ≠ 0 := by
    intro hz
    have heq := MeasureTheory.Measure.eq_of_ae_eq
      (ae_eq_integral_of_variance_eq_zero h2 hz) hc continuous_const
    obtain ⟨x, y, hxy⟩ := hne
    exact hxy ((congrFun heq x).trans (congrFun heq y).symm)
  exact lt_of_le_of_ne (variance_nonneg f (gaussianReal m v)) hnonzero.symm

lemma shiftedTanh_sq_nonconstant : shiftedTanh 1 ^ 2 ≠ shiftedTanh 0 ^ 2 := by
  intro h
  have h1 := shiftedTanh_lower 1
  have h0 := shiftedTanh_lower 0
  apply shiftedTanh_nonconstant
  nlinarith

lemma shiftedTanh_sq_memLp (m : ℝ) (v : NNReal) :
    MemLp (fun x => shiftedTanh x ^ 2) 2 (gaussianReal m v) := by
  refine MemLp.of_bound ((shiftedTanh_lip.continuous.pow 2).measurable.aestronglyMeasurable)
    9 (Eventually.of_forall fun x => ?_)
  have hlo := shiftedTanh_lower x
  have hhi : shiftedTanh x ≤ 3 := by
    have h := (abs_lt.mp (Real.abs_tanh_lt_one x)).2
    unfold shiftedTanh
    linarith
  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
  nlinarith

/-- The nonlinear input-feature energy has a strictly positive CLT variance. -/
theorem shiftedTanh_sq_variance_pos (v : NNReal) (hv : 0 < v) :
    0 < Var[fun x => shiftedTanh x ^ 2; gaussianReal 0 v] :=
  gaussian_variance_pos (shiftedTanh_lip.continuous.pow 2) hv (shiftedTanh_sq_memLp 0 v)
    ⟨1, 0, shiftedTanh_sq_nonconstant⟩

#print axioms gaussian_variance_pos
#print axioms shiftedTanh_sq_variance_pos

end TensorEngine.CLT
