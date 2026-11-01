/- Measurability of the executed causal softmax row and its backward in measurable scores. -/
import Mathlib.MeasureTheory.Function.SpecialFunctions.Basic
import TensorEngine.Ops.Attention
import TensorEngine.OpsReal

namespace TensorEngine

open Ops

theorem measurable_causalSoftmaxRow {α : Type*} [MeasurableSpace α] {T : ℕ} (t : Fin T) {s : α → Fin T → ℝ}
    (hs : ∀ j, Measurable fun a => s a j) (l : Fin T) : Measurable fun a => causalSoftmaxRow t (s a) l := by
  simp only [causalSoftmaxRow_eq]
  split_ifs
  · refine (Real.measurable_exp.comp (hs l)).div (Finset.measurable_sum _ fun j _ => ?_)
    split_ifs
    · exact Real.measurable_exp.comp (hs j)
    · exact measurable_const
  · exact measurable_const

theorem measurable_causalSoftmaxBackRow {α : Type*} [MeasurableSpace α] {T : ℕ} (t : Fin T)
    {s w : α → Fin T → ℝ} (hs : ∀ j, Measurable fun a => s a j) (hw : ∀ j, Measurable fun a => w a j)
    (l : Fin T) : Measurable fun a => causalSoftmaxBackRow t (s a) (w a) l := by
  simp only [causalSoftmaxBackRow, sumFin_eq_sum]
  exact (measurable_causalSoftmaxRow t hs l).mul ((hw l).sub
    (Finset.measurable_sum _ fun j _ => (hw j).mul (measurable_causalSoftmaxRow t hs j)))

end TensorEngine
