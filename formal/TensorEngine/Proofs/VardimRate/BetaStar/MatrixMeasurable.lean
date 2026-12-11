-- owner: S-G9
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Data.Matrix.Mul
import Mathlib.MeasureTheory.Group.Arithmetic
import Mathlib.MeasureTheory.Constructions.BorelSpace.Real

open MeasureTheory Finset
open scoped Matrix

namespace TensorEngine.VardimReal.BetaStar

/-- Matrix multiplication of measurable finite arrays is measured coordinate by coordinate. -/
theorem _root_.Measurable.matrix_mul {Ω I J K : Type*} [MeasurableSpace Ω] [Fintype J]
    {f : Ω → Matrix I J ℝ} {g : Ω → Matrix J K ℝ} (hf : Measurable f) (hg : Measurable g) :
    Measurable (fun x => f x*g x) := by
  refine Measurable.of_eval_matrix _ (fun i k => ?_)
  simp only [Matrix.mul_apply]
  exact measurable_sum _ fun j _ => (hf.eval_matrix (i := i) (j := j)).mul (hg.eval_matrix (i := j) (j := k))

instance {I J : Type*} : MeasurableSub₂ (Matrix I J ℝ) where
  measurable_sub := Measurable.of_eval_matrix _ fun _ _ => measurable_fst.eval_matrix.sub measurable_snd.eval_matrix

instance {I J : Type*} : MeasurableAdd₂ (Matrix I J ℝ) where
  measurable_add := Measurable.of_eval_matrix _ fun _ _ => measurable_fst.eval_matrix.add measurable_snd.eval_matrix

end TensorEngine.VardimReal.BetaStar
