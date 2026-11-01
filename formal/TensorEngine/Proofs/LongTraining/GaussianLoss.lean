/- The loss used by the Gaussian training and obstruction theorems is globally
   one-strongly convex, and the executed `dl` is exactly its derivative. -/
import Mathlib.Analysis.Convex.Strong
import TensorEngine.Proofs.LongTraining.GaussianLongTraining

noncomputable section
namespace TensorEngine.LongTraining

def gaussianSquaredLoss (y f : ℝ) : ℝ := (f - y) ^ 2 / 2

theorem gaussianSquaredLoss_hasDerivAt (y f : ℝ) :
    HasDerivAt (gaussianSquaredLoss y) (f - y) f := by
  have h := (((hasDerivAt_id f).sub_const y).pow 2).div_const 2
  convert h using 1 <;> norm_num [gaussianSquaredLoss] <;> rfl

theorem gaussianSquaredLoss_strongConvex (y : ℝ) :
    StrongConvexOn Set.univ 1 (gaussianSquaredLoss y) := by
  refine ⟨convex_univ, ?_⟩
  intro x hx z hz a b ha hb hab
  have hb' : b = 1 - a := by linarith
  simp only [gaussianSquaredLoss, smul_eq_mul, Real.norm_eq_abs, sq_abs, hb']
  exact le_of_eq (by ring)

#print axioms gaussianSquaredLoss_hasDerivAt
#print axioms gaussianSquaredLoss_strongConvex

end TensorEngine.LongTraining
