/- The argmin predicate used by the learning-rate transfer statements. -/
import Mathlib.Data.Real.Basic

open Set

namespace TensorEngine.LearningRateTransfer

/-- `x` minimises `f` on the closed learning-rate interval `[a,b]`. -/
def IsArgminOn (f : ℝ → ℝ) (a b x : ℝ) : Prop :=
  x ∈ Icc a b ∧ ∀ y ∈ Icc a b, f x ≤ f y

end TensorEngine.LearningRateTransfer
