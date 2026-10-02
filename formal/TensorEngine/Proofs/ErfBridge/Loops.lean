/- The `for` loops of `taylorLoop` / `cfLoop` as the left folds `taylorSt` / `cfSt` (`Alg.lean`): `Id.run` of a
   `for` over a `Std.Legacy.Range` is the fold over `List.range'`. -/
import TensorEngine.Proofs.ErfBridge.Alg

set_option linter.unusedSectionVars false

namespace TensorEngine.ErfBridge

open TensorEngine.Ops

variable {α : Type} [Scalar α] [Add α] [Sub α] [Mul α] [Div α] [Neg α] [One α]

theorem taylorLoop_eq (t : α) : taylorLoop t = (taylorSt t 39).2 := by
  unfold taylorLoop taylorSt
  simp [Std.Legacy.Range.forIn_eq_forIn_range', List.forIn_pure_yield_eq_foldl]
  try rfl

theorem cfLoop_eq (t : α) : cfLoop t = cfSt t 300 300 := by
  unfold cfLoop cfSt cfFrom
  simp [Std.Legacy.Range.forIn_eq_forIn_range', List.forIn_pure_yield_eq_foldl, List.range_eq_range']
  try rfl

end TensorEngine.ErfBridge
