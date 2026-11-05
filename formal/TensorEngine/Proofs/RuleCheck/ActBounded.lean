/- The activations whose input the generated act rule requires to be O(1). -/
import TensorEngine.Rules.Gen

namespace TensorEngine.Rules

/-- The activations whose input the generated act rule requires to be O(1) (its forward's check). -/
def actBoundedFns : List String :=
  match Gen.act.forward with
  | .seq (.ite (.strIn _ fns) _ _) _ => fns
  | _ => []

end TensorEngine.Rules
