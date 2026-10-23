/- The part of `Proofs/TrainedDeep/Model.lean` with the results about the rule model's records and helpers. -/
import TensorEngine.Rules.PreNormStack

namespace TensorEngine.Rules.PreNorm

open Exp

/-- The residual from the stack, isolated so the forward reading is identical in both policy checks. -/
def propResidual : OpInfo :=
  { kind := "residual", depth := some (depth 1), outputName := "res" }

end TensorEngine.Rules.PreNorm
