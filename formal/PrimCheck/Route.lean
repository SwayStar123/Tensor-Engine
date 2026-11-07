/- `primcheck_route`: evaluates top-k routing on Float. Protocol: `PrimCheck/Parse.lean`.
   route N D k normalize hasBias scale scores[N] values[N*D] bias[N]? -> output[D]
-/
import PrimCheck.Parse
import TensorEngine.Ops.Route

open TensorEngine.Ops PrimCheck

def run : String → Parser (List Float)
  | "route" => do
    let n ← nat
    let d ← nat
    let k ← nat
    let normalize ← nat
    let hasBias ← nat
    let scale ← float
    let scores ← vector n
    let values ← matrix n d
    let bias ← if hasBias = 0 then pure none else some <$> vector n
    pure (PrimCheck.values (route scores values k (normalize != 0) scale bias))
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
