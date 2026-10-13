/- `primcheck_hyper_residual`: evaluates hyper-residual mixing on Float. Protocol: `PrimCheck/Parse.lean`.
   hyperUpdate n d factor stream[n*d] mixing[n*n] write[n] branch[d] -> output[n*d]
-/
import PrimCheck.Parse
import TensorEngine.Ops.HyperResidual

open TensorEngine.Ops PrimCheck

def run : String → Parser (List Float)
  | "hyperUpdate" => do
    let n ← nat
    let d ← nat
    let factor ← float
    let stream ← matrix n d
    let mixing ← matrix n n
    let write ← vector n
    let branch ← vector d
    pure (flatten (hyperUpdate factor stream mixing write branch))
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
