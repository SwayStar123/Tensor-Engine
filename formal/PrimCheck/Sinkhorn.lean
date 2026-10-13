/- Protocol: `sinkhorn n iters eps logits[n*n] -> projection[n*n]`. -/
import PrimCheck.Parse
import TensorEngine.Ops.Sinkhorn

open TensorEngine.Ops PrimCheck

def run : String → Parser (List Float)
  | "sinkhorn" => do
    let n ← nat
    let iters ← nat
    let eps ← float
    let logits ← matrix n n
    pure (flatten (sinkhorn iters eps logits))
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
