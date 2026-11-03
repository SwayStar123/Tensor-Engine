/- Protocol: `sinkhorn n iters eps logits[n*n] -> projection[n*n]`;
   `softmax Tq Tk s[Tq*Tk] -> P[Tq*Tk]` (unmasked, row by row). -/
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
  | "softmax" => do
    let tq ← nat
    let tk ← nat
    let s ← matrix tq tk
    pure (flatten fun q => softmaxRow (s q))
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
