/- `primcheck_updates`: evaluates area Updates's executable ops (`TensorEngine/Ops/Updates.lean`) on Float, for
   `tests/test_lean_differential_updates.py`. Protocol: `PrimCheck/Parse.lean`. Ops (one case per line):
     orthogonalise  m n steps eps g[m*n]   -> x[m*n]   (`torch_optim.orthogonalise(g, steps, eps)`)
     nsConsts                              -> [a, b, c] (the quintic's coefficients as Float)
-/
import PrimCheck.Parse
import TensorEngine.Ops.Updates

open TensorEngine.Ops PrimCheck

def run : String → Parser (List Float)
  | "orthogonalise" => do
    let m ← nat; let n ← nat; let steps ← nat; let eps ← float
    let g ← matrix m n
    let x := orthogonaliseStored steps eps g      -- = orthogonalise, computed once (Stored)
    pure (flatten x.get)
  | "nsConsts" => pure [nsA, nsB, nsC]
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
