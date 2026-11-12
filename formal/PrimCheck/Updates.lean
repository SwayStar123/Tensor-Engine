/- `primcheck_updates`: evaluates area Updates's executable ops (`TensorEngine/Ops/Updates.lean`) on Float, for
   `tests/test_lean_differential_updates.py`. Protocol: `PrimCheck/Parse.lean`. Ops (one case per line):
     orthogonalise  m n steps eps g[m*n]   -> x[m*n]   (`torch_optim.orthogonalise(g, steps, eps)`)
     orthogonalise_fn m n steps eps g[m*n] -> x[m*n]   (direct function wrapper, for small cases)
     nsConsts                              -> [a, b, c] (the quintic's coefficients as Float)
     adam K b1 b2 eps g[K]                 -> u[K]      (updates 1..K of `calculus.Elementwise().execute`)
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
  | "orthogonalise_fn" => do
    let m ← nat; let n ← nat; let steps ← nat; let eps ← float
    let g ← matrix m n
    pure (flatten (orthogonalise steps eps g))
  | "adam" => do
    let k ← nat; let b1 ← float; let b2 ← float; let eps ← float
    let gs ← vector k
    let g (t : Nat) : Float := if h : 1 ≤ t ∧ t - 1 < k then gs ⟨t - 1, h.2⟩ else 0     -- 1-based
    pure ((List.range k).map fun i => adamUpdate b1 b2 eps g (i + 1))
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
