/- `primcheck_recurrence`: evaluates the sequence-mixing ops on Float, for `tests/test_lean_differential_recurrence.py`:
   the delta-rule scan for one batch element and one head,

   deltaRule T dk dv decayMode(0 none, 1 head, 2 channel) hasBeta erase
     q[T*dk] k[T*dk] v[T*dv] [decay] [beta[T]] -> out[T*dv]

   and the short causal convolution (`TensorEngine/Ops/ShortConv.lean`), one sequence:

   shortConv T C K x[T*C] w[C*K] -> out[T*C]
-/
import PrimCheck.Parse
import TensorEngine.Ops.Recurrence
import TensorEngine.Ops.ShortConv

open TensorEngine.Ops PrimCheck

def run : String → Parser (List Float)
  | "deltaRule" => do
    let t ← nat
    let dk ← nat
    let dv ← nat
    let decayMode ← nat
    let hasBeta ← nat
    let erase ← nat
    let q ← matrix t dk
    let k ← matrix t dk
    let v ← matrix t dv
    let decay ← if decayMode == 0 then
      pure (fun _ _ => 1)
    else if decayMode == 1 then
      let a ← vector t
      pure (fun p _ => a p)
    else if decayMode == 2 then matrix t dk
    else throw s!"deltaRule: invalid decay mode {decayMode}"
    let beta ← if hasBeta == 1 then vector t else pure (fun _ => 1)
    if erase > 1 then throw s!"deltaRule: invalid erase flag {erase}"
    pure (flatten (deltaRuleScan (erase == 1) q k v decay beta))
  | "shortConv" => do
    let t ← nat; let c ← nat; let k ← nat
    let x ← matrix t c; let w ← matrix c k
    pure (flatten (shortConv x w))
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
