/- `primcheck_recurrence`: evaluates the delta-rule scan for one batch element and one head.

   deltaRule T dk dv decayMode(0 none, 1 head, 2 channel) hasBeta erase
     q[T*dk] k[T*dk] v[T*dv] [decay] [beta[T]] -> out[T*dv]
-/
import PrimCheck.Parse
import TensorEngine.Ops.Recurrence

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
  | op => throw s!"unknown op '{op}'"

def main : IO Unit := mainWith run
