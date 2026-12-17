/- The flip parity's protocol (`Core/Queries.lean` dispatches `scalar.parity` here; `Core/Flip.lean` decides).

   `scalar.parity <program> <n> <flag>… <rows> (<own> <code>…)…`: the scalar program as `scalar` reads it
   (`Core/ScalarApi.lean`), a flag per label (`Flip.spread`), then per source key its own-values flag and a parity
   code per input and one for the parameter (0 zero, 1 odd, 2 even, 3 mixed; 4 free: `Flip.choose`). Answers one
   code per key, the output's. -/
import TensorEngine.Core.Flip
import TensorEngine.Core.ScalarApi

namespace TensorEngine.Core.FlipApi

open Protocol Flip

def par : Parser Par := do
  match ← nat with
  | 0 => pure .zero
  | 1 => pure .odd
  | 2 => pure .even
  | 3 => pure .mixed
  | k => throw s!"unknown parity code {k}"

def code : Par → String
  | .zero => "0"
  | .odd => "1"
  | .even => "2"
  | .mixed => "3"

/-- A row: the inputs' parities, then the parameter's, and whether the parameter is free (code 4). -/
def row (arity : Nat) : Parser (List Par × Bool) := do
  let xs ← repeatP par arity
  if (← get).head? == some "4" then
    let _ ← token
    return (xs ++ [.mixed], true)
  return (xs ++ [← par], false)

def run : Parser String := do
  let p ← ScalarApi.program
  let flags ← boundedList nat
  let rows ← boundedList (Prod.mk <$> flag <*> row p.arity)
  if !(← get).isEmpty then throw "trailing input"
  return String.join (rows.map fun (own, xs, free) =>
    let c : Ctx := ⟨xs, own, p.labels, flags.toArray, finite p.nodes⟩
    code (if free then choose c p.arity p.nodes else outputRec c p.nodes))

end TensorEngine.Core.FlipApi
