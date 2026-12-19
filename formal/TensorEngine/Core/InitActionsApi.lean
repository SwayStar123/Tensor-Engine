import TensorEngine.Core.InitActions
import TensorEngine.Core.ScalarApi

namespace TensorEngine.Core.InitActions
open Scalar Protocol
open Interval (Parity)

def parity : Parser Parity := do
  match ← token with
  | "z" => pure .zero
  | "o" => pure .odd
  | "e" => pure .even
  | "m" => pure .unknown
  | _ => throw "invalid flip"

def code : Parity → String
  | .zero => "z"
  | .odd => "o"
  | .even => "e"
  | .unknown => "m"

def render (s : Site) : String :=
  s!"{s.index} " ++ " ".intercalate (s.axes.map toString)

def describe (u : Update) : String :=
  let f := u.feed
  s!"{f.index} {f.port} {ScalarApi.bit f.transposed} {ScalarApi.bit u.opposite} {ScalarApi.bit u.zdot}"

/-- Scalar wire, plus growth and stored side observations. Repeated port
    indices are intentional. The last row is NOT a distinguished source. -/
def run : Parser String := do
  let arity ← nat
  let count ← nat
  let ns ← repeatP (Node.mk <$> ScalarApi.instruction <*> ids) (← nat)
  let ls ← repeatP ids ns.length
  let growing ← repeatP flag count
  let sides ← repeatP (Prod.mk <$> ids <*> ids) ns.length
  let l : Layout := ⟨ls.toArray, growing.toArray, (sides.map Prod.fst).toArray, (sides.map Prod.snd).toArray⟩
  let matrix ← flag
  let zero ← flag
  let inputGrows ← flag
  let outputGrows ← flag
  let h ← History.mk <$> flag <*> flag
  let rows ← repeatP (repeatP parity (arity + 1)) (← nat)
  if !(← getThe (List String)).isEmpty then throw "trailing init actions"
  let use := update l ns h (inputGrows && outputGrows)
  if matrix && !zero && use.isNone then return "?"
  let feed := if matrix && !zero then (use.map describe).getD "?" else "-"
  let sums := sites l ns
  let wide := sums.any fun s => !s.axes.isEmpty
  let reuse := use.any (·.opposite)
  let signs := String.join (rows.map fun row =>
    let p := action row.toArray ns
    code p ++ code (expose wide reuse (row.getLast? == some .odd) p))
  return "|".intercalate (signs :: feed :: sums.map render)

/-- Standalone test boundary until Queries imports run. -/
@[export te_init_actions]
def answer (s : String) : String :=
  match run.run (tokens s) with
  | .ok (reply, _) => "ok " ++ reply
  | .error e => "error " ++ e

end TensorEngine.Core.InitActions
