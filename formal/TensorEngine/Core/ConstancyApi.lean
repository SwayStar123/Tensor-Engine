/- The constancy request (`Core/Api.lean` dispatches `constancy` here; `Core/Constancy.lean` and
   `Core/ConstancyCut.lean` decide).

   One line per node, in order: `<kind> <args…> <lo> <hi>`, the declared range last; an end is `_` (unbounded) or a
   rational `<num> <den>`. Kinds: `atom`, `const <q>`, `scale <q> <n> <power>… <i>`, `add <i> <j>`, `sub <i> <j>`,
   `mul <i> <j>`, `neg <i>`, `exp <i>`, `act <nonneg> <n> (<lo> <loIn> <hi> <hiIn> <value>)… <i>`. The reply is a
   line per node: `<constant> <lo> <hi>`, its hull's ends (`_` unbounded, `!` for both where it has no entry).
   A line `cut` ends the nodes; then a line per graph op, `op <out> <param> <stream> <n> <in>…` (`<param>` 1 where it
   uses a parameter, `<stream>` the stream start its output updates or `_`), and last `loss <n> <id>…`, ids naming
   nodes. The reply's last line is `cut <id>…`, the parameter uses `cutUses` reports. -/
import TensorEngine.Core.ConstancyCut
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.ConstancyApi

open TensorEngine.Core.Protocol TensorEngine.Core.Constancy

def bound : Parser (Option Rat) := do
  match ← get with
  | "_" :: ts => set ts; pure none
  | _ => some <$> rat

def flat : Parser Flat := do
  let lo ← bound
  let loIn ← flag
  let hi ← bound
  let hiIn ← flag
  pure ⟨lo, loIn, hi, hiIn, ← rat⟩

def kind : Parser Kind := do
  match ← token with
  | "atom" => pure .atom
  | "const" => pure (.const (← rat))
  | "scale" =>
    let q ← rat
    let ps ← repeatP token (← nat)
    pure (.scale q ps (← nat))
  | "add" => pure (.add (← nat) (← nat))
  | "sub" => pure (.sub (← nat) (← nat))
  | "mul" => pure (.mul (← nat) (← nat))
  | "neg" => pure (.neg (← nat))
  | "exp" => pure (.exp (← nat))
  | "act" =>
    let nonneg ← flag
    let flats ← repeatP flat (← nat)
    pure (.act nonneg flats (← nat))
  | t => throw s!"unknown node kind '{t}'"

def done : Parser Unit := do if !(← get).isEmpty then throw "trailing tokens"

def node : Parser Node := do
  let k ← kind
  let lo ← bound
  let hi ← bound
  done
  pure ⟨k, ⟨lo, hi⟩⟩

def showEnd : Option Rat → String
  | some q => toString q
  | none => "_"

def showInfo (I : Info) : String :=
  let c := if I.constant then "1" else "0"
  match I.hull with
  | some a => s!"{c} {showEnd a.lo} {showEnd a.hi}"
  | none => s!"{c} ! !"

def op : Parser Cut.Op := do
  if (← token) != "op" then throw "expected an op line"
  let out ← nat
  let param ← flag
  let update ← match ← get with
    | "_" :: ts => do set ts; pure none
    | _ => some <$> nat
  let ins ← ids
  done
  pure ⟨out, ins, param, update⟩

def loss : Parser (List Nat) := do
  if (← token) != "loss" then throw "expected the loss line"
  let rs ← ids
  done
  pure rs

def answer (lines : List String) : Except String String := do
  let lines := lines.filter (!·.isEmpty)
  let (nodeLines, rest) := lines.span (· != "cut")
  let ns ← nodeLines.mapM fun line => node.run' (tokens line)
  let "cut" :: body := rest | throw "no cut section"
  let some lossLine := body.getLast? | throw "no loss line"
  let ops ← body.dropLast.mapM fun line => op.run' (tokens line)
  let rs ← loss.run' (tokens lossLine)
  if !(rs ++ ops.flatMap fun o => o.out :: o.ins ++ o.update.toList).all (· < ns.length) then
    throw "an id names no node"
  let some cut := Cut.cutUses ns ops rs | throw "an argument names no earlier node"
  pure ("\n".intercalate ((analyse ns).map showInfo ++ [" ".intercalate ("cut" :: cut.map toString)]))

end TensorEngine.Core.ConstancyApi
