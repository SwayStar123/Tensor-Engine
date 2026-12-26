/- The constancy request (`Core/Api.lean` dispatches `constancy` here; `Core/Constancy.lean` decides).

   One line per node, in order: `<kind> <args…> <lo> <hi>`, the declared range last; an end is `_` (unbounded) or a
   rational `<num> <den>`. Kinds: `atom`, `const <q>`, `scale <q> <n> <power>… <i>`, `add <i> <j>`, `sub <i> <j>`,
   `mul <i> <j>`, `neg <i>`, `exp <i>`, `act <nonneg> <n> (<lo> <loIn> <hi> <hiIn> <value>)… <i>`. The reply is a
   line per node: `<constant> <lo> <hi>`, its hull's ends (`_` unbounded, `!` for both where it has no entry). -/
import TensorEngine.Core.Constancy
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

def node : Parser Node := do
  let k ← kind
  let lo ← bound
  let hi ← bound
  if !(← get).isEmpty then throw "trailing tokens"
  pure ⟨k, ⟨lo, hi⟩⟩

def showEnd : Option Rat → String
  | some q => toString q
  | none => "_"

def showInfo (I : Info) : String :=
  let c := if I.constant then "1" else "0"
  match I.hull with
  | some a => s!"{c} {showEnd a.lo} {showEnd a.hi}"
  | none => s!"{c} ! !"

def answer (lines : List String) : Except String String := do
  let ns ← (lines.filter (!·.isEmpty)).mapM fun line => node.run' (tokens line)
  if !wellFormed ns then throw "an argument names no earlier node"
  pure ("\n".intercalate ((analyse ns).map showInfo))

end TensorEngine.Core.ConstancyApi
