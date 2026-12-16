/- The operand-invariance decider's protocol (`Core/Api.lean` dispatches `invariance` here; `Core/Invariance.lean`
   decides).

   `invariance <inputs> <param> <n> (<feature> <key> <unit>)… <n> <node>… <root>` answers, per slot (the inputs, then
   the parameter), five readings (`Invariance.read`), one per kind (any change, a shift the same at every position, one
   value per position, a shift constant along the keys, a per-position factor), slots separated by `;`. A node is
   `in <i> <labels>`, `param|zero|const|leaf <labels>`, `co <fn> <labels> <args>`, `ein <labels> <args>`,
   `pass <labels> <arg>`, `red <how> <labels> <over> <arg>`, `sel <labels> <along> <one> <arg>`,
   `move <labels> <keep|cat|map> [<fill> <zero fill>] <args> <acts>` or `rec <labels> <args>`; lists are `<n> <id>…`,
   ids decimal, flags `0` / `1`. -/
import TensorEngine.Core.Invariance
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.InvarianceApi

open TensorEngine.Core.Protocol TensorEngine.Core.Invariance

def label : Parser Label := do
  pure { feature := ← flag, key := ← flag, unit := ← flag }

def ix : Parser Ix := do
  match ← token with
  | "keep" => pure .keep
  | "cat" => pure .cat
  | "map" => pure (.map (← flag) (← flag))
  | t => throw s!"unknown index map '{t}'"

def node : Parser Node := do
  match ← token with
  | "in" => pure (.input (← nat) (← ids))
  | "param" => pure (.param (← ids))
  | "zero" => pure (.zero (← ids))
  | "const" => pure (.const (← ids))
  | "leaf" => pure (.leaf (← ids))
  | "co" => pure (.co (← token) (← ids) (← ids))
  | "ein" => pure (.ein (← ids) (← ids))
  | "pass" => pure (.pass (← ids) (← nat))
  | "red" => pure (.red (← token) (← ids) (← ids) (← nat))
  | "sel" => pure (.sel (← ids) (← nat) (← flag) (← nat))
  | "move" => pure (.move (← ids) (← ix) (← ids) (← ids))
  | "rec" => pure (.recur (← ids) (← ids))
  | t => throw s!"unknown node '{t}'"

def run : Parser String := do
  let name ← token
  if name != "invariance" then throw s!"unknown op '{name}'"
  let inputs ← nat
  let param ← flag
  let labels ← repeatP label (← nat)
  let nodes ← repeatP node (← nat)
  let root ← nat
  if !(← get).isEmpty then throw "trailing input"
  if root ≥ nodes.length then throw "no root node"
  let t : Term := { labels := labels.toArray, nodes := nodes.toArray }
  pure (" ; ".intercalate ((decide t root inputs param).map (" ".intercalate ·)))

end TensorEngine.Core.InvarianceApi
