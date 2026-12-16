/- The naturality decider's protocol (`Core/Api.lean` dispatches `natural` here; `Core/Natural.lean` decides).

   `natural <n> <node>… <n> (<label> <flag>)…` answers `true` or `false`: the term's nodes, then the output's axes.
   A node is `in <n> (<label> <flag>)…`, `param <n> (<label> <0|1|_>)…`, `table <n> (<label> <constant>)…`,
   `ein|co|stop|fold|slot <labels>`, `red <labels> <over> <grouped> <first>`, `sel <labels> <along>`,
   `move <labels> <bc|drop|aff|mod|gat|cat|radix> <acts>` or `rec <labels> <position>`; labels are `<n> <id>…`, ids
   decimal, flags `0` / `1`. -/
import TensorEngine.Core.Natural
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.NaturalApi

open TensorEngine.Core.Protocol TensorEngine.Core.Natural

def flagged : Parser (List (Nat × Bool)) := do
  repeatP (do pure (← nat, ← flag)) (← nat)

def stored : Parser (Option Bool) := do
  match ← token with
  | "_" => pure none
  | "0" => pure (some false)
  | "1" => pure (some true)
  | t => throw s!"bad stored flag '{t}'"

def ix : Parser Ix := do
  match ← token with
  | "bc" => pure .bc
  | "drop" => pure .drop
  | "aff" => pure .aff
  | "mod" => pure .mod
  | "gat" => pure .gat
  | "cat" => pure .cat
  | "radix" => pure .radix
  | t => throw s!"unknown index map '{t}'"

def node : Parser Node := do
  match ← token with
  | "in" => pure (.input (← flagged))
  | "param" => pure (.param (← repeatP (do pure (← nat, ← stored)) (← nat)))
  | "table" => pure (.table (← flagged))
  | "ein" => pure (.ein (← ids))
  | "co" => pure (.co (← ids))
  | "stop" => pure (.stop (← ids))
  | "fold" => pure (.fold (← ids))
  | "slot" => pure (.slot (← ids))
  | "red" => pure (.red (← ids) (← ids) (← flag) (← flag))
  | "sel" => pure (.sel (← ids) (← nat))
  | "move" => pure (.move (← ids) (← ix) (← ids))
  | "rec" => pure (.recur (← ids) (← nat))
  | t => throw s!"unknown node '{t}'"

def run : Parser String := do
  let name ← token
  if name != "natural" then throw s!"unknown op '{name}'"
  let nodes ← repeatP node (← nat)
  let out ← flagged
  if !(← get).isEmpty then throw "trailing input"
  pure (toString (natural nodes out))

end TensorEngine.Core.NaturalApi
