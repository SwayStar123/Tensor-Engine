/- The tie decider's protocol (`Core/Api.lean` dispatches `ties` here; `Core/Ties.lean` decides).

   `ties <n> <on>… <n> <input>… <n> <loss>… <n> (<out> <n> <in>… <eq> <param> <drawn>)…` answers `true` (the axis
   is an exact tie) or `false`: the on-axis tensor ids, the graph inputs, the loss boundaries, then each op; tensor
   ids are decimal, flags `0` / `1`. -/
import TensorEngine.Core.Ties
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.TiesApi

open TensorEngine.Core.Protocol TensorEngine.Core.Ties

def op : Parser Op := do
  let out ← nat
  let ins ← ids
  let equivariant ← flag
  let param ← flag
  let drawn ← flag
  pure { out, ins, equivariant, param, drawn }

def run : Parser String := do
  let name ← token
  if name != "ties" then throw s!"unknown op '{name}'"
  let on ← ids
  let inputs ← ids
  let losses ← ids
  let ops ← repeatP op (← nat)
  if !(← get).isEmpty then throw "trailing input"
  pure (toString (tie ops on.contains inputs losses))

end TensorEngine.Core.TiesApi
