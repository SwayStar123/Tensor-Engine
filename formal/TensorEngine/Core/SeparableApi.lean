/- The separability decider's protocol (`Core/Api.lean` dispatches `separable` here; `Core/Separable.lean` decides).

   `separable <start> <n> (<out> <n> (<in> <own>)…)…` answers `true` (no op downstream of the start reads a reached
   input off its own token) or `false`: the start's tensor id, then each op; tensor ids are decimal, flags `0` / `1`. -/
import TensorEngine.Core.Protocol
import TensorEngine.Core.Separable

namespace TensorEngine.Core.SeparableApi

open TensorEngine.Core.Protocol TensorEngine.Core.Separable

def op : Parser Op := do
  let out ← nat
  let ins ← repeatP (do
    let t ← nat
    pure (t, ← flag)) (← nat)
  pure { out, ins }

def run : Parser String := do
  let name ← token
  if name != "separable" then throw s!"unknown op '{name}'"
  let start ← nat
  let ops ← repeatP op (← nat)
  if !(← get).isEmpty then throw "trailing input"
  pure (toString (separable ops start))

/-- `separable.all <tensor count> <op count> <ops...>` returns one
    flag per tensor id, then one immediate-input flag per op. -/
def runAll : Parser String := do
  let size ← nat
  let ops ← repeatP op (← nat)
  if !(← get).isEmpty then throw "trailing input"
  let ok := batch size ops
  return " ".intercalate ((ok.toList ++ ops.map ownInputs).map toString)

end TensorEngine.Core.SeparableApi
