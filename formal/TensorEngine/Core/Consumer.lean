/- A strict lower witness beating the other consumers' upper envelopes, on
   every axis in the support of each comparison. The proposer is untrusted. -/
import TensorEngine.Core.ScaleCodec

namespace TensorEngine.Core.Consumer

open TensorEngine.Rules

def gap (m h : Exp) : Bool :=
  let axes := m.axes ++ h.axes
  !axes.isEmpty && axes.all (fun a => decide (m.get a < h.get a))

def dominates (lower : Scale) (others : List Scale) : Bool :=
  lower.wf && others.all fun upper =>
    upper.wf && lower.any fun floor =>
      upper.all fun group => group.any fun m => floor.all (gap m)

def run : Protocol.Parser String := do
  let lower ← ScaleCodec.scale
  let others ← (List.range (← Protocol.nat)).mapM fun _ => ScaleCodec.scale
  if !(← get).isEmpty then throw "trailing input"
  return toString (dominates lower others)

end TensorEngine.Core.Consumer
