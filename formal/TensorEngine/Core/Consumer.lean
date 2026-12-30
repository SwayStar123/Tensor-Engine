/- A strict lower witness beating the other consumers' upper envelopes, on
   every nonzero nonnegative growth ray, including coordinate faces. -/
import TensorEngine.Core.ScaleCodec

namespace TensorEngine.Core.Consumer

open TensorEngine.Rules

def gap (axes : List String) (m h : Exp) : Bool :=
  (axes ++ (m.axes ++ h.axes)).all (fun a => decide (m.get a < h.get a))

def dominates (axes : List String) (lower : Scale) (others : List Scale) : Bool :=
  lower.wf && !axes.isEmpty && others.all fun upper =>
    upper.wf && lower.any fun floor =>
      upper.all fun group => group.any fun m => floor.all (gap axes m)

def run : Protocol.Parser String := do
  let axes ← (List.range (← Protocol.nat)).mapM fun _ => ScaleCodec.name
  let lower ← ScaleCodec.scale
  let others ← (List.range (← Protocol.nat)).mapM fun _ => ScaleCodec.scale
  if !(← get).isEmpty then throw "trailing input"
  return toString (dominates axes lower others)

end TensorEngine.Core.Consumer
