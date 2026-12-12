/- The scale ops' protocol (`Core/Api.lean` dispatches `le`, `witness`, `max` and `add` here; `Core/Scale.lean`
   decides and computes; scales are encoded by `Core/ScaleCodec.lean`). `le f g` answers `true` / `false`; `witness f g`
   answers `none` or a ray (one monomial's encoding); `max f g` and `add f g` answer a scale. -/
import TensorEngine.Core.ScaleCodec
import TensorEngine.Core.TimeUnits

namespace TensorEngine.Core.ScaleApi

open TensorEngine.Rules TensorEngine.Core.Protocol TensorEngine.Core.ScaleCodec

/-- `unit-shift <exposure mono> <scale>` answers a scale. -/
def shift : Parser String := do
  let E ← mono
  let s ← scale
  if !s.wf then throw "a malformed scale"
  if !(← get).isEmpty then throw "trailing input"
  pure (showScale (Time.unitShift E s))

def run : Parser String := do
  let op ← token
  let f ← scale
  let g ← scale
  let answer ← match op with
    | "le" => StateT.lift ((Scale.le f g).map toString)
    | "witness" => StateT.lift ((Scale.violation f g).map fun w => w.elim "none" showMono)
    | "max" => if f.wf && g.wf then pure (showScale (Scale.max f g)) else throw "a malformed scale"
    | "add" => if f.wf && g.wf then pure (showScale (Scale.add f g)) else throw "a malformed scale"
    | _ => throw s!"unknown op '{op}'"
  if !(← get).isEmpty then throw "trailing input"
  pure answer

end TensorEngine.Core.ScaleApi
