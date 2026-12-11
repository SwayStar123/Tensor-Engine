/- The scale ops' protocol (`Core/Api.lean` dispatches `le`, `witness`, `max`, `min` and `add` here; `Core/Scale.lean`
   decides and computes; scales are encoded by `Core/ScaleCodec.lean`). `le f g` answers `true` / `false`; `witness f g`
   answers `none` or a ray (one monomial's encoding); `max f g`, `min f g` and `add f g` answer a scale. -/
import TensorEngine.Core.ScaleCodec

namespace TensorEngine.Core.ScaleApi

open TensorEngine.Rules TensorEngine.Core.Protocol TensorEngine.Core.ScaleCodec

def run : Parser String := do
  let op ← token
  let f ← scale
  let g ← scale
  let answer ← match op with
    | "le" => StateT.lift ((Scale.le f g).map toString)
    | "witness" => StateT.lift ((Scale.violation f g).map fun w => w.elim "none" showMono)
    | "max" => if f.wf && g.wf then pure (showScale (Scale.max f g)) else throw "a malformed scale"
    | "min" => if f.wf && g.wf then pure (showScale (Scale.min f g)) else throw "a malformed scale"
    | "add" => if f.wf && g.wf then pure (showScale (Scale.add f g)) else throw "a malformed scale"
    | _ => throw s!"unknown op '{op}'"
  if !(← get).isEmpty then throw "trailing input"
  pure answer

end TensorEngine.Core.ScaleApi
