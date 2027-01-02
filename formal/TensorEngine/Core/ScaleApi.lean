/- The unit-shift op's protocol (`Core/Api.lean` dispatches `unit-shift` here; scales are encoded by
   `Core/ScaleCodec.lean`). The scale order and normal form take the flat boundary (`Core/FlatApi.lean`). -/
import TensorEngine.Core.ScaleCodec
import TensorEngine.Core.TimeUnits

namespace TensorEngine.Core.ScaleApi

open TensorEngine.Core.Protocol TensorEngine.Core.ScaleCodec

/-- `unit-shift <exposure mono> <scale>` answers a scale. -/
def shift : Parser String := do
  let E ← mono
  let s ← scale
  if !s.wf then throw "a malformed scale"
  if !(← get).isEmpty then throw "trailing input"
  pure (showScale (Time.unitShift E s))

end TensorEngine.Core.ScaleApi
