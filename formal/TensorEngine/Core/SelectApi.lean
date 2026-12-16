/- `select <scalar program>`: the summary the program is (`Core/Select.lean`). -/
import TensorEngine.Core.Protocol
import TensorEngine.Core.ScalarApi
import TensorEngine.Core.Select

namespace TensorEngine.Core.SelectApi

open Protocol

def run : Parser String := do
  let p ← ScalarApi.program
  if !(← get).isEmpty then throw "trailing input"
  match Select.select p with
  | .ok s => return s.key
  | .error e => throw e

end TensorEngine.Core.SelectApi
