/- `sign-log <n> (<r num> <r den> <q num> <q den>)…` answers -1, 0 or 1, the sign of ∑ q log r.
   Integers can also use 0x with uppercase hex digits (for inputs past the decimal conversion limit). -/
import TensorEngine.Core.Protocol
import TensorEngine.Core.SignLog

namespace TensorEngine.Core.SignLogApi

open Protocol

def run : Parser String := do
  let ts ← boundedList (do pure (← rat, ← rat))
  if !(← get).isEmpty then throw "trailing input"
  StateT.lift ((signLog ts).map toString)

end TensorEngine.Core.SignLogApi
