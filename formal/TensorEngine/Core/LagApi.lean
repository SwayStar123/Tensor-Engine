/- lag a c r n length f… l h: rational filter, iteration count, polynomial in ascending
   order and q cell. Reply: low, high and stationary intervals (dyadic), or "_". -/
import TensorEngine.Core.Lag
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.LagApi

open Protocol

def run : Parser String := do
  if (← token) != "lag" then throw "expected lag"
  let a ← rat
  let c ← rat
  let r ← rat
  let n ← nat
  let f ← repeatP rat (← nat)
  let answer := Lag.check a c r f n (← rat) (← rat)
  if !(← get).isEmpty then throw "trailing input"
  match answer with
  | none => pure "_"
  | some e => pure (" ".intercalate (toString Interval.P ::
      [e.low, e.high, e.stationary].flatMap fun i => [toString i.lo, toString i.hi]))

end TensorEngine.Core.LagApi
