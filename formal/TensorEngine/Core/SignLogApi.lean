/- `sign-log <n> (<r num> <r den> <q num> <q den>)…` answers -1, 0 or 1, the sign of ∑ q log r.
   Integers can also use 0x with uppercase hex digits (for inputs past the decimal conversion limit). -/
import TensorEngine.Core.ScaleCodec
import TensorEngine.Core.SignLog

namespace TensorEngine.Core.SignLogApi

open Protocol

/-- Assemble large operands in a balanced tree rather than shifting a growing integer once per digit. -/
private def hex (s : ByteArray) (i n : Nat) : Option Nat := do
  if n = 0 then none
  else if n = 1 then ScaleCodec.hexDigit (Char.ofNat (← s[i]?).toNat)
  else
    let k := n / 2
    return ((← hex s i (n - k)) <<< (4 * k)) + (← hex s (i + n - k) k)
termination_by n
decreasing_by all_goals omega

private def integer : Parser Int := do
  let t ← token
  if t.startsWith "0x" || t.startsWith "-0x" then
    let neg := t.startsWith "-"
    let i := if neg then 3 else 2
    if let some n := hex t.toUTF8 i (t.utf8ByteSize - i) then
      return if neg then -Int.ofNat n else Int.ofNat n
  else if let some n := t.toInt? then return n
  throw "expected an integer"

private def rational : Parser Rat := do
  let num ← integer
  let den ← integer
  if den ≤ 0 then throw "expected a positive denominator"
  pure (mkRat num den.toNat)

def run : Parser String := do
  let ts ← repeatP (do pure (← rational, ← rational)) (← nat)
  if !(← get).isEmpty then throw "trailing input"
  StateT.lift ((signLog ts).map toString)

end TensorEngine.Core.SignLogApi
