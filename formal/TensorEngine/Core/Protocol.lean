/- The verified core's request parser: a request is whitespace-separated tokens (`Core/Api.lean`). -/

namespace TensorEngine.Core.Protocol

abbrev Parser := StateT (List String) (Except String)

def tokens (s : String) : List String :=
  ((s.split ' ').toList.map (·.copy)).filter (!·.isEmpty)

def token : Parser String := do
  match ← get with
  | [] => throw "unexpected end of input"
  | t :: ts => set ts; pure t

def nat : Parser Nat := do
  let t ← token
  match t.toNat? with
  | some n => pure n
  | none => throw s!"expected a natural number, got '{t}'"

def hexDigit (c : Char) : Option Nat :=
  if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'A' ≤ c && c ≤ 'F' then some (c.toNat - 'A'.toNat + 10)
  else none

/-- Assemble large operands in a balanced tree rather than shifting a growing integer once per digit. -/
def hexNat (s : ByteArray) (i n : Nat) : Option Nat := do
  if n = 0 then none
  else if n = 1 then hexDigit (Char.ofNat (← s[i]?).toNat)
  else
    let k := n / 2
    return ((← hexNat s i (n - k)) <<< (4 * k)) + (← hexNat s (i + n - k) k)
termination_by n
decreasing_by all_goals omega

def int : Parser Int := do
  let t ← token
  if t.startsWith "0x" || t.startsWith "-0x" then
    let neg := t.startsWith "-"
    let i := if neg then 3 else 2
    if let some n := hexNat t.toUTF8 i (t.utf8ByteSize - i) then
      return if neg then -Int.ofNat n else Int.ofNat n
  else if let some n := t.toInt? then return n
  throw "expected an integer"

/-- `<num> <den>`, decimal or `0x` followed by uppercase hex digits. -/
def rat : Parser Rat := do
  let num ← int
  let den ← int
  if den < 0 then throw "a negative denominator"
  if den == 0 then throw "a zero denominator"
  pure (mkRat num den.toNat)

/-- `p`, refusing any token it leaves unread. -/
def whole {α : Type} (p : Parser α) : Parser α := do
  let a ← p
  if !(← get).isEmpty then throw "trailing input"
  pure a

def repeatP {α : Type} (p : Parser α) : Nat → Parser (List α)
  | 0 => pure []
  | k + 1 => do
    let a ← p
    pure (a :: (← repeatP p k))

def countLimit := 256
def countError := s!"count exceeds {countLimit}"

/-- Bound the depth of recursive consumers as well as that of the parser. -/
def boundedList {α : Type} (p : Parser α) : Parser (List α) := do
  let n ← nat
  if n > countLimit then throw countError
  repeatP p n

def flag : Parser Bool := do
  match ← token with
  | "0" => pure false
  | "1" => pure true
  | t => throw s!"expected a flag 0 or 1, got '{t}'"

/-- `<n> <id>…`. -/
def ids : Parser (List Nat) := do repeatP nat (← nat)

end TensorEngine.Core.Protocol
