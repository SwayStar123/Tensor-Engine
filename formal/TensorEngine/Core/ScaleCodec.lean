/- The protocol's scale codec: a scale is `<groups>`, then per group `<monomials>`, then per monomial `<axes>`, then per
   axis `<name> <num> <den>`; a name is UTF-8 with `%`, whitespace and control bytes written `%XX`. Shared by the ops
   that carry scales (`Core/ScaleApi.lean`, `Core/TimeApi.lean`). -/
import TensorEngine.Core.Protocol
import TensorEngine.Core.Scale

namespace TensorEngine.Core.ScaleCodec

open TensorEngine.Rules TensorEngine.Core.Protocol

def hexDigit (c : Char) : Option Nat :=
  if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'A' ≤ c && c ≤ 'F' then some (c.toNat - 'A'.toNat + 10)
  else none

/-- `%XX` escapes decoded as UTF-8 bytes. -/
def unescape (t : String) : Except String String := do
  let rec go : List Char → ByteArray → Except String ByteArray
    | [], out => pure out
    | '%' :: a :: b :: cs, out => match hexDigit a, hexDigit b with
      | some x, some y => go cs (out.push (UInt8.ofNat (16 * x + y)))
      | _, _ => throw s!"bad escape in '{t}'"
    | '%' :: _, _ => throw s!"bad escape in '{t}'"
    | c :: cs, out => go cs (c.toString.toUTF8.foldl (·.push ·) out)
  match String.fromUTF8? (← go t.toList ByteArray.empty) with
  | some s => pure s
  | none => throw s!"'{t}' is not UTF-8"

def escape (s : String) : String :=
  s.toUTF8.foldl (fun out b =>
    if b ≤ 32 || b == 37 || b ≥ 127 then out ++ "%" ++ hex2 b.toNat else out.push (Char.ofNat b.toNat)) ""
where
  hex2 (n : Nat) : String :=
    let d := fun k => ("0123456789ABCDEF".toList.getD k '0').toString
    d (n / 16) ++ d (n % 16)

/-- A monomial, put in canonical form (`Exp.normalize`; a repeated axis is refused). -/
def mono : Parser Exp := do
  let pairs ← repeatP (do
    let a ← StateT.lift (unescape (← token))
    let num ← int
    let den ← nat
    if den == 0 then throw "a zero denominator"
    pure (a, mkRat num den)) (← nat)
  if (pairs.map (·.1)).eraseDups.length != pairs.length then throw "a repeated axis"
  pure (Exp.normalize pairs)

def scale : Parser Scale := do repeatP (do repeatP mono (← nat)) (← nat)

def showMono (m : Exp) : String :=
  " ".intercalate (toString m.length :: m.flatMap fun (a, q) => [escape a, toString q.num, toString q.den])

def showScale (s : Scale) : String :=
  " ".intercalate (toString s.length :: s.flatMap fun g => toString g.length :: g.map showMono)

end TensorEngine.Core.ScaleCodec
