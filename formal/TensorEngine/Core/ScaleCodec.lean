/- The protocol's scale codec: a scale is `<groups>`, then per group `<monomials>`, then per monomial `<axes>`, then per
   axis `<name> <num> <den>`; a name is UTF-8 with `%`, whitespace and control bytes written `%XX`. Shared by the ops
   that carry scales (`Core/ScaleApi.lean`, `Core/TimeApi.lean`). -/
import TensorEngine.Core.Protocol
import TensorEngine.Core.Scale

namespace TensorEngine.Core.ScaleCodec

open TensorEngine.Rules TensorEngine.Core.Protocol

def decode (t : String) : List Char → ByteArray → Except String ByteArray
  | [], out => pure out
  | c :: cs, out =>
    if c = '%' then
      match cs with
      | a :: b :: rest => match hexDigit a, hexDigit b with
        | some x, some y => decode t rest (out.push (UInt8.ofNat (16 * x + y)))
        | _, _ => throw s!"bad escape in '{t}'"
      | _ => throw s!"bad escape in '{t}'"
    else decode t cs (out ++ c.toString.toUTF8)

/-- `%XX` escapes decoded as UTF-8 bytes. -/
def unescape (t : String) : Except String String := do
  match String.fromUTF8? (← decode t t.toList ByteArray.empty) with
  | some s => pure s
  | none => throw s!"'{t}' is not UTF-8"

def hex (n : Nat) : Char := "0123456789ABCDEF".toList.getD n '0'

def escapedByte (b : UInt8) : List Char :=
  if b ≤ 32 || b == 37 || b ≥ 127 then ['%', hex (b.toNat / 16), hex (b.toNat % 16)]
  else [Char.ofNat b.toNat]

def escape (s : String) : String := String.ofList (s.toUTF8.data.toList.flatMap escapedByte)

def name : Parser String := do
  let s ← StateT.lift (unescape (← token))
  if s.isEmpty then throw "an empty name"
  pure s

/-- A monomial, put in canonical form (`Exp.normalize`; a repeated axis is refused). -/
def mono : Parser Exp := do
  let pairs ← boundedList (do pure (← name, ← rat))
  if ¬ (pairs.map (·.1)).Nodup then throw "a repeated axis"
  pure (Exp.normalize pairs)

def scale : Parser Scale := boundedList (boundedList mono)

def fitsScale (s : Scale) : Bool :=
  s.length ≤ countLimit && s.all fun g => g.length ≤ countLimit && g.all fun m => m.length ≤ countLimit

def showInt (n : Int) : String :=
  (if n < 0 then "-0x" else "0x") ++ (String.ofList (Nat.toDigits 16 n.natAbs)).toUpper

def monoTokens (m : Exp) : List String :=
  toString m.length :: m.flatMap fun (a, q) => [escape a, showInt q.num, showInt q.den]

def scaleTokens (s : Scale) : List String :=
  toString s.length :: s.flatMap fun g => toString g.length :: g.flatMap monoTokens

def showMono (m : Exp) : String := " ".intercalate (monoTokens m)

def showScale (s : Scale) : String := " ".intercalate (scaleTokens s)

end TensorEngine.Core.ScaleCodec
