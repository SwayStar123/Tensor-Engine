/- The protocol's scale codec: a scale is `<groups>`, then per group `<monomials>`, then per monomial `<axes>`, then per
   axis `<name> <num> <den>`; a name is UTF-8 with `%`, whitespace and control bytes written `%XX`. Shared by the ops
   that carry scales (`Core/ScaleApi.lean`, `Core/TimeApi.lean`). -/
import TensorEngine.Core.Protocol
import TensorEngine.Core.Scale

namespace TensorEngine.Core.ScaleCodec

open TensorEngine.Rules TensorEngine.Core.Protocol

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
  let pairs ← boundedList (do
    let a ← StateT.lift (unescape (← token))
    pure (a, ← rat))
  if (pairs.map (·.1)).eraseDups.length != pairs.length then throw "a repeated axis"
  pure (Exp.normalize pairs)

def scale : Parser Scale := boundedList (boundedList mono)

private def showInt (n : Int) : String :=
  if n.natAbs.log2 < 2048 then toString n
  else (if n < 0 then "-0x" else "0x") ++ (String.ofList (Nat.toDigits 16 n.natAbs)).toUpper

def showMono (m : Exp) : String :=
  " ".intercalate (toString m.length :: m.flatMap fun (a, q) => [escape a, showInt q.num, showInt q.den])

def showScale (s : Scale) : String :=
  " ".intercalate (toString s.length :: s.flatMap fun g => toString g.length :: g.map showMono)

end TensorEngine.Core.ScaleCodec
