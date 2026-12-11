/- The verified core's one entry point (`te_core_call`, exported to C for `tensor_engine/core.py`).

   Protocol: a request is whitespace-separated tokens, the op name first, then its scales; the reply is `ok <answer>`
   or `error <message>`. A scale is `<groups>`, then per group `<monomials>`, then per monomial `<axes>`, then per axis
   `<name> <num> <den>`; a name is UTF-8 with `%`, whitespace and control bytes written `%XX`. Ops: `le f g` answers
   `true` / `false`; `witness f g` answers `none` or a ray (one monomial's encoding); `max f g` and `add f g` answer a
   scale. Read ops (`reads.*`): `Core/ReadsApi.lean`; the C2 op (`support`): `Core/SupportApi.lean`; the Gaussian
   expectation (`quad`): `Core/GaussApi.lean`; AX's typing (`axes.*`): `Core/AxesApi.lean`; the zero set (`vanish`):
   `Core/VanishApi.lean`; the tie decider (`ties`): `Core/TiesApi.lean`; the separability decider (`separable`):
   `Core/SeparableApi.lean`; `structure <descriptor>` answers the update structure (`Core/Structure.lean`: `aligned`,
   `flat` or `sign`), `rank <descriptor>` its update rank (`Core/Rank.lean`: `_`, `exact` or a mono). A request whose
   first line is `cert` is a derivation certificate (`Core/Cert.lean`): the reply is its report;
   `cert-whatif <family>|...` reports what it would be with those blocker families accepted (`Cert.accepts`;
   `decided`: the engine's decisions), a what-if, never a verdict. -/
import TensorEngine.Core.AxesApi
import TensorEngine.Core.Cert
import TensorEngine.Core.ReadsApi
import TensorEngine.Core.Scale
import TensorEngine.Core.SeparableApi
import TensorEngine.Core.SupportApi
import TensorEngine.Core.TiesApi
import TensorEngine.Core.VanishApi

namespace TensorEngine.Core.Api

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

def run : Parser String := do
  let op ← token
  let f ← scale
  let g ← scale
  let answer ← match op with
    | "le" => StateT.lift ((Scale.le f g).map toString)
    | "witness" => StateT.lift ((Scale.violation f g).map fun w => w.elim "none" showMono)
    | "max" => if f.wf && g.wf then pure (showScale (Scale.max f g)) else throw "a malformed scale"
    | "add" => if f.wf && g.wf then pure (showScale (Scale.add f g)) else throw "a malformed scale"
    | _ => throw s!"unknown op '{op}'"
  if !(← get).isEmpty then throw "trailing input"
  pure answer

@[export te_core_call]
def call (request : String) : String :=
  let tokens : List String := (request.splitOn " ").filter (!·.isEmpty)
  let other := fun (_ : Unit) => match tokens.head? with
    | some "support" => SupportApi.run.run' tokens
    | some "ties" => TiesApi.run.run' tokens
    | some "separable" => SeparableApi.run.run' tokens
    | some "structure" => (Structure.Desc.parse tokens.tail).map (·.decide.str)
    | some "rank" => (Structure.Desc.parse tokens.tail).map (·.rank.str)
    | some "quad" => GaussApi.run.run' tokens
    | some "vanish" => VanishApi.run.run' tokens
    | some t =>
      if t.startsWith "reads." then ReadsApi.run.run' tokens
      else if t.startsWith "axes." then AxesApi.run.run' tokens
      else run.run' tokens
    | none => run.run' tokens
  let reply := match request.splitOn "\n" with
    | "cert" :: certificate => Cert.answer ("\n".intercalate certificate)
    | first :: certificate => match first.dropPrefix? "cert-whatif " with
      | some families => Cert.answer ("\n".intercalate certificate) (families.toString.splitOn "|")
      | Option.none => other ()
    | [] => other ()
  match reply with
  | .ok answer => "ok " ++ answer
  | .error e => "error " ++ e

end TensorEngine.Core.Api
