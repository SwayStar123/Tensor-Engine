/- An op's row term (`tensor_engine/defn/netsor_row.py`, the certificate's trusted `dt` field): its `Defn` term at one
   coordinate of the op's width feature label, over the input row `x`, a gain row `p` and fixed constants. Decoded here,
   compiled to a NETSOR⊤+ row in `Core/Netsor.lean` (`DTerm.tr`, `DTerm.bw`). -/

namespace TensorEngine.Core.Netsor

inductive DTerm
  | x
  | p
  | k (q : Rat)
  | mul (a b : DTerm)
  | add (a b : DTerm)
  | sub (a b : DTerm)
  | sq (a : DTerm)
  | rsqrt (a : DTerm)
  | mean (a : DTerm)
deriving BEq, DecidableEq, Repr

/-- `t` is syntactically non-negative: a square, a mean or sum of non-negatives, a non-negative constant. -/
def DTerm.nonneg : DTerm → Bool
  | .sq _ => true
  | .mean a => a.nonneg
  | .add a b => a.nonneg && b.nonneg
  | .k q => decide (0 ≤ q)
  | _ => false

/-- `t` reads the gain row `p`. -/
def DTerm.usesP : DTerm → Bool
  | .p => true
  | .mul a b | .add a b | .sub a b => a.usesP || b.usesP
  | .sq a | .rsqrt a | .mean a => a.usesP
  | _ => false

private def digits (cs : List Char) : Option (Nat × List Char) :=
  let ds := cs.takeWhile Char.isDigit
  if ds.isEmpty then none else ((String.ofList ds).toNat?).map (·, cs.dropWhile Char.isDigit)

/-- A constant `k<num>/<den>`, the exact rational of the engine's number. -/
private def number : List Char → Option (Rat × List Char)
  | '-' :: cs => do
    let (n, cs) ← digits cs
    let ('/' :: cs) := cs | none
    let (d, cs) ← digits cs
    if d == 0 then none else some (-(Rat.divInt n d), cs)
  | cs => do
    let (n, cs) ← digits cs
    let ('/' :: cs) := cs | none
    let (d, cs) ← digits cs
    if d == 0 then none else some (Rat.divInt n d, cs)

/-- `name(` argument `,` argument `)`, the arguments decoded by `go`. -/
private def args (go : List Char → Option (DTerm × List Char)) (two : Bool) (cs : List Char) :
    Option (List DTerm × List Char) := do
  let (a, cs) ← go cs
  if two then
    let (',' :: cs) := cs | none
    let (b, cs) ← go cs
    let (')' :: cs) := cs | none
    some ([a, b], cs)
  else
    let (')' :: cs) := cs | none
    some ([a], cs)

private def DTerm.decode : Nat → List Char → Option (DTerm × List Char)
  | 0, _ => none
  | _ + 1, 'x' :: cs => some (.x, cs)
  | _ + 1, 'p' :: cs => some (.p, cs)
  | _ + 1, 'k' :: cs => (number cs).map fun (q, cs) => (.k q, cs)
  | f + 1, 'm' :: 'u' :: 'l' :: '(' :: cs => (args (DTerm.decode f) true cs).bind fun
    | ([a, b], cs) => some (.mul a b, cs)
    | _ => none
  | f + 1, 'a' :: 'd' :: 'd' :: '(' :: cs => (args (DTerm.decode f) true cs).bind fun
    | ([a, b], cs) => some (.add a b, cs)
    | _ => none
  | f + 1, 's' :: 'u' :: 'b' :: '(' :: cs => (args (DTerm.decode f) true cs).bind fun
    | ([a, b], cs) => some (.sub a b, cs)
    | _ => none
  | f + 1, 's' :: 'q' :: '(' :: cs => (args (DTerm.decode f) false cs).bind fun
    | ([a], cs) => some (.sq a, cs)
    | _ => none
  | f + 1, 'r' :: 's' :: 'q' :: 'r' :: 't' :: '(' :: cs => (args (DTerm.decode f) false cs).bind fun
    | ([a], cs) => some (.rsqrt a, cs)
    | _ => none
  | f + 1, 'm' :: 'e' :: 'a' :: 'n' :: '(' :: cs => (args (DTerm.decode f) false cs).bind fun
    | ([a], cs) => some (.mean a, cs)
    | _ => none
  | _, _ => none

/-- The term a `dt` field encodes; none for `-` and anything malformed. -/
def DTerm.parse (s : String) : Option DTerm :=
  match DTerm.decode (s.length + 1) s.toList with
  | some (t, []) => some t
  | _ => none

example : DTerm.parse "mul(x,p)" = some (.mul .x .p) := by decide
example : DTerm.parse "mul(mul(x,rsqrt(mean(sq(x)))),p)" =
    some (.mul (.mul .x (.rsqrt (.mean (.sq .x)))) .p) := by decide
example : DTerm.parse "-" = none := by decide
example : DTerm.parse "sub(x,mean(x))" = some (.sub .x (.mean .x)) := by decide

end TensorEngine.Core.Netsor
