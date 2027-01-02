/- PROTOTYPE (docs/research/core_derive_scope.md), not for merge: the monomial algebra's hot operations (`Mono.__add__`
   / `__sub__` = `exponents._combine`, `Mono.le` = `_powers_le`) on the rules model's `Exp` (a sorted
   `List (String × Rat)`) and on a dense form over interned axes (`DMono`: one `Int` numerator per axis of the
   derivation, over one reduced denominator), to time what the representation costs.
   `algebra-bench <mode> <k>` then one `<op> <mono> <mono>` per line (op: add, sub, le; mono: `Fields.parseMono`).
   mode `list` / `dense` / `sparse` (`SMono`, flat triples): `k` passes, a checksum; `check`: each result in both forms, printed as `Exp.toStr`. -/
import TensorEngine.Rules.Fields

namespace TensorEngine.Core.AlgebraBench

open TensorEngine.Rules TensorEngine.Rules.Protocol

/-- A monomial over the derivation's axes in sorted order: exponent `nums[i] / den`, `den > 0`, reduced. -/
structure DMono where
  den : Nat
  nums : Array Int
deriving BEq, Inhabited

def reduce (d : Nat) (nums : Array Int) : DMono :=
  if d == 1 then ⟨1, nums⟩ else
  let g := nums.foldl (fun g x => Nat.gcd g x.natAbs) d
  if g == 1 then ⟨d, nums⟩ else ⟨d / g, nums.map (· / (g : Int))⟩

/-- `a + sign * b` per axis. -/
def combine (sign : Int) (a b : DMono) : DMono := Id.run do
  let n := a.nums.size
  if a.den == 1 && b.den == 1 then
    let mut out : Array Int := Array.emptyWithCapacity n
    for i in [0:n] do
      out := out.push (a.nums[i]! + sign * b.nums[i]!)
    return ⟨1, out⟩
  let l := Nat.lcm a.den b.den
  let ka : Int := (l / a.den : Nat)
  let kb : Int := sign * ((l / b.den : Nat) : Int)
  let mut out : Array Int := Array.emptyWithCapacity n
  for i in [0:n] do
    out := out.push (a.nums[i]! * ka + b.nums[i]! * kb)
  return reduce l out

def le (a b : DMono) : Bool := Id.run do
  for i in [0:a.nums.size] do
    if a.nums[i]! * (b.den : Int) > b.nums[i]! * (a.den : Int) then return false
  return true

def ofExp (axes : Array String) (e : Exp) : DMono :=
  let d := e.foldl (fun d p => Nat.lcm d p.2.den) 1
  reduce d (axes.map fun a => let q := e.get a; q.num * ((d / q.den : Nat) : Int))

def toExp (axes : Array String) (m : DMono) : Exp :=
  (axes.zip m.nums).toList.filterMap fun (a, x) => if x == 0 then none else some (a, mkRat x m.den)

/-- A monomial as flat triples `axis, num, den` (axis ids in name order, `den > 0`, reduced, no zero exponent): a
    sparse form with no per-entry object, merged linearly. -/
abbrev SMono := Array Int

def addQ (n₁ d₁ n₂ d₂ : Int) : Int × Int :=
  if d₁ == 1 && d₂ == 1 then (n₁ + n₂, 1) else
  let n := n₁ * d₂ + n₂ * d₁
  let d := d₁ * d₂
  let g : Int := (Nat.gcd n.natAbs d.natAbs : Nat)
  if g == 1 then (n, d) else (n / g, d / g)

/-- `a + sign * b` per axis: a merge of the two sorted triple lists. -/
def scombine (sign : Int) (a b : SMono) : SMono := Id.run do
  let mut out : Array Int := Array.emptyWithCapacity (a.size + b.size)
  let mut i := 0
  let mut j := 0
  while i < a.size && j < b.size do
    let x := a[i]!
    let y := b[j]!
    if x < y then
      out := out.push x |>.push a[i+1]! |>.push a[i+2]!
      i := i + 3
    else if y < x then
      out := out.push y |>.push (sign * b[j+1]!) |>.push b[j+2]!
      j := j + 3
    else
      let (n, d) := addQ a[i+1]! a[i+2]! (sign * b[j+1]!) b[j+2]!
      if n != 0 then out := out.push x |>.push n |>.push d
      i := i + 3
      j := j + 3
  while i < a.size do
    out := out.push a[i]! |>.push a[i+1]! |>.push a[i+2]!
    i := i + 3
  while j < b.size do
    out := out.push b[j]! |>.push (sign * b[j+1]!) |>.push b[j+2]!
    j := j + 3
  return out

/-- Every axis's exponent in `a` at most its exponent in `b` (absent: 0). -/
def sle (a b : SMono) : Bool := Id.run do
  let mut i := 0
  let mut j := 0
  while i < a.size || j < b.size do
    if j >= b.size || (i < a.size && a[i]! < b[j]!) then
      if a[i+1]! > 0 then return false
      i := i + 3
    else if i >= a.size || b[j]! < a[i]! then
      if b[j+1]! < 0 then return false
      j := j + 3
    else
      if a[i+1]! * b[j+2]! > b[j+1]! * a[i+2]! then return false
      i := i + 3
      j := j + 3
  return true

def ofExpS (axes : Array String) (e : Exp) : SMono :=
  e.foldl (init := #[]) fun out (a, q) =>
    out.push ((axes.findIdx? (· == a)).getD 0 : Nat) |>.push q.num |>.push (q.den : Int)

def toExpS (axes : Array String) (m : SMono) : Exp := Id.run do
  let mut out : Exp := []
  let mut i := 0
  while i < m.size do
    out := out ++ [(axes[m[i]!.toNat]!, mkRat m[i+1]! m[i+2]!.toNat)]
    i := i + 3
  return out

def sparseRun (op : String) (a b : SMono) : SMono ⊕ Bool :=
  match op with
  | "add" => .inl (scombine 1 a b)
  | "sub" => .inl (scombine (-1) a b)
  | _ => .inr (sle a b)

structure Case where
  op : String
  a : Exp
  b : Exp
deriving Inhabited

def parseCase (line : String) : Except String Case :=
  match (line.splitOn " ").filter (· ≠ "") with
  | [op, a, b] => do return { op, a := ← parseMono a, b := ← parseMono b }
  | _ => throw s!"bad line '{line}'"

def listRun (c : Case) : Exp ⊕ Bool :=
  match c.op with
  | "add" => .inl (c.a + c.b)
  | "sub" => .inl (c.a - c.b)
  | _ => .inr (Exp.le c.a c.b)

def denseRun (op : String) (a b : DMono) : DMono ⊕ Bool :=
  match op with
  | "add" => .inl (combine 1 a b)
  | "sub" => .inl (combine (-1) a b)
  | _ => .inr (le a b)

def answer (lines : List String) : Except String String := do
  let (mode, k, rest) ← match lines with
    | mode :: k :: rest => match k.toNat? with
      | some k => pure (mode, k, rest)
      | none => throw "bad count"
    | _ => throw "usage: algebra-bench <mode> <k> <lines>"
  let cases ← (rest.toArray.filter (· ≠ "")).mapM parseCase
  let names := cases.foldl (init := ([] : List String)) fun s c =>
    (Exp.axes c.a ++ Exp.axes c.b).foldl (fun s a => if s.contains a then s else a :: s) s
  let axes := (Exp.sortAxes names).toArray
  let dense := cases.map fun c => (c.op, ofExp axes c.a, ofExp axes c.b)
  let sparse := cases.map fun c => (c.op, ofExpS axes c.a, ofExpS axes c.b)
  match mode with
  | "list" =>
    let mut sum := 0
    for i in [0:k] do
      for c in cases do
        match listRun { c with op := if i == k + 1 then "" else c.op } with
        | .inl e => sum := sum + e.length
        | .inr b => sum := sum + if b then 1 else 0
    return s!"sum={sum}"
  | "dense" =>
    let mut sum := 0
    for i in [0:k] do
      for (op, a, b) in dense do
        match denseRun (if i == k + 1 then "" else op) a b with
        | .inl m => sum := sum + m.den
        | .inr b => sum := sum + if b then 1 else 0
    return s!"sum={sum}"
  | "sparse" =>
    let mut sum := 0
    for i in [0:k] do
      for (op, a, b) in sparse do
        match sparseRun (if i == k + 1 then "" else op) a b with
        | .inl m => sum := sum + m.size
        | .inr b => sum := sum + if b then 1 else 0
    return s!"sum={sum}"
  | "check" =>
    let mut out := ""
    for i in [0:cases.size] do
      let (op, a, b) := dense[i]!
      let l := match listRun cases[i]! with
        | .inl e => e.toStr
        | .inr b => toString b
      let d := match denseRun op a b with
        | .inl m => (toExp axes m).toStr
        | .inr b => toString b
      let (op', a', b') := sparse[i]!
      let sp := match sparseRun op' a' b' with
        | .inl m => (toExpS axes m).toStr
        | .inr b => toString b
      out := out ++ (if i == 0 then "" else "\n") ++ l ++ " " ++ d ++ " " ++ sp
    return out
  | _ => throw "mode: list, dense or check"

end TensorEngine.Core.AlgebraBench
