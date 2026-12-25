/- A closed scalar program's value at uniform inputs through one predicate (a coordinate relation or a 0/1
   table) and runtime regularizers (`defn.scalar.uniform`). The predicate splits the entries into its true and false classes; a sum over a count
   the program does not fix, or a positive runtime regularizer, gives a nonzero value of known sign, not a
   rational. Anything else is refused. -/
import TensorEngine.Core.ScalarApi

namespace TensorEngine.Core.Scalar.Onset

open Protocol

/-- An entry's value: one rational, the mask's -∞, or a nonzero finite value of sign `neg` that a count or a
    runtime regularizer fixes. -/
inductive V
  | exact (q : Rat)
  | ninf
  | signed (neg : Bool)
  deriving Inhabited, DecidableEq

def V.neg : V → Option V
  | .exact q => some (.exact (-q))
  | .signed n => some (.signed (!n))
  | .ninf => none

/-- A sum of one or more entries of value `v`, `count` of them when fixed (0: not fixed). -/
def V.repeated (count : Nat) : V → V
  | .exact q => if count != 0 then .exact (count * q) else if q == 0 then .exact 0 else .signed (decide (q < 0))
  | v => v

def add : V → V → Option V
  | .exact q, .exact r => some (.exact (q + r))
  | .ninf, .ninf | .ninf, .exact _ | .exact _, .ninf | .ninf, .signed _ | .signed _, .ninf => some .ninf
  | .signed n, .exact q | .exact q, .signed n =>
    if q == 0 || decide (q < 0) == n then some (.signed n) else none
  | .signed a, .signed b => if a == b then some (.signed a) else none

def mul : V → V → Option V
  | .exact q, .exact r => some (.exact (q * r))
  | .exact q, .signed n | .signed n, .exact q =>
    some (if q == 0 then .exact 0 else .signed (n != decide (q < 0)))
  | .signed a, .signed b => some (.signed (a != b))
  | _, _ => none

def inv : V → Option V
  | .exact q => if q == 0 then none else some (.exact q⁻¹)
  | .signed n => some (.signed n)
  | .ninf => none

def exp : V → V
  | .exact q => if q == 0 then .exact 1 else .signed false
  | .ninf => .exact 0
  | .signed _ => .signed false

/-- The larger of two values; refused where it depends on the unknown magnitude. -/
def max2 : V → V → Option V
  | .exact q, .exact r => some (.exact (if q ≤ r then r else q))
  | .ninf, v | v, .ninf => some v
  | .signed a, .signed b => some (.signed (a && b))
  | .signed true, .exact q | .exact q, .signed true => if 0 ≤ q then some (.exact q) else none
  | .signed false, .exact q | .exact q, .signed false => if q ≤ 0 then some (.signed false) else none

def unary (fn : String) (x : V) : Option V :=
  match fn with
  | "neg" => x.neg
  | "exp" => some (exp x)
  | "sq" => mul x x
  | "reciprocal" => inv x
  | _ => none

/-- The values on the predicate's true and false entries; equal for a value that does not depend on it. -/
structure C where
  t : V
  f : V
  deriving Inhabited, DecidableEq

def C.same (v : V) : C := ⟨v, v⟩

def lift2 (g : V → V → Option V) (x y : C) : Option C := do
  return ⟨← g x.t y.t, ← g x.f y.f⟩

/-- A reduction of entries all of value `v`: `count` of them when fixed (0: not fixed). -/
def one (how : String) (count : Nat) (v : V) : Option V :=
  match how with
  | "sum" => some (v.repeated count)
  | "max" | "mean" => some v
  | _ => none

/-- A reduction of entries of both values. -/
def combine (how : String) (t f : V) : Option V :=
  match how with
  | "max" => max2 t f
  | "sum" => add (t.repeated 0) (f.repeated 0)
  | _ => none

/-- A group mixing the classes holds the true class alone, the false alone (without a `witness` true entry), or
    both: each composition must agree. -/
def mixedReduce (how : String) (x : C) (witness : Bool) : Option V := do
  let both ← combine how x.t x.f
  let t ← one how 0 x.t
  let f ← one how 0 x.f
  if t == both && (witness || f == both) then some both else none

/-- `mixed`: `none` where each group lies in one class (its axes avoid the predicate's), else whether a group holds
    a true entry. `count`: a group's fixed entry count (0: not fixed). -/
def reduce (how : String) (count : Nat) (x : C) (mixed : Option Bool) : Option C :=
  match mixed with
  | none => do return ⟨← one how count x.t, ← one how count x.f⟩
  | some witness => C.same <$> mixedReduce how x witness

/-- Fixed facts the caller supplies: a leaf's one value (a constant table), a positive runtime regularizer, or a
    0/1 indicator (a table predicate). -/
inductive Fixed
  | value (q : Rat)
  | positive
  | predicate

def Fixed.indicator : Fixed → Bool
  | .predicate => true
  | _ => false

/-- The single class split: a coordinate relation's left and right axes (none: a table predicate's, unknown), and
    whether a group that is the whole left axis holds a true entry (`i <= j` on bare coordinates: i = 0). -/
structure Pred where
  axes : Option (Nat × Nat)
  witness : Bool

def predicate (p : Program) (fixed : List (Nat × Fixed)) : Option (Option Pred) :=
  let tables := p.nodes.zipIdx.filter fun (n, i) => match n.op with
    | .leaf .. => (fixed.find? (·.1 == i)).any (·.2.indicator)
    | _ => false
  match p.nodes.filterMap (fun n => match n.op with | .relation o i j l r => some (o, i, j, l, r) | _ => none),
    tables with
  | [], [] => some none
  | [(o, i, j, l, r)], [] => some (some ⟨some (i, j), o == "<=" && l == 0 && r == 0⟩)
  | [], [_] => some (some ⟨none, false⟩)
  | _, _ => none

/-- A reduction's groups each hold a true entry: the relation's witness, one group, the whole left axis at each
    right coordinate (a block of several groups holds index 0 only in the first). -/
def witnessed (r : Pred) (axes : List Nat) (groups left right : Nat) : Bool :=
  r.witness && groups == 1 && axes.contains left && !axes.contains right

def transfer (pred : Option Pred) (inputs : List Rat) (fixed : List (Nat × Fixed))
    (counts : List (Nat × Nat)) (st : Array C) (i : Nat) (n : Node) : Option C := do
  let arg := fun k => st[n.args.getD k 0]?
  match n.op with
  | .input k _ => return C.same (.exact (← inputs[k]?))
  | .const q => return C.same (.exact q)
  | .epsilon => return C.same (.signed false)
  | .mask => return C.same .ninf
  | .leaf .. =>
    match (fixed.find? (·.1 == i)).map (·.2) with
    | some (Fixed.value q) => return C.same (.exact q)
    | some Fixed.positive => return C.same (.signed false)
    | some Fixed.predicate => return ⟨.exact 1, .exact 0⟩
    | none => none
  | .relation .. => return ⟨.exact 1, .exact 0⟩
  | .stop => arg 0
  | .patch =>   -- a broadcast or shift: it may move entries between the predicate's classes
    let x ← arg 0
    if x.t == x.f then return x else none
  | .co "where" =>
    let c ← arg 0
    let pick := fun (b : V) (x y : V) => match b with
      | .exact 1 => some x
      | .exact 0 => some y
      | _ => none
    let x ← arg 1
    let y ← arg 2
    return ⟨← pick c.t x.t y.t, ← pick c.f x.f y.f⟩
  | .co "add" => lift2 add (← arg 0) (← arg 1)
  | .co "sub" => lift2 (fun a b => b.neg >>= add a) (← arg 0) (← arg 1)
  | .co "mul" | .sharedMul => lift2 mul (← arg 0) (← arg 1)
  | .co "div" => lift2 (fun a b => inv b >>= mul a) (← arg 0) (← arg 1)
  | .co "max" => lift2 max2 (← arg 0) (← arg 1)
  | .co fn =>
    guard (n.args.length == 1)
    let x ← arg 0
    return ⟨← unary fn x.t, ← unary fn x.f⟩
  | .red how axes _ _ groups nonempty =>
    guard nonempty
    let x ← arg 0
    let count := ((counts.find? (·.1 == i)).map (·.2)).getD 0
    let mixed := pred.bind fun r =>
      if x.t == x.f then none else match r.axes with
        | some (left, right) =>
          if axes.contains left || axes.contains right then
            some (witnessed r axes groups left right)
          else none
        | none => some false
    -- a fixed extent counts a group's entries only where the group lies in one class
    reduce how (if mixed.isSome then 0 else count) x mixed
  | _ => none

def evaluate (p : Program) (pred : Option Pred) (inputs : List Rat) (fixed : List (Nat × Fixed))
    (counts : List (Nat × Nat)) : Option C := do
  let st ← p.nodes.zipIdx.foldlM (fun st (n, i) => return st.push (← transfer pred inputs fixed counts st i n))
    (#[] : Array C)
  st.back?

/-- A nonzero finite value. -/
def V.live : V → Bool
  | .exact q => q != 0
  | .signed _ => true
  | .ninf => false

/-- `one q`: every entry is q; `masked q`: the true class's entries are q, every other the mask's -∞; `masked`: the
    true class's, which a witness makes nonempty, are finite nonzero, every other -∞; `nonzero`: every entry is finite
    and the value is not identically zero (nonzero everywhere, or on the true class, which a witness makes nonempty,
    and zero off it); `_`: no law. -/
def verdict (pred : Option Pred) : Option C → String
  | some ⟨.exact q, .exact r⟩ =>
    if q == r then s!"one {q.num}/{q.den}" else if q != 0 && r != 0 then "nonzero" else "_"
  | some ⟨.exact q, .ninf⟩ => s!"masked {q.num}/{q.den}"
  | some ⟨t, f⟩ =>
    if t.live && f.live then "nonzero"
    else if !(t.live && pred.any (·.witness)) then "_"
    else if f == .exact 0 then "nonzero" else if f == .ninf then "masked" else "_"
  | none => "_"

def fixedFact : Parser (Nat × Fixed) := do
  let i ← nat
  match ← token with
  | "value" => return (i, .value (← rat))
  | "positive" => return (i, .positive)
  | "predicate" => return (i, .predicate)
  | t => throw s!"unknown fixed fact {t}"

def run : Parser String := do
  let p ← ScalarApi.program
  let inputs ← repeatP rat p.arity
  let fixed ← repeatP fixedFact (← nat)
  let counts ← repeatP (Prod.mk <$> nat <*> nat) (← nat)
  if !(← get).isEmpty then throw "trailing input"
  let some pred := predicate p fixed | return "_"
  return verdict pred (evaluate p pred inputs fixed counts)

end TensorEngine.Core.Scalar.Onset
