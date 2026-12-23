/- Exact-real intervals for the valued DAG. Unlike Scalar.Range's rounded floors, an
   open endpoint here need not be uniformly separated from the image. -/
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Term

/-- A lower bound, possibly strict. Upper bounds are lower bounds on the negated entry. -/
abbrev Bound := Option (Rat × Bool)

/-- Widen before repeated squaring on a shared DAG can produce exponential bit sizes. -/
def fits (q : Rat) : Bool := q.num.natAbs.log2 ≤ 2048 && q.den.log2 ≤ 2048

namespace Bound

def closed (a : Rat) : Bound := some (a, false)
def strict (a : Rat) : Bound := some (a, true)
def nn (a : Bound) := a.any fun p => decide (0 ≤ p.1)
def pos (a : Bound) := a.any fun p => decide (0 < p.1 ∨ (0 = p.1 ∧ p.2))

def limit (a : Bound) : Bound :=
  match a with
  | none => none
  | some (l,_) => if fits l then a else if 0 < l then strict 0 else none

def plus (a b : Bound) : Bound := do
  let (l,s) ← a
  let (r,t) ← b
  return (l+r, s || t)

def weaker (a b : Bound) : Bound := do
  let (l,s) ← a
  let (r,t) ← b
  return (min l r, s && t)

/-- Product of two nonnegative lower bounds. A strict factor cannot
    exclude equality when the other factor can be zero. -/
def times (l : Rat) (s : Bool) (r : Rat) (t : Bool) : Bound :=
  some (l*r, (s && (t || r != 0)) || (t && l != 0))

end Bound

structure Span where
  lo : Bound := none
  hi : Bound := none
  deriving Inhabited

namespace Span

def point (x : Rat) : Span := ⟨(Bound.closed x).limit, (Bound.closed (-x)).limit⟩
def neg (a : Span) : Span := ⟨a.hi, a.lo⟩
def add (a b : Span) : Span := ⟨(a.lo.plus b.lo).limit, (a.hi.plus b.hi).limit⟩

/-- Lower bound on xy in the half-box x ≥ 0. -/
def half (a : Span) (b : Bound) : Bound := do
  let (r,t) ← b
  if 0 ≤ r then
    match a.lo with
    | some (l,s) => Bound.times (max l 0) (s && decide (0 ≤ l)) r t
    | none => Bound.times 0 false r t
  else
    let (u,s) ← a.hi
    return (u * (-r), s || (t && decide (u < 0)))

def lower (a b : Span) : Bound :=
  if a.lo.nn then a.half b.lo
  else if a.hi.nn then a.neg.half b.hi
  else (a.half b.lo).weaker (a.neg.half b.hi)

def zero (a : Span) := a.lo.nn && a.hi.nn

def mul (a b : Span) : Span :=
  if a.zero || b.zero then point 0 else ⟨(a.lower b).limit, (a.lower b.neg).limit⟩

def invPos (a : Span) : Span :=
  let lo := match a.hi with
    | none => Bound.strict 0
    | some (u,s) => some (1 / (-u),s)
  let hi := a.lo.bind fun (l,s) => if 0 < l then some (-(1 / l),s) else none
  ⟨lo, hi⟩

def div (a b : Span) : Span :=
  if b.lo.pos then a.mul b.invPos
  else if b.hi.pos then a.neg.mul b.neg.invPos
  else {}

def nonneg : Span := {lo := Bound.closed 0}

def unary : Fn → Span → Span
  | .identity, x => x
  | .neg, x => x.neg
  | .sigmoid, _ => ⟨Bound.strict 0, Bound.strict (-1)⟩
  | .tanh, _ => ⟨Bound.strict (-1), Bound.strict (-1)⟩
  | .exp, x => ⟨Bound.strict 0, if x.hi.nn then Bound.closed (-1) else none⟩
  | .sin, _ | .cos, _ => ⟨Bound.closed (-1), Bound.closed (-1)⟩
  | .relu, _ | .abs, _ | .sqrt, _ | .rsqrt, _ => nonneg
  | .sq, x => if x.lo.nn || x.hi.nn then x.mul x else { x.mul x with lo := Bound.closed 0 }
  | _, _ => {}

end Span

/-- `f (g y) = y` on the range `b` of `y`. -/
def Fn.undoes : Fn → Fn → Span → Bool
  | .exp, .log, b => b.lo.pos
  | .log, .exp, _ => true
  | _, _, _ => false

namespace Span

def binary (f : Fn) (a b : Span) (dominated : Bool) : Span :=
  match f with
  | .add => a.add b
  | .sub =>
    let d := a.add b.neg
    if dominated && !d.hi.nn then { d with hi := Bound.closed 0 } else d
  | .mul => a.mul b
  | .div => a.div b
  | _ => {}

/-- Unknown positive extents give at least one summand. -/
def total (a : Span) (n : Option Nat) : Span :=
  a.mul (n.elim {lo := Bound.closed 1} fun k => point k)

end Span

namespace Valued

/-- On the row wire an unwitnessed literal is a leaf with no value source, never a free real. -/
def rowReady (t : Valued) : Bool :=
  t.vals.size == t.term.nodes.size && (List.range t.term.nodes.size).all t.nodeOk

def extent (t : Valued) (l : Nat) : Option Nat :=
  match (labelOf t.term l).extent with
  | .lit n => some n.toNat
  | _ => none

def cardinal (t : Valued) (ls : List Nat) : Option Nat :=
  (ls.mapM t.extent).map List.prod

/-- `u / Σ_ls u` over a nonempty list of labels: the shape of a normalized measure, before its positive mass. -/
def massOf (t : Valued) (n : Nat) : Option (Nat × List Nat) := do
  let .co _ name [a,b] := t.nd n | none
  let some .div := Fn.ofName name | none
  let .red _ over u _ := t.nd b | none
  let .how .sum := t.val b | none
  if u = a ∧ over ≠ [] then some (a, over) else none

/-- A normalized measure summed over its own labels is exactly 1 where its numerator is positive. -/
def sumSpan (t : Valued) (r : Nat → Span) (over : List Nat) (a : Nat) : Span :=
  match t.massOf a with
  | some (u, ls) => if ls == over && (r u).lo.pos then .point 1 else (r a).total (t.cardinal over)
  | none => (r a).total (t.cardinal over)

/-- An inverse pair keeps its argument's range: `exp (log y) = y` for `y > 0`, `log (exp y) = y`. -/
def unarySpan (t : Valued) (r : Nat → Span) (f : Fn) (a : Nat) : Span :=
  match t.nd a with
  | .co _ name [b] => if (Fn.ofName name).any (Fn.undoes f · (r b)) then r b else .unary f (r a)
  | _ => .unary f (r a)

structure Enclosure where
  span : Span := {}
  /-- This entry dominates the corresponding entry of the named node. -/
  above : Option Nat := none
  deriving Inhabited

def enclose (t : Valued) (get : Nat → Enclosure) (n : Nat) : Enclosure :=
  let r := fun i => (get i).span
  match t.nd n with
  | .leaf _ => match t.val n with
    | .lit q => {span := .point q}
    | _ => {}
  | .co _ name args =>
    match Fn.ofName name, args with
    | some f, [a] => {span := t.unarySpan r f a}
    | some f, [a,b] => {span := .binary f (r a) (r b) ((get b).above == some a)}
    | _, _ => {}
  | .red _ over a _ =>
    match t.val n with
    | .how .sum => {span := t.sumSpan r over a}
    | .how .mean => {span := r a}
    | .how .max => ⟨r a, some a⟩
    | _ => {}
  | .ein ls args =>
    let p := args.foldr (fun a z => (r a).mul z) (Span.point 1)
    {span := p.total (t.cardinal (t.summed ls args))}
  | .stop _ a => get a
  | _ => {}

def ranges (t : Valued) := scan {} t.enclose t.term.nodes.size

def rangeAt (t : Valued) (n : Nat) := (t.ranges.getD n {}).span

/-- Domain on the original wire, before interpreting any totalized real operations. -/
def domain (t : Valued) (rs : Array Enclosure) (n : Nat) : Bool :=
  let r := fun i => (rs.getD i {}).span
  match t.nd n with
  | .co _ name args =>
    match Fn.ofName name, args with
    | some .log, [a] | some .rsqrt, [a] => (r a).lo.pos
    | some .sqrt, [a] => (r a).lo.nn
    | some .div, [_,b] => (r b).lo.pos || (r b).hi.pos
    | _, _ => true
  | _ => true

end Valued
end TensorEngine.Core.Term
