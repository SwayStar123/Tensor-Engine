/- Pair projection. Counts remain references to the term's symbolic labels and
   extents. A guaranteed key requires a witness in the actual coordinate space. -/
import TensorEngine.Core.ScalarJet

namespace TensorEngine.Core.Scalar

inductive Expr
  | q | k
  | count (id : Nat) (positive : Bool)
  | add (a b : Expr)
  | div (a b : Expr)
  | lt (a b : Expr)
  | le (a b : Expr)
  | both (a b : Expr)
  | table (missing : Bool)
  | other
  deriving Inhabited

inductive Guard
  | causal
  | window (count : Nat) (positive : Bool)
  | blocks (size : Nat)
  | selected (count : Nat) (group : Option Nat)
  | unknown
  deriving Inhabited

def guardOf : Expr → Guard
  | .le .k .q => .causal
  | .both (.le .k .q) (.lt .q (.add .k (.count n p))) => .window n p
  | .lt .k (.div .q (.count n _)) => .blocks n
  | _ => .unknown

def Guard.nonempty (own : Bool) : Guard → Bool
  | .causal => true
  | .window _ p => own && p
  | _ => false

def Guard.cap : Guard → List Nat
  | .window n _ => [n]
  | .selected n group => n :: group.toList
  | _ => []

inductive Action
  | kept | narrowed | released | lost
  deriving Inhabited, BEq

inductive Pair
  | plain
  | point (i : Nat) (masked zeros : Action)
  | mask (i : Nat) (guard : Guard)
  | weights (i : Nat) (sink : Bool)
  | weighted (i j : Nat)
  deriving Inhabited

def Pair.action (mask : Bool) : Pair → Action
  | .point _ m z => if mask then m else z
  | .weighted _ _ => if mask then .lost else .released
  | _ => .lost

def Pair.inputs : Pair → List Nat
  | .mask i _ | .point i _ _ => [i]
  | _ => []

/-- A mask's hidden entries become zero under exp. With a sink the divisor
    always has a finite logit, but *ordinary* weights may still all vanish. -/
def Pair.empty (own masked empty : Bool) : Pair → Bool
  | .mask _ g => masked || !(g.nonempty own)
  | .weights _ _ => empty
  | _ => true

def rowSafe (masked empty sink : Bool) : Bool := sink || !masked || !empty

structure Layout where
  labels : List Nat
  keys : List Nat
  queries : List Nat
  pred : Expr := .other
  selection : Option Nat := none
  broadcast : Option Nat := none
  deriving Inhabited

/-- An exponential with a shared shift. -/
def exponential (prog : Array Node) (i : Nat) : Option (Nat × Nat) := do
  let ⟨.co "exp", [arg]⟩ ← prog[i]? | none
  let ⟨.co "sub", [x, shift]⟩ ← prog[arg]? | none
  return (x, shift)

/-- Match a stable normalisation, checking the actual sharing of numerator, sum and max. -/
def normalizedRow (prog : Array Node) (n : Node) : Option (Nat × Nat × Bool) := do
  let ⟨.co "div", [e, d]⟩ := n | none
  let (x, shift) ← exponential prog e
  let (sum, maximum, sink) ← match ← prog[d]? with
    | ⟨.co "add", [a,b]⟩ => do
      let (s, m) ← exponential prog b
      let ⟨.co "max", [mx, slot]⟩ ← prog[shift]? | none
      let ⟨.param _ _, _⟩ ← prog[s]? | none
      guard (s == slot && m == shift)
      pure (a, mx, true)
    | _ => pure (d, shift, false)
  let ⟨.red "sum" [k] _ _, [num]⟩ ← prog[sum]? | none
  let ⟨.red "max" [j] _ _, [src]⟩ ← prog[maximum]? | none
  guard (j == k && src == x && num == e)
  return (x, k, sink)

def inputAt (prog : Array Node) (i : Nat) : Option Nat := do
  let ⟨.input k _, _⟩ ← prog[i]? | none
  return k

def maskedInput (prog : Array Node) (n : Node) : Option (Nat × Nat) := do
  let ⟨.co "where", [cond, x, fill]⟩ := n | none
  let ⟨.mask, _⟩ ← prog[fill]? | none
  return (← inputAt prog x, cond)

def weighted (a b out : Layout) : Bool :=
  match a.keys, a.queries with
  | [k], [q] => b.keys == [k] && b.queries.isEmpty && out.queries == [q] && out.keys.isEmpty &&
      a.labels.all (fun l => l == q || b.labels.contains l) &&
      b.labels.all (fun l => l == k || out.labels.contains l) &&
      out.labels.all (fun l => l == q || b.labels.contains l)
  | _, _ => false

/-- A direct selection, or one expanded over a slot axis and padded with zeros. -/
def selected (prog : Array Node) (shape : Array Layout) (c : Nat) : Option Guard := do
  if let some n := (← shape[c]?).selection then return .selected n none
  let ⟨.patch, [flat]⟩ ← prog[c]? | none
  let ⟨.patch, [bc]⟩ ← prog[flat]? | none
  let ⟨.patch, [sel]⟩ ← prog[bc]? | none
  let group ← (← shape[bc]?).broadcast
  let n ← (← shape[sel]?).selection
  return .selected n (some group)

def project (prog : Array Node) (shape : Array Layout) : Option Pair := do
  let n ← prog.back?
  let out ← shape.back?
  if let some (x, k, sink) := normalizedRow prog n then
    guard (out.keys == [k])
    if let some i := inputAt prog x then return .weights i sink
    let (i, _) ← maskedInput prog (← prog[x]?)
    return .weights i sink
  if let some (i, c) := maskedInput prog n then
    guard (!out.keys.isEmpty)
    let guardShape ← shape[c]?
    let g := (selected prog shape c).getD (guardOf guardShape.pred)
    return .mask i g
  match n with
  | ⟨.ein, [a,b]⟩ =>
    guard (weighted (← shape[a]?) (← shape[b]?) out)
    return .weighted (← inputAt prog a) (← inputAt prog b)
  | ⟨.co "add", [a,b]⟩ =>
    let ⟨.ein, [c,w]⟩ ← prog[b]? | none
    let ⟨.param _ _, _⟩ ← prog[w]? | none
    let .table missing := (← shape[c]?).pred | none
    return .point (← inputAt prog a) .kept (if missing then .lost else .released)
  | ⟨.co fn, [a]⟩ =>
    return .point (← inputAt prog a) .lost (if preservesZero fn then .narrowed else .lost)
  | _ => none

end TensorEngine.Core.Scalar

namespace TensorEngine.Core.Scalar

/-- Row data for a max-shifted softmax. The only possible lack of a unit summand is
    an all-masked row, when no finite sink is present. -/
def normalized (prog : Array Node) : Option (Nat × Nat × Bool) := do
  let n ← prog.back?
  match n with
  | ⟨.ein, [i,_]⟩ => normalizedRow prog (← prog[i]?)
  | _ => normalizedRow prog n

def rowFact (sink masked empty : Bool) : Fact :=
  let safe := rowSafe masked empty sink
  { safe, range := { sign := { nn := true }, finite := safe, bounds := some (0,1) } }

end TensorEngine.Core.Scalar
