/- Pair projection. Counts remain references to the term's symbolic labels and
   extents. A guaranteed key requires a witness in the actual coordinate space. -/
import TensorEngine.Core.ScalarJet
import TensorEngine.Core.Term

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
  | .weights _ sink => empty || sink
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

/-- The shared normalizer recogniser needs only operand links and label identities. -/
def asRead (n : Node) (ls : List Nat) : Term.Node :=
  match n.op, n.args with
  | .co fn, args => .co ls fn args
  | .red how axes _ _, [a] => .red ls axes a (how == "sum")
  | _, _ => .leaf ls

/-- Beyond the sum rule, require the same maximum subtracted from every logit.
    Otherwise all the exponentials might underflow together. -/
def normalizedRow (prog : Array Node) (ls : Array (List Nat)) (i : Nat) : Option (Nat × Nat × Bool) := do
  let ⟨.co "div", [e, d]⟩ ← prog[i]? | none
  let reads := (prog.zip ls).map fun (n,l) => asRead n l
  let r ← Term.normalizer ⟨#[], reads, i, []⟩ (← reads[i]?)
  let (_, shift) ← exponential prog e
  let maximum ← if r.extra then do
      let ⟨.co "add", [_,b]⟩ ← prog[d]? | none
      let (s, m) ← exponential prog b
      let ⟨.co "max", [mx, slot]⟩ ← prog[shift]? | none
      let ⟨.param _ _, _⟩ ← prog[s]? | none
      guard (s == slot && m == shift)
      pure mx
    else pure shift
  let ⟨.red "max" [j] _ _, [src]⟩ ← prog[maximum]? | none
  guard (j == r.axis && src == r.logits)
  return (r.logits, r.axis, r.extra)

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
  let ⟨.radix, [bc]⟩ ← prog[flat]? | none
  let ⟨.patch, [sel]⟩ ← prog[bc]? | none
  let group ← (← shape[bc]?).broadcast
  let n ← (← shape[sel]?).selection
  return .selected n (some group)

def project (prog : Array Node) (shape : Array Layout) : Option Pair := do
  let n ← prog.back?
  let out ← shape.back?
  if let some (x, k, sink) := normalizedRow prog (shape.map (·.labels)) (prog.size - 1) then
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
    let shifted := match ← prog[b]? with
      | ⟨.param .., _⟩ => true
      | ⟨.patch, [w]⟩ => match prog[w]? with
        | some ⟨.param .., _⟩ => true
        | _ => false
      | _ => false
    if shifted then return .point (← inputAt prog a) .kept .released
    let ⟨.ein, [c,w]⟩ ← prog[b]? | none
    let ⟨.param _ _, _⟩ ← prog[w]? | none
    let .table missing := (← shape[c]?).pred | none
    return .point (← inputAt prog a) .kept (if missing then .lost else .released)
  | ⟨.co fn, [a]⟩ =>
    return .point (← inputAt prog a) .lost (if preservesZero fn then .narrowed else .lost)
  | _ => none

/-- A direct logit or a causal row with key zero. An arbitrary predicate
    could mask the entire row even when every input logit is finite. -/
def plainLogits (prog : Array Node) (x axis : Nat) : Bool :=
  if (inputAt prog x).isSome then true else
  match prog[x]?.bind (maskedInput prog) with
  | some (_, p) => match prog[p]? with
    | some ⟨.relation "<=" k _ 0 0, _⟩ => k == axis
    | _ => false
  | _ => false

/-- A grouped row has a witness because each position shares its own group.
    The final contraction must select that diagonal, not an arbitrary weighted sum. -/
def normalized (prog : Array Node) (ls : Array (List Nat)) : Option (Nat × Nat × Bool) := do
  let n ← prog.back?
  match n with
  | ⟨.ein, [i,d]⟩ =>
    let ⟨.relation "=" k target 0 0, _⟩ ← prog[d]? | none
    let row ← normalizedRow prog ls i
    let (_, test) ← maskedInput prog (← prog[row.1]?)
    let ⟨.relation "=" a b l r, _⟩ ← prog[test]? | none
    guard (a == k && k == row.2.1 && b == target && l == r)
    let out ← ls.back?
    let axes ← ls[i]?
    guard (axes.contains target && !out.contains target && out.contains k)
    guard (axes.all (fun l => l == target || out.contains l) && out.all axes.contains)
    return row
  | _ =>
    let row ← normalizedRow prog ls (prog.size - 1)
    guard (plainLogits prog row.1 row.2.1)
    return row

def rowFact (sink masked empty : Bool) : Fact :=
  let safe := rowSafe masked empty sink
  { safe, range := if safe then { sign := { nn := true }, bounds := some (0,1) } else unknown }

/-- A restriction is either released, passed (possibly with empty rows),
    or retained as unknown. Prefer a lost -infinity over a lost zero. -/
structure Held where
  index : Nat
  masked : Bool
  empty : Bool
  action : Action

inductive Result
  | released
  | pass (index : Nat) (empty : Bool)
  | lost (index : Nat)
  | mixed (index count : Nat)
  deriving BEq

def resolve (xs : List Held) : Result :=
  let remaining := xs.filter (fun x => x.action != .released)
  let lost := remaining.filter (fun x => x.action == .lost)
  match lost.find? (·.masked) <|> lost.head? with
  | some x => .lost x.index
  | none => match remaining with
    | [] => .released
    | [x] => .pass x.index (x.empty || x.action == .narrowed)
    | x :: _ :: ys => .mixed x.index (ys.length + 2)

end TensorEngine.Core.Scalar
