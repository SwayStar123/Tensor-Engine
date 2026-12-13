/- Pair projection. Counts remain references to the term's symbolic labels and
   extents. A guaranteed key requires a witness in the actual coordinate space. -/
import TensorEngine.Core.ScalarJet
import TensorEngine.Core.Term

namespace TensorEngine.Core.Scalar

inductive Expr
  | coord (id : Nat)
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

def guardOf (key query : Nat) : Expr → Guard
  | .le (.coord k) (.coord q) =>
    if k == key && q == query then .causal else .unknown
  | .both (.le (.coord k) (.coord q)) (.lt (.coord u) (.add (.coord v) (.count n p))) =>
    if k == key && q == query && k == v && q == u then .window n p else .unknown
  | .lt (.coord k) (.div (.coord q) (.count n _)) =>
    if k == key && q == query then .blocks n else .unknown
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
  deriving Inhabited, DecidableEq

inductive Pair
  | plain | unknown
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
  broadcast : Option (Nat × Nat) := none
  radix : Option (Nat × Nat × Nat) := none
  pad : Option (Nat × Nat × Nat) := none
  rename : Option (Nat × List Nat) := none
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
  | .red how axes _ _ _ _, [a] => .red ls axes a (how == "sum")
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
      let ⟨.param .., _⟩ ← prog[s]? | none
      guard (s == slot && m == shift)
      pure mx
    else pure shift
  let ⟨.red "sum" _ _ _ 1 true, _⟩ ← prog[r.total]? | none
  let ⟨.red "max" [j] _ _ 1 true, [src]⟩ ← prog[maximum]? | none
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
def selected (prog : Array Node) (shape : Array Layout) (c key : Nat) : Option Guard := do
  if let some n := (← shape[c]?).selection then
    let ⟨.partialSel axis, _⟩ ← prog[c]? | none
    guard (axis == key)
    return .selected n none
  let ⟨.patch, [flat]⟩ ← prog[c]? | none
  let ⟨.radix, [bc]⟩ ← prog[flat]? | none
  let ⟨.patch, [sel]⟩ ← prog[bc]? | none
  let ⟨.partialSel axis, _⟩ ← prog[sel]? | none
  let (complete, column, r) ← (← shape[c]?).pad
  let (g, slot, merged) ← (← shape[flat]?).radix
  let (added, width) ← (← shape[bc]?).broadcast
  guard (axis == g && slot == added && merged == complete && column == key && r == width)
  return .selected (← (← shape[sel]?).selection) (some width)

/-- A direct logit or a causal row with key zero. An arbitrary predicate
    could mask the entire row even when every input logit is finite. -/
def plainLogits (prog : Array Node) (x axis : Nat) : Bool :=
  if (inputAt prog x).isSome then true else
  match prog[x]?.bind (maskedInput prog) with
  | some (_, p) => match prog[p]? with
    | some ⟨.relation "<=" k _ 0 0, _⟩ => k == axis
    | _ => false
  | _ => false

def project (prog : Array Node) (shape : Array Layout) : Option Pair := do
  let n ← prog.back?
  let out ← shape.back?
  if let some (x, k, sink) := normalizedRow prog (shape.map (·.labels)) (prog.size - 1) then
    guard (out.keys == [k] && plainLogits prog x k)
    if let some i := inputAt prog x then return .weights i sink
    let (i, _) ← maskedInput prog (← prog[x]?)
    return .weights i sink
  if let some (i, c) := maskedInput prog n then
    let [key] := out.keys | none
    let query :: _ := out.queries | none
    let guardShape ← shape[c]?
    let g := (selected prog shape c key).getD (guardOf key query guardShape.pred)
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
    let ⟨.param .., _⟩ ← prog[w]? | none
    let .table missing := (← shape[c]?).pred | none
    return .point (← inputAt prog a) .kept (if missing then .lost else .released)
  | ⟨.co fn, [a]⟩ =>
    return .point (← inputAt prog a) .lost (if preservesZero fn then .narrowed else .lost)
  | _ => none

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

/-- The issued scalar facts, including the guarded row shortcut. -/
structure Summary where
  value : Fact
  entries : Bool

def analyze (p : Program) (env : Env) (masked empty : Bool) : Summary :=
  let ns := p.nodes.toArray
  if let some (_, _, sink) := normalized ns p.labels then
    ⟨rowFact sink masked empty, false⟩
  else
    let st := facts env p.nodes
    let root := st.back?.getD top
    let result := match ns.back? with
      | some ⟨.ein, [weights, data]⟩ =>
        match normalizedRow ns p.labels weights with
        | some (scores, _, _) =>
          let logits := atNode st scores
          let values := atNode st data
          let ok := logits.safe && logits.range.finite && values.safe && values.range.finite
          { root with safe := ok, range := unknown }
        | none => root
      | _ => root
    ⟨result, keeps p.arity p.labels p.nodes⟩

/-- The same label can survive a layout step, or a new column label
    can read its position in one or more old keys. -/
def retained (shapes : List Layout) : List Nat :=
  shapes.foldr (fun l keys => match l.rename with
    | some (k, fromKeys) => if keys.contains k then fromKeys ++ keys else keys
    | none => keys) (shapes.getLast?.map (·.keys) |>.getD [])

/-- How a held entry can reach this node. Distinguish a free parameter from a
    finite nonzero constant: only the latter preserves a visible zero set. -/
inductive Flow
  | source
  | fixed (positive nonzero zero : Bool)
  | free
  | times (mask zero : Action)
  | shift (zero : Action)
  | union
  | splice (key : Bool)
  | reduced
  | lost
  deriving Inhabited, DecidableEq

def Flow.after (held : Bool) : Flow → Action
  | .source => .kept
  | .times m z => if held then m else z
  | .shift z => if held then .kept else z
  | .union => if held then .kept else .released
  | .reduced => if held then .lost else .released
  | _ => .lost

def Flow.scale (f : Flow) (positive nonzero : Bool) : Flow :=
  match f with
  | .source | .times .. =>
    .times (if positive then f.after true else .lost)
      (if nonzero then f.after false else .narrowed)
  | .reduced => .reduced
  | _ => .lost

def Flow.timesBy (x y : Flow) : Flow :=
  match x, y with
  | .fixed p n _, t | t, .fixed p n _ => t.scale p n
  | .free, t | t, .free => t.scale false false
  | .source, .source => .times .lost .narrowed
  | _, _ => .lost

def Flow.add (x y : Flow) : Flow :=
  match x, y with
  | .source, .source => .union
  | .source, .fixed _ n z | .fixed _ n z, .source =>
    if z then .shift .kept else if n then .shift .released else .lost
  | _, _ => .lost

def samePairs (a b : Layout) : Bool :=
  let axes := a.queries ++ a.keys
  a.queries == b.queries && a.keys == b.keys &&
    axes.all (fun l => a.labels.idxOf l == b.labels.idxOf l) &&
    !b.rename.any (fun (l,_) => axes.contains l)

def advance (shapes : Array Layout) (st : Array Flow) (n : Node) : Flow :=
  let get := fun (i : Nat) => st[i]?.getD Flow.lost
  let i := n.args.getD 0 st.size
  let j := n.args.getD 1 st.size
  let x := get i
  let y := get j
  let src := shapes[i]?.getD default
  let out := shapes[st.size]?.getD default
  match n.op with
  | .input .. => .source
  | .param .. => .free
  | .leaf r => .fixed r.sign.pos r.sign.nonzero (r.sign.nn && r.sign.np)
  | .const q => .fixed (decide (0 < q)) (q != 0) (q == 0)
  | .stop => x
  | .copy | .patch | .radix => if samePairs src out then x else .lost
  | .co "mul" | .sharedMul => x.timesBy y
  | .co "add" => x.add y
  | .co "div" =>
    match y with
    | .fixed p true _ => x.scale p true
    | _ => .lost
  | .cat =>
    match out.rename with
    | some (l, _) =>
      if n.args.all (fun a => get a == .source) && (out.keys.contains l || out.queries.contains l)
      then .splice (out.keys.contains l) else .lost
    | _ => .lost
  | .red _ axes .. =>
    if x == .source && src.keys.any axes.contains && out.keys.isEmpty then .reduced else .lost
  | _ => .lost

def flows (s : Array Layout) (ns : List Node) : Array Flow :=
  ns.foldl (fun st n => st.push (advance s st n)) #[]

def Flow.tag : Flow → String
  | .splice true => "keys"
  | .splice false => "queries"
  | .union => "union"
  | _ => "_"

structure KeyReply where
  flow : Flow
  pair : Pair
  empty : Bool
  kept : List Nat
  axes : List Nat

/-- A quotient by a certified nonzero fixed operand is a scale, not a mask. -/
def mayHide (ns : List Node) (f : Flow) : Bool :=
  let scaled := match f with
    | .times .. => true
    | _ => false
  ns.any fun n => match n.op with
    | .mask | .unsupported => true
    | .co "div" => !scaled
    | _ => false

def keyReply (p : Program) (shapes : List Layout) (own masked empty : Bool) : KeyReply :=
  let flow := (flows shapes.toArray p.nodes).back?.getD .lost
  let pair := (project p.nodes.toArray shapes.toArray).getD (if mayHide p.nodes flow then .unknown else .plain)
  let axes := match pair with
    | .weighted .. => shapes[(p.nodes.getLast?.getD default).args.headD 0]?.getD default
    | _ => shapes.getLast?.getD default
  ⟨flow, pair, pair.empty own masked empty, retained shapes, axes.keys.take 1 ++ axes.queries.take 1⟩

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
  let danger := remaining.find? (·.masked)
  match lost.head? with
  | some x => .lost (danger.getD x).index
  | none => match remaining with
    | [] => .released
    | [x] => .pass x.index (x.empty || x.action == .narrowed)
    | x :: _ :: ys => .mixed (danger.getD x).index (ys.length + 2)

end TensorEngine.Core.Scalar
