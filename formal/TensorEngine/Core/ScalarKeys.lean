/- Pair projection. Counts remain references to the term's symbolic labels and
   extents. A guaranteed key requires a witness in the actual coordinate space. -/
import TensorEngine.Core.ScalarTerm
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
  deriving Inhabited, BEq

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
  samples : List Rat := []
  motion : String := "_"
  physicalKey : Option Nat := none
  rename : Option (Nat × List Nat) := none
  deriving Inhabited

/-- Visibility of the diagonal, conditional on both coordinates existing. -/
def Guard.diagonal : Guard → Option Bool
  | .causal => some true
  | .window _ true => some true
  | .blocks _ => some false
  | _ => none

/-- Finite multiplier evidence. Nonzero need not mean one sign across entries. -/
structure Gain where
  pos : Bool
  neg : Bool
  nz : Bool
  deriving Inhabited

def Gain.ofSamples (xs : List Rat) : Option Gain :=
  if xs.isEmpty then none else
    some ⟨xs.all (0 < ·), xs.all (· < 0), xs.all (· != 0)⟩

def Gain.compose (a b : Gain) : Gain :=
  ⟨(a.pos && b.pos) || (a.neg && b.neg), (a.pos && b.neg) || (a.neg && b.pos), a.nz && b.nz⟩

def Gain.action (a : Gain) (masked : Bool) : Action :=
  if masked then if a.pos then .kept else .lost
  else if a.nz then .kept else .narrowed

def shiftAction (xs : List Rat) (masked : Bool) : Action :=
  if xs.isEmpty then .lost
  else if masked || xs.all (· == 0) then .kept
  else if xs.all (· != 0) then .released else .lost

inductive Hidden
  | source
  | scaled (gain : Gain)
  | shifted (samples : List Rat)
  | sum
  | reduced
  | other
  deriving Inhabited

def Hidden.action (h : Hidden) (masked : Bool) : Action :=
  match h with
  | .source => .kept
  | .scaled g => g.action masked
  | .shifted xs => shiftAction xs masked
  | .sum => if masked then .kept else .released
  | .reduced => if masked then .lost else .released
  | .other => .lost

def Hidden.scale (h : Hidden) (g : Gain) : Hidden :=
  match h with
  | .source => .scaled g
  | .scaled a => .scaled (a.compose g)
  | .reduced => .reduced
  | _ => .other

/-- Follow the value path, not every subterm: a multiplier inside a normalizer is not a scaling. -/
def hiddenStep (p : Array Node) (s : Array Layout) (st : Array Hidden) (n : Node) (l : Layout) : Hidden := Id.run do
  let get := fun i : Nat => st[i]?.getD .other
  let shape := fun i : Nat => s[i]?.getD default
  match n with
  | ⟨.input .., _⟩ => return .source
  | ⟨.stop, [a]⟩ => return get a
  | ⟨.red _ axes .., [a]⟩ =>
    if (shape a).physicalKey.any axes.contains then return .reduced
  | ⟨.copy, [a]⟩ | ⟨.radix, [a]⟩ | ⟨.patch, [a]⟩ =>
    if l.motion == "broadcast" then
      if let .reduced := get a then return .reduced
    if l.motion == "feature" then return get a
  | ⟨.co "add", [a,b]⟩ =>
    if let .source := get a then
      if let .source := get b then return .sum
      return .shifted (shape b).samples
  | ⟨.co "mul", [a,b]⟩ | ⟨.co "div", [a,b]⟩ | ⟨.sharedMul, [a,b]⟩ =>
    let div := match n.op with | .co "div" => true | _ => false
    if let some g := Gain.ofSamples (shape b).samples then
      if !div || g.nz then return (get a).scale g
    if !div then
      match p[b]? with
      | some ⟨.input .., _⟩ | some ⟨.param .., _⟩ | some ⟨.draw, _⟩ =>
        return (get a).scale ⟨false,false,false⟩
      | some ⟨.leaf .., _⟩ =>
        if let .reduced := get a then return .reduced
      | _ => pure ()
  | _ => pure ()
  return .other

def hidden (p : Program) (s : List Layout) : Hidden :=
  let ns := p.nodes.toArray
  let ls := s.toArray
  let st := (p.nodes.zip s).foldl (fun st (n,l) => st.push (hiddenStep ns ls st n l)) #[]
  st.back?.getD .other

/-- A key join has a witness in any one part. A query join needs every part.
    Overlapping supports in a sum additionally need noncancellation. -/
def unionEmpty (alongKeys add : Bool) (parts : List (Bool × Bool × Bool)) : Bool :=
  if alongKeys then parts.all (·.1) ||
    (add && !(parts.all (·.2.1) || parts.all (·.2.2)))
  else parts.any (·.1)

/-- A `stop` node is its operand's value: only gradients tell them apart. -/
def unstop (prog : Array Node) (i : Nat) : Nat :=
  match prog[i]? with
  | some ⟨.stop, [a]⟩ => a
  | _ => i

/-- A logit minus a shared shift. -/
def shifted (prog : Array Node) (a : Nat) : Option (Nat × Nat) := do
  let ⟨.co "sub", [x, shift]⟩ ← prog[a]? | none
  return (x, unstop prog shift)

/-- An exponential with a shared shift. -/
def exponential (prog : Array Node) (i : Nat) : Option (Nat × Nat) := do
  let ⟨.co "exp", [arg]⟩ ← prog[i]? | none
  shifted prog arg

/-- The shared normalizer recogniser needs only operand links and label identities. -/
def asRead (n : Node) (ls : List Nat) : Term.Node :=
  match n.op, n.args with
  | .co fn, args => .co ls fn args
  | .red how axes _ _ _ _, [a] => .red ls axes a (how == "sum")
  | _, _ => .leaf ls

def readNodes (prog : Array Node) (ls : Array (List Nat)) :=
  (prog.zip ls).map fun (n,l) => asRead n l

/-- A factor of a product: the exponential of a node, or a node's inverse. -/
inductive Factor
  | exp (a : Nat)
  | inv (d : Nat)

/-- `d⁻¹`, spelled as a reciprocal or a power by the literal −1. -/
def inverse (prog : Array Node) (i : Nat) : Option Nat :=
  match prog[i]? with
  | some ⟨.co "reciprocal", [d]⟩ => some d
  | some ⟨.co "pow", [d, c]⟩ => match prog[c]? with
    | some ⟨.const q, []⟩ => if q = -1 then some d else none
    | _ => none
  | _ => none

/-- A node read as a product of factors through the kernel laws: x * y, x / d = x * d⁻¹ and
    exp (a - log d) = exp a * d⁻¹. Anything else is not a product of exponentials and inverses. -/
def productFactors (prog : Array Node) : Nat → Nat → Option (List Factor)
  | 0, _ => none
  | fuel + 1, i => match prog[i]? with
    | some ⟨.co "mul", [x, y]⟩ => do return (← productFactors prog fuel x) ++ (← productFactors prog fuel y)
    | some ⟨.co "div", [x, d]⟩ => do return (← productFactors prog fuel x) ++ [.inv d]
    | some ⟨.co "exp", [u]⟩ => match prog[u]? with
      | some ⟨.co "sub", [a, l]⟩ => match prog[l]? with
        | some ⟨.co "log", [d]⟩ => some [.exp a, .inv d]
        | _ => some [.exp u]
      | _ => some [.exp u]
    | _ => (inverse prog i).map ([.inv ·])

/-- A node `productFactors` reads as an inverse factor: a division, an inverse, or exp (a - log d). -/
def divides (prog : Array Node) (i : Nat) : Bool :=
  match prog[i]? with
  | some ⟨.co "div", _⟩ => true
  | some ⟨.co "exp", [u]⟩ => match prog[u]? with
    | some ⟨.co "sub", [_, l]⟩ => match prog[l]? with
      | some ⟨.co "log", _⟩ => true
      | _ => false
    | _ => false
  | _ => (inverse prog i).isSome

/-- One exponential over one denominator, in either order. -/
def quotient (prog : Array Node) (i : Nat) : Option (Nat × Nat) :=
  match productFactors prog prog.size i with
  | some [.exp a, .inv d] | some [.inv d, .exp a] => some (a, d)
  | _ => none

/-- The summed exponentials (and an optional sink's) that the weight's denominator reads. -/
def denominator (prog : Array Node) (d : Nat) : Option (Nat × Bool) :=
  match prog[d]? with
  | some ⟨.co "add", [s, b]⟩ => (exponential prog b).map fun _ => (s, true)
  | _ => some (d, false)

/-- A weight equal, by the kernel laws, to exp (x - m) / (Σ_k exp (x - m) [+ exp (s - m)]).
    Beyond the sum rule, require the same maximum subtracted from every logit.
    Otherwise all the exponentials might underflow together. -/
def rowAt (prog : Array Node) (reads : Array Term.Node) (i : Nat) : Option (Nat × Nat × Bool) := do
  let (a, d) ← quotient prog i
  let (x, shift) ← shifted prog a
  let (total, extra) ← denominator prog d
  let ⟨.red "sum" [k] _ _ 1 true, [e]⟩ ← prog[total]? | none
  let (y, m) ← exponential prog e
  guard (y == x && m == shift && (← reads[e]?).labels.contains k)
  guard (!(← reads[shift]?).labels.contains k && !(← reads[d]?).labels.contains k)
  let maximum ← if extra then do
      let ⟨.co "add", [_,b]⟩ ← prog[d]? | none
      let (s, m) ← exponential prog b
      let ⟨.co "max", [mx, slot]⟩ ← prog[shift]? | none
      let ⟨.param _ _, _⟩ ← prog[s]? | none
      guard (s == slot && m == shift)
      pure mx
    else pure shift
  let ⟨.red "max" [j] _ _ 1 true, [src]⟩ ← prog[maximum]? | none
  guard (j == k && src == x)
  return (x, k, extra)

/-- The summed exponential and the denominator of a row's weight: by `rowAt`'s links, the weight is their quotient. -/
def rowParts (prog : Array Node) (i : Nat) : Option (Nat × Nat) := do
  let (_, d) ← quotient prog i
  let (total, _) ← denominator prog d
  let ⟨.red _ _ _ _ _ _, [e]⟩ ← prog[total]? | none
  return (e, d)

def normalizedRow (prog : Array Node) (ls : Array (List Nat)) (i : Nat) : Option (Nat × Nat × Bool) :=
  rowAt prog (readNodes prog ls) i

def inputAt (prog : Array Node) (i : Nat) : Option Nat := do
  let ⟨.input k _, _⟩ ← prog[i]? | none
  return k

def maskedInput (prog : Array Node) (n : Node) : Option (Nat × Nat) := do
  let ⟨.co "where", [cond, x, fill]⟩ := n | none
  let ⟨.mask, _⟩ ← prog[fill]? | none
  return (← inputAt prog x, cond)

def weighted (a b out : Layout) : Bool :=
  match a.keys, a.queries with
  | [k], q :: shared => b.keys == [k] && b.queries == shared && out.queries == a.queries &&
      out.keys.isEmpty &&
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
    let ⟨.param _ _, _⟩ ← prog[w]? | none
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

/-- The row weight a normalised program or a weighted sum ends in: an einsum's first operand, else the last node. -/
def weightOf (ns : Array Node) : Nat :=
  match ns.back? with
  | some ⟨.ein, [i, _]⟩ => i
  | _ => ns.size - 1

/-- A row weight and its scores, if the program ends in a normalised row or a weighted sum of one. -/
def rowSkip (ns : Array Node) (ls : Array (List Nat)) : Option (Nat × Nat) :=
  (normalizedRow ns ls (weightOf ns)).map fun r => (weightOf ns, r.1)

/-- Safe: every node passes its own guard (`divisorsSafe`), a row weight's computation by its row. Dominated: some
    node anywhere is set by its epsilon. -/
def analyze (p : Program) (env : Env) (masked empty : Bool) : Summary :=
  let ns := p.nodes.toArray
  let st := facts env p.nodes
  let dominated := anyDominated st
  if let some (_, _, sink) := normalized ns p.labels then
    let row := rowFact sink masked empty
    ⟨{ row with safe := row.safe && divisorsSafe env st p.nodes (rowSkip ns p.labels), dominated }, false⟩
  else
    let root := st.back?.getD top
    let result := match ns.back? with
      | some ⟨.ein, [weights, data]⟩ =>
        match normalizedRow ns p.labels weights with
        | some (scores, _, _) =>
          let logits := atNode st scores
          let values := atNode st data
          let ok := logits.safe && logits.range.finite && values.safe && values.range.finite &&
            divisorsSafe env st p.nodes (some (weights, scores))
          { root with safe := ok, range := unknown }
        | none => { root with safe := root.safe && divisorsSafe env st p.nodes none }
      | _ => { root with safe := root.safe && divisorsSafe env st p.nodes none }
    ⟨{ result with dominated }, keeps p.arity p.labels p.nodes⟩

/-- The same label can survive a layout step, or a new column label
    can read its position in one or more old keys. -/
def retained (shapes : List Layout) : List Nat :=
  shapes.foldr (fun l keys => match l.rename with
    | some (k, fromKeys) => if keys.contains k then fromKeys ++ keys else keys
    | none => keys) (shapes.getLast?.map (·.keys) |>.getD [])

structure KeyReply where
  pair : Pair
  empty : Bool
  kept : List Nat
  axes : List Nat
  extra : Hidden

def KeyReply.action (r : KeyReply) (masked : Bool) : Action :=
  match r.pair with
  | .plain | .unknown => r.extra.action masked
  | _ => r.pair.action masked

/-- A mask, an unsupported op or a division in any spelling may hide a row the projection does not read. -/
def hidesRow (p : Program) : Bool :=
  p.nodes.any (fun n => match n.op with | .mask | .unsupported => true | _ => false) ||
    (List.range p.nodes.length).any (divides p.nodes.toArray)

def keyReply (p : Program) (shapes : List Layout) (own masked empty : Bool) : KeyReply :=
  let pair := (project p.nodes.toArray shapes.toArray).getD (if hidesRow p then .unknown else .plain)
  let axes := match pair with
    | .weighted .. => shapes[(p.nodes.getLast?.getD default).args.headD 0]?.getD default
    | _ => shapes.getLast?.getD default
  ⟨pair, pair.empty own masked empty, retained shapes, axes.keys.take 1 ++ axes.queries.take 1, hidden p shapes⟩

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
