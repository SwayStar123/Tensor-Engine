/- A reverse reachability pass. Nodes and source slots have disjoint mark
   ranges, so even a many-input DAG costs one visit per node and edge. -/
import TensorEngine.Core.ScalarKeys

namespace TensorEngine.Core.Scalar

def sourceSlots (n : Node) : List Nat :=
  match n.op with
  | .input k _ | .param k _ => [k]
  | _ => []

def marked (a : Array Bool) (i : Nat) := a[i]?.getD true

def traceRow (base : Nat) (cut : Option Nat) (ns : List Node) (seed : Array Bool) :=
  ns.zipIdx.foldr (fun (n,i) st =>
    if marked st i && cut != some i then
      (n.args ++ (sourceSlots n).map (base + ·)).foldl (fun a j => a.setIfInBounds j true) st
    else st) seed

def rowSlots (p : Program) (root : Nat) (cut : Option Nat) : Array Bool :=
  let n := p.nodes.length
  let st := traceRow n cut p.nodes ((Array.replicate (n+p.arity+1) false).setIfInBounds root true)
  (Array.range (p.arity+1)).map fun j => marked st (n+j)

/-- An entry axis inserted by broadcasting in an initial fold. Slots whose
    tensor is used as a fold state are supplied separately: they can grow. -/
structure Insert where
  slot : Nat
  axis : Nat
  step : Nat
  state : Nat
  extent : Nat
  deriving Inhabited

structure Sizes where
  fixed : List (Nat × Nat)
  starts : List Insert
  states : List Nat

def singletonAxis (e : Sizes) (k : Nat) :=
  e.fixed.contains (k,1) || e.starts.any fun a =>
    a.axis == k && a.step == a.state && a.extent == 1 && !e.states.contains a.slot

structure RowSite where
  weight : Nat
  scores : Nat
  axes : List Nat
  sink : Bool

def rowSite (p : Program) : Option RowSite := do
  let ns := p.nodes.toArray
  let reads := readNodes ns p.labels
  let [r] := (List.range ns.size).filterMap (fun i => do
    let (s,k,b) ← rowAt ns reads i
    return RowSite.mk i s k b) | none
  return r

def rowCut (r : RowSite) (e : Sizes) :=
  if r.axes.all (singletonAxis e) && !r.sink then some r.weight else none

structure RowReply where
  site : RowSite
  used : Array Bool
  flat : Array Bool
  direct : Option Nat
  ordered : Bool
  parts : Option (Nat × Nat)
  shift : Bool

def directInput (p : Program) (r : RowSite) : Option Nat := do
  let ns := p.nodes.toArray
  let (s,k,_) ← normalized ns p.labels
  guard (s == r.scores && k == r.axes)
  inputAt ns s <|> ((ns[s]?.bind (maskedInput ns)).map Prod.fst)

def rowReply (p : Program) (e : Sizes) (varies : List Nat) : Option RowReply := do
  let r ← rowSite p
  let ns := p.nodes.toArray
  let used := rowSlots p r.scores none
  let live := rowSlots p (ns.size-1) (rowCut r e)
  let flat := (Array.range (p.arity+1)).map fun j => marked used j && !marked live j
  let direct := directInput p r
  let ordered := direct.isSome && r.weight == ns.size-1 && (inputAt ns r.scores).isSome && p.arity == 1
  -- Adding a broadcast to the logits leaves the row unchanged if it reads no varying row coordinate.
  let shift := !r.sink && r.axes.all fun k => !varies.contains k || singletonAxis e k
  return ⟨r, used, flat, direct, ordered, rowParts ns r.weight, shift⟩

/-- The real-valued source identity used before binding an execution kernel. A bare quotient
    need not have a safe floating divisor; it is lowered to a guarded, shifted row, never run bare. -/
def sourceAt (ns : Array Node) (reads : Array Term.Node) (i : Nat) : Option (Nat × List Nat) :=
  match rowAt ns reads i with
  | some (s,k,false) => some (s,k)
  | _ => do
    let (a,d) ← quotient ns i
    let ⟨.red "sum" k _ _ 1 true, [e]⟩ ← ns[d]? | none
    let ⟨.co "exp", [x]⟩ ← ns[e]? | none
    guard (a == x && !k.isEmpty)
    return (x,k)

/-- The feature coordinates on which an invisible additive shift may depend.
    `limit []` admits a scalar, `unknown` does not. -/
inductive Broadcast
  | free
  | limit (axes : List Nat)
  | unknown

def Broadcast.meet : Broadcast → Broadcast → Broadcast
  | .unknown, _ | _, .unknown => .unknown
  | .free, s | s, .free => s
  | .limit a, .limit b => .limit (a.filter b.contains)

def Broadcast.accepts (varies : List Nat) : Broadcast → Bool
  | .unknown => false
  | .free => true
  | .limit axes => varies.all axes.contains

def broadcastReply (users : List Broadcast) (varies : List Nat) : Broadcast × Bool :=
  let shared := users.foldr Broadcast.meet .free
  (shared, shared.accepts varies)

/-- The slices of a recorded table along an axis. The first entry anchors each line. -/
def fixedSlices (xs : List (Rat × List Rat)) : Bool :=
  xs.all fun (a,line) => line.all (· == a)

/-- Each score DAG node summarizes the trainable-parameter occurrences in its unfolding
    by a half-open interval. Refuse overlapping enclosures, even if a hole could separate them. -/
abbrev PathSpan := Nat × Nat

def joinSpan (a b : PathSpan) : Option PathSpan :=
  if a.1 == a.2 then some b
  else if b.1 == b.2 then some a
  else if a.2 ≤ b.1 then some (a.1,b.2)
  else if b.2 ≤ a.1 then some (b.1,a.2)
  else none

def singlePaths : List PathSpan → Option PathSpan
  | [] => some (0,0)
  | a :: rest => (singlePaths rest).bind (joinSpan a)

/-- Score path predicates: no table-dependent Jacobian, no nonlinear node,
    no trainable use, and no path containing both a nonlinear node and a trainable use. -/
structure PathProfile where
  plain : Bool
  affine : Bool
  fixed : Bool
  separate : Bool

def pathProfile (plain affine trained : Bool) (parents : List PathProfile) : PathProfile :=
  let linear := affine && parents.all (·.affine)
  let fixed := !trained && parents.all (·.fixed)
  ⟨plain && parents.all (·.plain), linear, fixed,
   parents.all (·.separate) && (!trained || linear) && (affine || fixed)⟩

/-- A nonempty piece concatenated along a particular axis. The encoder binds these
    indices to Cat, and the padding indices to moves inserting negative infinity. -/
structure Windows where
  masked : Array Bool
  pieces : List (Nat × Nat × Nat)
  pads : Array Bool

/-- Only maps of finite operands. In particular a finite image of a *real*
    argument says nothing about acting on a mask or on NaN. -/
def windowMap (w : Windows) (n : Node) : Bool :=
  match n.op with
  | .input j _ => !marked w.masked j
  | .param .. | .patch | .copy | .radix | .co "add" | .cat => true
  | _ => false

def finiteWindows (w : Windows) (ns : List Node) : Array Bool :=
  ns.foldl (fun st n => st.push (windowMap w n && n.args.all (fun a => st[a]?.getD false))) #[]

def windowSafe (w : Windows) (p : Program) (scores axis data : Nat) : Bool :=
  let ns := p.nodes.toArray
  let finite := finiteWindows w p.nodes
  let get := fun j => finite[j]?.getD false
  let joined := match ns[scores]? with
    | some ⟨.cat, args⟩ =>
      (args.all fun j => get j || (w.pads[j]?.getD false && match ns[j]? with
        | some ⟨.unsupported, [a]⟩ => get a
        | _ => false)) &&
      w.pieces.any fun (c,k,a) => c == scores && k == axis && get a
    | _ => false
  (atNode (facts { precision := .exact, zeros := [] } p.nodes) data).safe && (get scores || joined)

/-- A reduction of pointwise weighted values. Do not treat the inner quotient
    as the output or give the mixture the range of its weights. -/
def window? (p : Program) : Option (Nat × Nat × Nat) := do
  let ns := p.nodes.toArray
  let ⟨.red "sum" [k] _ _ 1 true, [i]⟩ ← ns.back? | none
  let ⟨.co "mul", [a,b]⟩ ← ns[i]? | none
  let reads := readNodes ns p.labels
  let (data,scores,axis) ← match rowAt ns reads a, rowAt ns reads b with
    | some (s,[l],false), none => some (b,s,l)
    | none, some (s,[l],false) => some (a,s,l)
    | _, _ => none
  guard (axis == k)
  return (scores, axis, data)

def windowGuard (w : Windows) (p : Program) : Option Bool :=
  (window? p).map fun (s,k,d) => windowSafe w p s k d

end TensorEngine.Core.Scalar
