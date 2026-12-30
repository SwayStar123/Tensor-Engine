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
  axis : Nat
  sink : Bool

def rowSite (p : Program) : Option RowSite := do
  let ns := p.nodes.toArray
  let reads := readNodes ns p.labels
  let [r] := (List.range ns.size).filterMap (fun i => do
    let (s,k,b) ← rowAt ns reads i
    return RowSite.mk i s k b) | none
  return r

def rowCut (r : RowSite) (e : Sizes) :=
  if singletonAxis e r.axis && !r.sink then some r.weight else none

structure RowReply where
  site : RowSite
  used : Array Bool
  flat : Array Bool
  direct : Option Nat
  ordered : Bool
  parts : Option (Nat × Nat)

def directInput (p : Program) (r : RowSite) : Option Nat := do
  let ns := p.nodes.toArray
  let (s,k,_) ← normalized ns p.labels
  guard (s == r.scores && k == r.axis)
  inputAt ns s <|> ((ns[s]?.bind (maskedInput ns)).map Prod.fst)

def rowReply (p : Program) (e : Sizes) : Option RowReply := do
  let r ← rowSite p
  let ns := p.nodes.toArray
  let used := rowSlots p r.scores none
  let live := rowSlots p (ns.size-1) (rowCut r e)
  let flat := (Array.range (p.arity+1)).map fun j => marked used j && !marked live j
  let direct := directInput p r
  let ordered := direct.isSome && r.weight == ns.size-1 && (inputAt ns r.scores).isSome && p.arity == 1
  return ⟨r, used, flat, direct, ordered, rowParts ns r.weight⟩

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

/-- The row is witnessed and, under the inputs' zero flags, every node passes its own guard but the weight's
    computation (`divisorsSafe`). -/
def windowSafe (zeros : List Bool) (w : Windows) (p : Program) (weight scores axis : Nat) : Bool :=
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
  let env : Env := { precision := .exact, zeros }
  divisorsSafe env (facts env p.nodes) p.nodes (some (weight, scores)) && (get scores || joined)

/-- A reduction of pointwise weighted values. Do not treat the inner quotient
    as the output or give the mixture the range of its weights. -/
def window? (p : Program) : Option (Nat × Nat × Nat) := do
  let ns := p.nodes.toArray
  let ⟨.red "sum" [k] _ _ 1 true, [i]⟩ ← ns.back? | none
  let ⟨.co "mul", [a,b]⟩ ← ns[i]? | none
  let reads := readNodes ns p.labels
  let (weight,scores,axis) ← match rowAt ns reads a, rowAt ns reads b with
    | some (s,l,false), none => some (a,s,l)
    | none, some (s,l,false) => some (b,s,l)
    | _, _ => none
  guard (axis == k)
  return (weight, scores, axis)

def windowGuard (zeros : List Bool) (w : Windows) (p : Program) : Option Bool :=
  (window? p).map fun (r,s,k) => windowSafe zeros w p r s k

end TensorEngine.Core.Scalar
