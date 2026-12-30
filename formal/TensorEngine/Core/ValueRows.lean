/- Fixed-count averages only. A single projected feature may be read repeatedly,
   but at every key of one output coordinate it must be the same feature. No
   independence between copies, overlap exponent or backward witness follows.
   Trusted as in Overlap: the graph, term and storage labels and legal execution
   extents, the declared carries and the lookup-led Gram law. -/
import TensorEngine.Core.Overlap

namespace TensorEngine.Core.ValueRows

open Overlap TensorEngine.Rules

/-- Evaluator coverage on a single-input term. Find the input once rather
    than testing uniqueness against every other node at every step. -/
def covered (t : Term.Valued) : Bool :=
  let ns := List.range t.term.nodes.size
  let src := ns.find? fun n => t.nd n matches .input ..
  t.vals.size == t.term.nodes.size && t.term.root + 1 == t.term.nodes.size &&
    ns.all fun n =>
      t.nodeOk n && (t.nd n).refs.all (· < n) && (t.labelsOf n).Nodup &&
      match t.nd n with
      | .input .. => src == some n
      | _ => true

/-- A feature view is a unary chain of broadcasts and regroupings. Neither the
    written nor the read indices can touch a non-feature. -/
def feature (t : Term.Valued) (l : Nat) : Bool := (Term.labelOf t.term l).sort == .feature

def reindex (t : Term.Valued) (p : Nat) (axes : List Nat) (act : Term.Action) : Bool :=
  (match act with
   | .copy => axes.isEmpty
   | .radix ins outs => axes == ins && !axes.isEmpty && !outs.isEmpty
   | _ => false) &&
  !(axes.contains p || act.reads.contains p) && (axes ++ act.reads).all (feature t)

def viewAt (t : Term.Valued) (p i : Nat) : Nat → Nat → Bool
  | 0, _ => false
  | fuel + 1, n =>
    position t.term (t.labelsOf n) .position == some (p,i) &&
    match t.nd n with
    | .input 0 _ => true
    | .move _ [(a, axes, act)] => reindex t p axes act && viewAt t p i fuel a
    | _ => false

def view (t : Term.Valued) (i : Nat) : Bool :=
  (position t.term (t.labelsOf t.term.root) .position).any fun (p, _) =>
    viewAt t p i t.term.nodes.size t.term.root && covered t

/-- All axes of the parameter leaf, once each. -/
def orderOk (rank : Nat) (order : List Nat) : Bool :=
  order.length == rank && decide order.Nodup && order.all (· < rank)

/-- A column selection. The table has exactly the output features followed
    by the one feature contracted with the ids. Check both operand orders. -/
def eitherOrder (f : Nat → Nat → Bool) (a b : Nat) : Bool := f a b || f b a

def table (t : Term.Valued) (b p : Nat) (ys : List Nat) (x w : Nat) : Bool :=
  match t.nd x, t.nd w, t.val w with
  | .input 0 [u,v,k], .leaf ls, .param =>
    u == b && v == p && feature t k && !ys.contains k && ls == ys ++ [k]
  | _, _, _ => false

def scaled (t : Term.Valued) (b p : Nat) (ys : List Nat) (e f : Nat) : Bool :=
  match t.nd e, t.nd f, t.val f with
  | .ein ls [x,w], .leaf [], .factor =>
    ls == b :: p :: ys && eitherOrder (table t b p ys) x w
  | _, _, _ => false

def column (t : Term.Valued) : Bool :=
  match t.nd t.term.root with
  | .co (b :: p :: ys) "mul" [e,f] =>
    (Term.labelOf t.term b).sort == .batch && (Term.labelOf t.term p).sort == .position &&
      !ys.isEmpty && ys.all (feature t) && eitherOrder (scaled t b p ys) e f && covered t
  | _ => false

/-- A leading lookup, its normalised sum, or a fresh projection (also through
    views). Carry the physical position slot through the entire derivation. -/
inductive State
  | residual (i : Nat) (seed : String)
  | norm (i : Nat) (axes : List Nat) (lead : Lead)
  | value (i : Nat) (draw : String) (lead : Lead)

abbrev Get := String → Option State

/-- An additive write must be fresh for the *whole previous sum* too. -/
def extend (c : Cache) (get : Get) (x y : String) : Option State := do
  let .residual i seed ← get x | none
  let w ← c.fetch y
  let some [Role.map _ kept] := w.declared | none
  let q ← w.node.param
  guard (w.node.stream.isNone && w.data.rowAxis == some i && kept.all Option.isNone &&
    c.fresh q w.node.ins && c.fresh q [x])
  return .residual i seed

def unary (c : Cache) (get : Get) (o : Op) (x : String) : Option State := do
  let i ← o.data.rowAxis
  match o.data.roles with
  | [some .lookup] | [none] =>
    if o.data.view then
      let .value j q l ← get x | none
      guard (j == i && o.node.param.isNone)
      return .value i q l
    guard o.data.column
    let q ← o.node.param
    guard (c.fresh q [x])
    return .residual i o.node.out
  | [some (.norm axes)] =>
    let .residual j seed ← get x | none
    guard (i == j && !o.node.draw && !axes.isEmpty)
    return .norm i axes (x, [seed])
  | [some (.map axes kept)] =>
    let .norm j over l ← get x | none
    let q ← o.node.param
    guard (i == j && sameAxes axes over && kept.all Option.isNone && c.fresh q [x])
    return .value i q l
  | _ => none

def advance (c : Cache) (get : Get) (o : Op) : Option State := do
  guard (o.node.stream.isNone && !o.node.zero)
  match o.node.ins with
  | [x] => unary c get o x
  | [x,y] =>
    guard (o.data.roles == [some Role.sum, some Role.sum])
    extend c get x y <|> extend c get y x
  | _ => none

/-- One memoised pass in graph order, including across shared views and writes.
    A missing or forward reference gives no evidence. -/
abbrev Memo := Array (List (String × State))

def bucket (size : Nat) (s : String) : Nat := (hash s).toNat % size

def read (size : Nat) (bs : Memo) (s : String) : Option State :=
  (bs.getD (bucket size s) []).lookup s

def put (size : Nat) (c : Cache) (bs : Memo) (o : Op) : Memo :=
  match advance c (read size bs) o with
  | none => bs
  | some z => bs.modify (bucket size o.node.out) ((o.node.out, z) :: ·)

def rows (c : Cache) (ops : List Op) : ByName (Option State) :=
  let size := ops.length + 1
  let bs := ops.foldl (put size c) (Array.replicate size [])
  ⟨read size bs⟩

/-- Only augment an average already classified as fixed-count upper-only.
    The value draw must also be fresh for the weights. -/
def lead (c : Cache) (get : Get) (o : Op) : Option Lead := do
  let v ← o.data.valueInput o.node.ins
  let w ← o.data.inputOf o.node.ins Role.weights
  let .value i q l ← get v | none
  guard (o.data.sizes[0]? == some Exp.one && o.data.rowAxis == some i && c.fresh q [w])
  return l

def supplement (ops : List Op) (c : Cache) (av : List (Option Bool))
    (leads : List (Option Lead)) : List (Option Lead) :=
  if !av.contains (some false) then leads else
    let get := rows c ops
    (ops.zip (av.zip leads)).map fun (o, d, l) => if d == some false then lead c get o else l

end TensorEngine.Core.ValueRows
