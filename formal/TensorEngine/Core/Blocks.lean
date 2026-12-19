/- Restrict a reader's labelled adjoint to a concatenated block. The test is
   equivariance under *arbitrary* rescaling along one axis of the peer, not
   equality of the two tensors' dimensions or of their marginal laws. -/
import TensorEngine.Core.ScalarApi
import TensorEngine.Core.ScaleCodec

namespace TensorEngine.Core.Blocks

open Scalar

/-- Extent identities are exact lengths (fixed) or interned symbolic dimensions.
    The slots are the concat operands in execution order, not a set of sizes. -/
structure Join where
  axis : Nat
  slots : List Nat
  sizes : List Nat
  placements : List (Nat × List (Nat × Nat))

/-- The selected Cat label in each argument's own (label, extent) layout. -/
def Join.cuts (j : Join) := j.placements.map fun (axis, layout) => layout.lookup axis

def Join.direct (j : Join) : Bool :=
  (!j.sizes.isEmpty && j.slots == List.range j.sizes.length) && j.cuts == j.sizes.map some

inductive Weight
  | unknown | fixed | linear
  deriving DecidableEq, Inhabited

inductive Kernel
  | unknown | fixed | source | product (i j : Nat) | plus (i j : Nat) (sub : Bool)
  deriving Inhabited

/-- At fixed joined coordinate every Einstein product here is bilinear
    between fibres (the other axes may still be summed or broadcast). -/
def kernel (target peer axis : Nat) (like : Array Nat) (labels : Array (List Nat)) (k : Nat) (n : Node) : Kernel :=
  let has := fun i => (labels[i]?.getD []).contains axis
  match n.op, n.args with
  | .input i _, [] => if i == peer && has k then .source else .unknown
  | .state, [] | .const _, [] | .leaf .., [] => if has k then .unknown else .fixed
  | .ein, [i,j] | .co "mul", [i,j] =>
    -- Differential's expand/sum_to_size may squeeze a retained axis.
    -- There, accept only an ordinary product or the actual target join's shape.
    let shape := like[k]?.getD (target + 2)
    if (has i || has j) == has k && (!has k || shape == 0 || shape == target + 1)
    then .product i j else .unknown
  | .co "add", [i,j] => if has i == has k && has j == has k then .plus i j false else .unknown
  | .co "sub", [i,j] => if has i == has k && has j == has k then .plus i j true else .unknown
  | _, _ => .unknown

def step (st : Array Weight) (op : Kernel) : Weight :=
  let get := fun i => st[i]?.getD .unknown
  match op with
  | .source => .linear
  | .fixed => .fixed
  | .product i j => match get i, get j with
    | .fixed, w | w, .fixed => w
    | _, _ => .unknown
  | .plus i j _ => if get i == get j then get i else .unknown
  | .unknown => .unknown

def weights (f : Nat → Node → Kernel) (ns : List Node) :=
  ns.foldl (fun st n => st.push (step st (f st.size n))) #[]

/-- All occurrences (including loss seeds) count. A second reader need
    not preserve this partition and its gain cannot be inferred here. -/
def paired (a b : Join) (uses target peer : Nat) (like : Array Nat) (p : Program) : Bool :=
  uses == 1 && a.direct && b.direct && a.axis == b.axis && a.sizes == b.sizes &&
  (weights (kernel target peer b.axis like p.labels) p.nodes).back? == some .linear

open Protocol

def placement : Parser (Nat × List (Nat × Nat)) := do
  return (← nat, ← repeatP (Prod.mk <$> nat <*> nat) (← nat))

def readJoin : Parser Join := do return ⟨← nat, ← ids, ← ids, ← repeatP placement (← nat)⟩

def run : Parser String := do
  let ok := paired (← readJoin) (← readJoin) (← nat) (← nat) (← nat) (← ids).toArray (← ScalarApi.program)
  if !(← get).isEmpty then throw "trailing input"
  return toString ok

/-- Compare a block with its size-weighted whole on *all* scaling rays.
    The gain of the normalized adjoint is common only under the block law. -/
def alike (x whole : Scale) : Option Bool :=
  match x.le whole, whole.le x with
  | .ok true, .ok true => some true
  | .ok false, _ | _, .ok false => some false
  | _, _ => none

def compareBlock : Parser String := do
  let ok := alike (← ScaleCodec.scale) (← ScaleCodec.scale)
  if !(← get).isEmpty then throw "trailing input"
  return ok.elim "undecided" (fun b => if b then "equal" else "unequal")

/-- A value can require one operand at its joined coordinate, even
    after reducing other labels. Intersect *before* eliminating this one. -/
inductive Need
  | any | left | right | zero
  deriving DecidableEq, Inhabited

def meet (keep : Bool) : Need → Need → Need
  | .zero, _ | _, .zero | .left, .right | .right, .left => .zero
  | .any, b | b, _ => if keep then b else .any

inductive Factor
  | input (right : Bool)
  | times (i j : Nat)
  | other

def factor (n : Node) : Factor :=
  match n.op, n.args with
  | .input 0 _, [] => .input false
  | .input 1 _, [] => .input true
  | .ein, [i,j] | .co "mul", [i,j] => .times i j
  | _, _ => .other

def requireAt (st : Array Need) (keep : Bool) : Factor → Need
  | .input right => if keep then (if right then .right else .left) else .any
  | .times i j => meet keep (st[i]?.getD .any) (st[j]?.getD .any)
  | .other => .any

def needs (axis : Nat) (ls : Array (List Nat)) (ns : List Node) :=
  ns.foldl (fun st n => st.push (requireAt st ((ls[st.size]?.getD []).contains axis) (factor n))) #[]

abbrev Mask := List (Bool × Bool)

def disjoint (axis : Nat) (mask : Mask) (p : Program) : Bool :=
  (mask.all fun pair => pair.1 || pair.2) && (needs axis p.labels p.nodes).back? == some .zero

def forward : Parser String := do
  let ok := disjoint (← nat) (← repeatP (Prod.mk <$> flag <*> flag) (← nat)) (← ScalarApi.program)
  if !(← get).isEmpty then throw "trailing input"
  return toString ok

end TensorEngine.Core.Blocks
