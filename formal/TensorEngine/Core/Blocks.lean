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

def Join.direct (j : Join) : Bool :=
  !j.sizes.isEmpty && j.slots == List.range j.sizes.length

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

def readJoin : Parser Join := do return ⟨← nat, ← ids, ← ids⟩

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

end TensorEngine.Core.Blocks
