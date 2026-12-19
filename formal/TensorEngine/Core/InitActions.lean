/- Init actions over the incoming scalar DAG. One row is one simultaneous action on
   the ports (parameter last). Not a test for independence or nonzero moments. -/
import TensorEngine.Core.Parity
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.InitActions
open Scalar
open Interval (Parity)

abbrev Row := Array Parity

def get (r : Row) (i : Nat) := r[i]?.getD .unknown

/-- Kernel signatures. Linear includes fixed gathers, zero padding, Cat, sums and the
    executed Fold step. A loop's action is that of each emitted slice, not its state. -/
inductive Kernel
  | port (i : Nat)
  | state
  | zero
  | linear (args : List Nat)
  | product (i j : Nat)
  | select (guard i j : Nat)
  | function (args : List Nat)
  | opaque

def kernel (n : Node) : Kernel :=
  match n.op, n.args with
  | .input i _, _ | .param i _, _ => .port i
  | .state, _ => .state
  | .const q, _ => if q == 0 then .zero else .function []
  | .leaf _ false, _ | .unsupported, _ => .opaque
  | .co "mul", [i,j] | .sharedMul, [i,j] | .ein, [i,j] => .product i j
  | .co "sq", [i] => .product i i
  | .co "where", [c,i,j] => .select c i j
  | .loop, [_,o] => .linear [o]
  | .fold, [s,_] => .linear [s]
  | .co "add", a | .co "sub", a | .co "neg", a | .co "identity", a
  | .patch, a | .copy, a | .radix, a | .cat, a | .alias, a | .stop, a
  | .red "sum" .., a | .red "mean" .., a => .linear a
  | _, a => .function a

def transfer (ports : Row) (state : Parity) (r : Row) : Kernel → Parity
  | .port i => get ports i
  | .state => state
  | .zero => .zero
  | .linear a => a.foldr (fun i p => (get r i).add p) .zero
  | .product i j => (get r i).mul (get r j)
  | .select c i j => if (get r c).isEven then (get r i).add (get r j) else .unknown
  | .function a => Parity.map (a.map (get r))
  | .opaque => .unknown

def scan (ports : Row) (state : Parity) (ns : List Node) : Row :=
  ns.foldl (fun r n => r.push (transfer ports state r (kernel n))) #[]

def nexts (ns : List Node) : List Nat :=
  ns.filterMap fun n => match n.op, n.args with
    | .loop, [j,_] => some j
    | _, _ => none

/-- A common invariant for all state slots. At most four passes even with nested
    closures; a missing/foreign state has no hypothesis and must be read mixed. -/
def keeps (ports : Row) (ns : List Node) (p : Parity) : Bool :=
  let r := scan ports p ns
  (nexts ns).all fun j => (get r j).add p == p

def invariant (ports : Row) (ns : List Node) : Parity :=
  if keeps ports ns .zero then .zero
  else if keeps ports ns .odd then .odd
  else if keeps ports ns .even then .even
  else .unknown

def action (ports : Row) (ns : List Node) : Parity :=
  get (scan ports (invariant ports ns) ns) (ns.length - 1)

/-- The growth flag is an observation about the actual label (not its name). -/
structure Layout where
  labels : Array (List Nat)
  growing : Array Bool
  /-- Param slots in storage order, with group and broadcast slots omitted. -/
  inputs : Array (List Nat)
  outputs : Array (List Nat)

def indices (l : Layout) (i : Nat) := l.labels[i]?.getD []

def bound (l : Layout) (i : Nat) (n : Node) : List Nat :=
  match n.op with
  | .ein => ((n.args.flatMap (indices l)).filter fun a => !(indices l i).contains a).eraseDups
  | .red "sum" axes .. | .red "mean" axes .. => axes
  | _ => []

structure Site where
  index : Nat
  args : List Nat
  axes : List Nat

def site (l : Layout) (i : Nat) (n : Node) : Site :=
  ⟨i, n.args, (bound l i n).filter fun a => l.growing[a]?.getD false⟩

/-- One record per actual sum, in evaluation order. No claim that an internal
    sum is the output, or that a growing label is itself a CLT witness. -/
def isSum (n : Node) : Bool :=
  match n.op with
  | .ein | .red "sum" .. | .red "mean" .. => true
  | _ => false

def sites (l : Layout) (ns : List Node) : List Site :=
  (ns.zipIdx.filter fun x => isSum x.1).map fun (n,i) => site l i n

inductive Source
  | port (k : Nat)
  | weight (i : Nat)
  | other
  deriving Inhabited

def source (a : Array Source) (n : Node) : Source :=
  match n.op, n.args with
    | .input k _, _ => .port k
    | .param .., _ => .weight a.size
    | .patch, [i] | .copy, [i] | .radix, [i] => match a[i]? with
      | some (.port k) => .port k
      | _ => .other
    | _, _ => .other

def sources (ns : List Node) : Array Source :=
  ns.foldl (fun a n => a.push (source a n)) #[]

structure Feed where
  index : Nat
  port : Nat
  transposed : Bool
  deriving DecidableEq

/-- Recognise a whole storage side, not just one shared label. -/
def orient (l : Layout) (i w k : Nat) : Option Feed :=
  let ins := l.inputs[w]?.getD []
  let outs := l.outputs[w]?.getD []
  let kept := indices l i
  let fits := fun (read free : List Nat) =>
    !read.isEmpty && read.all (fun a => !kept.contains a) && free.all kept.contains
  if fits ins outs then some ⟨i,k,false⟩
  else if fits outs ins then some ⟨i,k,true⟩
  else none

def candidate (l : Layout) (src : Array Source) (s : Site) : Option Feed := do
  let [i,j] := s.args | none
  match src[i]?, src[j]? with
  | some (.weight w), some (.port k) | some (.port k), some (.weight w) => orient l s.index w k
  | _, _ => none

/-- Sweep input: this weight's two history bits on the incoming paths. -/
structure History where
  direct : Bool
  reverse : Bool

def History.has (h : History) (t : Bool) := if t then h.reverse else h.direct

structure Update where
  feed : Feed
  opposite : Bool
  zdot : Bool

/-- One graph use can bind one matrix application. Do not silently drop a
    second, unrecognised use or an intervening nonlinear transformation. -/
def update (l : Layout) (ns : List Node) (h : History) (both : Bool) : Option Update := do
  let src := sources ns
  let [s] := sites l ns | none
  let f ← candidate l src s
  let seen := h.has (!f.transposed)
  return ⟨f, seen, both && seen⟩

/-- Finite sign information safe to expose through the old two-bitset interface.
    In particular, do not turn an exact weight flip into a CLT witness, or
    represent a zero by one arbitrarily chosen parity. No own-key credit. -/
def expose (growing reuse weight : Bool) (p : Parity) : Parity :=
  if reuse || (weight && growing) || p == .zero then .unknown else p

/-- Only for a fresh Gaussian *leaf*, never a transpose correction or a
    finite post-matmul tensor. The missing law evidence is not a yes. -/
def ownLeaf (freshGram sameFamily : Bool) : Parity :=
  if freshGram then (if sameFamily then .odd else .even) else .unknown

end TensorEngine.Core.InitActions
