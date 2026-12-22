/- Constancy over a requested feature row, and multiplication of that
   row by one nonzero scalar. The divisor must be defined on the row. -/
import TensorEngine.Core.ScalarTerm

namespace TensorEngine.Core.Scalar

inductive Direction
  | other | common | fixed | multiple
  deriving DecidableEq, Inhabited

structure RowFrame where
  axes : List Nat
  factors : Array Bool
  base : Rat

inductive RowOp
  | opaqueNode | input | gain | group | shift (i j : Nat) | root (i : Nat) (inverse : Bool)
  | times (i j : Nat) | ratio (i j : Nat)
  deriving Inhabited

def rowOp (f : RowFrame) (k : Nat) (n : Node) : RowOp :=
  match n.op, n.args with
  | .input .., [] => .input
  | .param _ true, [] | .epsilon, [] => .gain
  | .const q, [] => if q == 0 then .group else .gain
  | .leaf .., [] => if f.factors[k]?.getD false && f.base != 0 then .gain else .opaqueNode
  | .red _ axes _ _ 1 _, [_] => if !axes.isEmpty && axes == f.axes then .group else .opaqueNode
  | .co "add", [i,j] => .shift i j
  | .co "sqrt", [i] | .clamp _, [i] => .root i false
  | .co "rsqrt", [i] => .root i true
  | .co "mul", [i,j] => .times i j
  | .co "div", [i,j] => .ratio i j
  | _, _ => .opaqueNode

def Direction.shared : Direction → Bool
  | .common | .fixed => true
  | _ => false

def rowStep (st : Array Direction) (op : RowOp) : Direction :=
  let get := fun i => st[i]?.getD .other
  match op with
  | .input => .multiple
  | .gain => .fixed
  | .group => .common
  | .shift i j => if (get i).shared && (get j).shared then .common else .other
  | .root i inv => if (get i).shared then (if inv then .fixed else .common) else .other
  | .times i j =>
    if get i == .multiple && get j == .fixed then .multiple else
    if get j == .multiple && get i == .fixed then .multiple else .other
  | .ratio i j => if get i == .multiple && (get j).shared then .multiple else .other
  | _ => .other

def directions (f : RowFrame) (ns : List Node) :=
  ns.foldl (fun st n => st.push (rowStep st (rowOp f st.size n))) #[]

def direction (p : Program) (f : RowFrame) : Bool :=
  p.arity == 1 && (directions f p.nodes).back? == some .multiple

end TensorEngine.Core.Scalar
