/- Whether the scalar projection's output is affine in the op's inputs at a fixed parameter (`Primitive.affine`), and
   whether its input Jacobian then reads no labelled constant (a table, buffer or index predicate), only the parameter
   and unlabelled constants (`Primitive.parameter_jacobian`). -/
import TensorEngine.Core.Chart

namespace TensorEngine.Core.Scalar

/-- A node's dependence on the inputs: none, affine, or not known to be affine. ``plain``: a fixed value reads no
    labelled constant; an affine node's linear part reads none. -/
inductive Degree
  | fixed (plain : Bool) | affine (plain : Bool) | other
  deriving DecidableEq, Inhabited

def Degree.isFixed : Degree → Bool
  | .fixed _ => true
  | _ => false

def Degree.plain : Degree → Bool
  | .fixed p | .affine p => p
  | .other => false

/-- Whether its linear part reads no labelled constant: a fixed node's is zero. -/
def Degree.lin : Degree → Bool
  | .fixed _ => true
  | .affine p => p
  | .other => false

/-- Of a sum of linear images of two nodes. -/
def Degree.sum : Degree → Degree → Degree
  | .fixed p, .fixed q => .fixed (p && q)
  | .other, _ | _, .other => .other
  | a, b => .affine (a.lin && b.lin)

/-- Of a node mapped additively by a coefficient fixed in the inputs, plain or not. -/
def Degree.scale (p : Bool) : Degree → Degree
  | .fixed q => .fixed (p && q)
  | .affine q => .affine (p && q)
  | .other => .other

/-- Of a biadditive image of two nodes. -/
def Degree.product : Degree → Degree → Degree
  | .fixed p, d => d.scale p
  | d, .fixed p => d.scale p
  | _, _ => .other

/-- Of an image additive in ``x`` at each value of the divisor. -/
def Degree.divide (x : Degree) : Degree → Degree
  | .fixed p => x.scale p
  | _ => .other

/-- Of `where(c, a, b)`. -/
def Degree.choose : Degree → Degree → Degree → Degree
  | .fixed p, a, b => (a.scale p).sum (b.scale p)
  | _, _, _ => .other

def degree (labels : Array (List Nat)) (st : Array Degree) (n : Node) : Degree :=
  let get := fun (i : Nat) => st[i]?.getD Degree.other
  let x := get (n.args.getD 0 st.size)
  let y := get (n.args.getD 1 st.size)
  let determined := if n.args.all (fun i => (get i).isFixed) then Degree.fixed (n.args.all fun i => (get i).plain)
    else .other
  match n.op with
  | .input .. => .affine true
  | .param .. => .fixed true
  | .const _ | .epsilon | .leaf .. | .relation .. => .fixed (labels[st.size]?.getD []).isEmpty
  | .mask | .draw | .state | .loop | .unsupported => .other
  | .co fn =>
    if fn == "add" || fn == "sub" then x.sum y
    else if fn == "mul" then x.product y
    else if fn == "div" then x.divide y
    else if fn == "where" then x.choose y (get (n.args.getD 2 st.size))
    else if (fn == "identity" || fn == "neg") && n.args.length == 1 then x
    else determined
  | .sharedMul => x.product y
  | .red how _ _ _ _ nonempty => if how == "sum" || how == "mean" && nonempty then x else determined
  | .ein => n.args.foldl (fun d k => d.product (get k)) (.fixed true)
  | .cat => n.args.foldl (fun d k => d.sum (get k)) (.fixed true)
  | .patch | .copy | .radix | .fold | .stop | .alias => x
  | _ => determined

def degrees (labels : Array (List Nat)) (ns : List Node) : Array Degree :=
  ns.foldl (fun st n => st.push (degree labels st n)) #[]

def Degree.reply (d : Degree) : Bool × Bool := (d != .other, d.lin)

/-- `scalar.affine`: whether the output is affine, and whether its linear part reads no labelled constant. -/
def affinity (p : Program) : Bool × Bool :=
  (((degrees p.labels p.nodes).back?).getD .other).reply

/-- For the scalar grammar decoded by ScalarApi.uniformMap, only rank-zero operands may broadcast. -/
def Program.axesAt (p : Program) (i : Nat) := p.labels[i]?.getD []

def Program.mapNode (p : Program) (i : Nat) (n : Node) : Bool :=
  let ls := p.axesAt i
  match n.op with
  | .input k _ => k == 0 && ls == p.axesAt (p.nodes.length - 1)
  | .const _ => ls.isEmpty
  | .co _ => n.args.all fun j => j < i && ((p.axesAt j).isEmpty || p.axesAt j == ls)
  | _ => false

def uniformMap (p : Program) (registered : Array Bool) : Bool :=
  let nodes := p.nodes.toArray
  let scalar := p.nodes.zipIdx.all fun (n,i) => match n.op with
    | .co _ => (registered.getD i false && n.args.length == 1) || (Chart.decode nodes n).isSome
    | _ => true
  scalar && p.arity == 1 && p.nodes.any (fun n => match n.op with | .input .. => true | _ => false) &&
    p.nodes.zipIdx.all fun (n,i) => p.mapNode i n

end TensorEngine.Core.Scalar
