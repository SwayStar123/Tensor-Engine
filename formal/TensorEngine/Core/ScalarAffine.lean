/- Whether the scalar projection's output is affine in the op's inputs at a fixed parameter (`Primitive.affine`), and
   whether its input Jacobian then reads no labelled constant (a table, buffer or index predicate), only the parameter
   and unlabelled constants (`Primitive.parameter_jacobian`). `additive` (`defn.operands.meetings`' sum): the output
   is affine, or a product (through folds, and divisions by fixed nodes) of an affine node `N` once, nodes fixed in
   the inputs and one radial of `N`: the root of a reduction of `sq(N)` over feature axes plus a fixed addend. That
   such a reduction concentrates is the engine's stated reading, not proved here. -/
import TensorEngine.Core.ScalarTerm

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

/-- `q` is an unmasked sum, or a nonempty mean, of `sq(N)` over feature axes, not one entry per group. -/
def squares (ns : List Node) (q m : Nat) : Bool :=
  match (ns.getD q default).op, (ns.getD q default).args with
  | .red how axes feature single _ nonempty, [s] =>
      (how == "sum" || how == "mean" && nonempty) && !axes.isEmpty && feature && !single &&
      match (ns.getD s default).op, (ns.getD s default).args with
      | .co "sq", [m'] => m' == m
      | _, _ => false
  | _, _ => false

/-- `s` is `squares` of `N`, or an add of one and a node fixed in the inputs (`st`: `degrees`). -/
def statistic (st : Array Degree) (ns : List Node) (s m : Nat) : Bool :=
  let fixed := fun k => (st[k]?.getD .other).isFixed
  squares ns s m || match (ns.getD s default).op, (ns.getD s default).args with
    | .co "add", [a, b] => fixed a && squares ns b m || fixed b && squares ns a m
    | _, _ => false

/-- `n` is `rsqrt` of a statistic of `N` (a factor), or `clamp(sqrt(.))` of one (`inv`: a divisor). -/
def radial (st : Array Degree) (ns : List Node) (inv : Bool) (n m : Nat) : Bool :=
  match inv, (ns.getD n default).op, (ns.getD n default).args with
  | false, .co "rsqrt", [s] => statistic st ns s m
  | true, .clamp _, [r] => match (ns.getD r default).op, (ns.getD r default).args with
    | .co "sqrt", [s] => statistic st ns s m
    | _, _ => false
  | _, _, _ => false

/-- How often `n`, a product of factors (or a fold of one), has `N` and a radial of `N` as factors (none: another
    factor is not fixed in the inputs). -/
def counts (st : Array Degree) (ns : List Node) (m : Nat) : Nat → Nat → Option (Nat × Nat)
  | 0, _ => none
  | fuel + 1, n =>
    if n == m then some (1, 0)
    else if (st[n]?.getD .other).isFixed then some (0, 0)
    else if radial st ns false n m then some (0, 1)
    else match (ns.getD n default).op, (ns.getD n default).args with
      | .co "mul", [a, b] | .sharedMul, [a, b] => do
        let (c, d) ← counts st ns m fuel a
        let (c', d') ← counts st ns m fuel b
        pure (c + c', d + d')
      | .fold, [a, _] => counts st ns m fuel a      -- a linear image of its step
      | .co "div", [a, b] => do
        let (c, d) ← counts st ns m fuel a
        if (st[b]?.getD .other).isFixed then pure (c, d)
        else if radial st ns true b m then pure (c, d + 1)
        else none
      | _, _ => none

/-- `scalar.additive`: the output is affine, or an affine `N` once times nodes fixed in the inputs times one radial of
    `N`. -/
def additive (p : Program) : Bool :=
  let st := degrees p.labels p.nodes
  let root := p.nodes.length - 1
  (affinity p).1 || (List.range root).any fun m =>
    (st[m]?.getD .other) != .other && !(st[m]?.getD .other).isFixed &&
      counts st p.nodes m (root + 1) root == some (1, 1)

end TensorEngine.Core.Scalar
