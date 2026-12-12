/- The scalar projection of the instruction DAG. Sums preserve signs, never a strict
   lower bound obtained merely by multiplying two nonzero floats. -/
import TensorEngine.Core.Scalar

namespace TensorEngine.Core.Scalar

inductive Op
  | input (slot : Nat) (r : Range)
  | param (slot : Nat) (fixed : Bool)
  | const (q : Rat)
  | mask
  | epsilon
  | leaf
  | sel (axis : Nat)
  | partialSel
  | relation (op : String) (i j left right : Nat)
  | co (fn : String)
  | clamp (q : Rat)
  | red (how : String) (axes : List Nat) (localOnly singleton : Bool)
  | ein
  | patch
  | radix
  | stop
  | fold
  | alias
  | state
  | loop
  | unsupported
  deriving Inhabited

structure Node where
  op : Op
  args : List Nat := []
  deriving Inhabited

structure Env where
  precision : Precision
  zeros : List Bool
  row : Option Sign := none
  statistic : Option Sign := none

def normFloor (q : Rat) (p : Precision) (x : Fact) : Fact :=
  let floor := (literal p q).pos
  let s := if floor || x.sign.pos then positive else x.sign
  { x with
    range := { sign := s, finite := x.range.finite }
    floor := some floor
    dominated := x.sign.nn && x.sign.np && floor
    form := .other }

def unary (fn : String) (i : Nat) (x : Fact) : Fact :=
  let range := activation fn x.range
  let form := if fn == "sq" then Form.square i else .other
  { x with range, form, raw := false, safe := x.safe && range.finite }

def transfer (env : Env) (st : Array Fact) (node : Node) : Fact :=
  let get := fun (i : Nat) => st[i]?.getD top
  let i := node.args.getD 0 st.size
  let j := node.args.getD 1 st.size
  let x := get i
  let y := get j
  match node.op with
  | .input k r =>
    let sign := if env.zeros.getD k false then zero else if k == 0 then env.row.getD r.sign else r.sign
    { range := { r with sign }, raw := true }
  | .param k fixed =>
    { form := if fixed then .fixed else .other
      range := { sign := if env.zeros.getD k false then zero else {} } }
  | .const q =>
    { form := if q == 0 then .other else .fixed, range := { sign := literal env.precision q } }
  | .epsilon => { form := .fixed, range := { sign := positive } }
  | .mask => { range := { finite := false, masked := true } }
  | .leaf | .state => {}
  | .partialSel => { safe := x.safe, range := { sign := { nn := true } } }
  | .relation .. => { range := { sign := { nn := true }, bounds := some (0,1) } }
  | .sel axis => { safe := x.safe, form := .selector axis, range := { sign := { nn := true } } }
  | .co "where" =>
    let z := get (node.args.getD 2 st.size)
    { safe := x.safe && y.safe && z.safe
      range := { sign := y.sign.join z.sign, finite := y.range.finite && z.range.finite } }
  | .co "add" => add x y false
  | .co "sub" => add x y true
  | .co "mul" => product i j x y
  | .co "div" => divide x y
  | .co "rsqrt" =>
    let statZero := match x.form with
      | .shifted k _ _ => (get k).sign.nn && (get k).sign.np
      | _ => false
    reciprocalRoot x statZero
  | .co fn => if node.args.length == 1 then unary fn i x else top
  | .clamp q => normFloor q env.precision x
  | .red how axes localOnly _ =>
    if how == "mean" || how == "sum" then reduce x axes (how == "mean") localOnly env.statistic else top
  | .ein =>
    let acc := node.args.foldl (fun a b => product st.size b a (get b)) { range := { sign := positive } }
    { acc with form := .other }
  | .alias | .stop | .fold => x
  | .radix => { x with raw := false, form := .other }
  | .patch => { safe := x.safe, range := { sign := x.sign.join zero, finite := x.range.finite } }
  | .loop => { safe := x.safe && y.safe }
  | .unsupported => top

def facts (env : Env) (program : List Node) : Array Fact :=
  program.foldl (fun st node => st.push (transfer env st node)) #[]

/-- A fixed expression, a single input in place up to fixed scalar operations,
    or a bijective row-major view of such an input. -/
inductive Entry
  | fixed | input | view | affine | other
  deriving BEq, Inhabited

def Entry.inPlace (e : Entry) : Bool := e == .input || e == .affine

def entry (labels : Array (List Nat)) (st : Array Entry) (n : Node) : Entry :=
  let get := fun (i : Nat) => st[i]?.getD Entry.other
  let i := n.args.getD 0 st.size
  let j := n.args.getD 1 st.size
  let same := fun (k : Nat) => labels[k]? == labels[st.size]? && (get k).inPlace
  match n.op with
  | .input .. => .input
  | .const _ | .epsilon | .mask | .leaf | .relation .. => .fixed
  | .fold | .stop => if (get i).inPlace then .affine else .other
  | .radix => if get i == .input || get i == .view then .view else .other
  | .co fn =>
    if n.args.all (fun a => get a == .fixed) then .fixed
    else if fn == "identity" && same i then .affine
    else if ["add", "sub", "mul", "div"].contains fn &&
      ((get j == .fixed && same i) || (fn != "div" && get i == .fixed && same j)) then .affine
    else .other
  | _ => .other

def keeps (arity : Nat) (labels : Array (List Nat)) (ns : List Node) : Bool :=
  if arity != 1 then false else
  let st := ns.foldl (fun st n => st.push (entry labels st n)) #[]
  st.back?.any fun e => e.inPlace || e == .view

end TensorEngine.Core.Scalar
