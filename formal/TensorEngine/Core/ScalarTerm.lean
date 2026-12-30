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
  | leaf (sign : Sign) (fixed : Bool)  -- a finite table, its entries of this sign (executed or stated); fixed: the
    -- same in both executions compared, else a buffer that may move between them
  | draw  -- a finite sample, held fixed like the batch: one realisation in both executions compared
  | sel (axis : Nat)
  | partialSel (axis : Nat)
  | relation (op : String) (i j left right : Nat)
  | co (fn : String)
  | sharedMul
  | clamp (q : Rat)
  | red (how : String) (axes : List Nat) (localOnly singleton : Bool) (groups : Nat) (nonempty : Bool)
  | ein
  | patch
  | copy
  | cat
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

structure Program where
  nodes : List Node
  arity : Nat
  labels : Array (List Nat)
  deriving Inhabited

def Program.valid (p : Program) (count : Nat) : Bool :=
  let slots := p.nodes.filterMap fun n => match n.op with
    | .input k _ => some k
    | _ => none
  !p.nodes.isEmpty && p.labels.size == p.nodes.length && slots.eraseDups.length == slots.length &&
  p.nodes.zipIdx.all fun (n,i) =>
    let ls := p.labels[i]?.getD []
    let args := n.args
    let size := args.length
    let src := p.labels[args.headD i]?.getD []
    args.all (· < i) && ls.all (· < count) && ls.eraseDups.length == ls.length &&
    match n.op with
    | .input k _ => size == 0 && k < p.arity
    | .param k _ => size == 0 && k == p.arity
    | .co "where" => size == 3
    | .co "add" | .co "sub" | .co "mul" | .co "div" | .co "min" | .co "max"
    | .sharedMul | .fold | .loop => size == 2
    | .co _ => size > 0
    | .clamp _ | .patch | .copy | .radix | .stop | .alias => size == 1
    | .sel a | .partialSel a => size == 1 && src.contains a
    | .relation _ a b .. => size == 0 && ls.contains a && ls.contains b
    | .red _ axes _ _ groups _ => size == 1 && 0 < groups &&
        axes.all src.contains && axes.eraseDups.length == axes.length
    | .ein | .cat => size > 0
    | .unsupported => true
    | _ => size == 0

structure Env where
  precision : Precision
  zeros : List Bool
  row : Option Sign := none
  statistic : Option Sign := none
  measured : Option Nat := none

def clampSign (x q : Sign) : Sign :=
  ⟨x.nn || q.nn, x.np && q.np, x.pos || q.pos, x.neg && q.neg⟩

def normFloor (q : Rat) (p : Precision) (x : Fact) : Fact :=
  let limit := literal p q
  { x with
    range := { sign := clampSign x.sign limit, finite := x.range.finite }
    floor := some limit.pos
    dominated := x.hasZeroSlice && limit.pos
    form := .other }

-- A floor belongs to a normaliser's output: scaling, shifting and division keep it; a function, reduction or contraction of it does not.
def unary (fn : String) (i : Nat) (x : Fact) : Fact :=
  let range := activation fn x.range
  let form := if fn == "sq" then Form.square i else .other
  { x with
    range
    form
    floor := none
    raw := false
    safe := x.safe && x.range.finite && range.finite
    -- a zero slice of the operand stays one unless the output is positive on its range (e.g. exp at a zero input)
    zeroSlice := x.hasZeroSlice && !range.sign.pos }

def atNode (st : Array Fact) (i : Nat) := st[i]?.getD top

def transfer (env : Env) (st : Array Fact) (node : Node) : Fact :=
  let get := atNode st
  let i := node.args.getD 0 st.size
  let j := node.args.getD 1 st.size
  let x := get i
  let y := get j
  match node.op with
  | .input k r =>
    let sign := if env.zeros.getD k false then zero else if env.measured == some st.size then env.row.getD r.sign else r.sign
    { range := { r with sign }, raw := true }
  | .param k fixed =>
    { form := if fixed then .fixed else .other
      range := { sign := if env.zeros.getD k false then zero else {} } }
  | .const q =>
    { form := .literal (q != 0) (decide (0 ≤ q)), range := { sign := literal env.precision q } }
  | .epsilon => { form := .literal true true, range := { sign := positive } }
  | .mask => { range := { finite := false, masked := true } }
  | .leaf sign _ => { range := { sign } }
  | .draw => {}
  | .state => { zeroSlice := true }
  | .partialSel _ => { safe := x.safe, range := { sign := { nn := true } }, zeroSlice := x.hasZeroSlice }
  | .relation .. => { range := { sign := { nn := true }, bounds := some (0,1) } }
  | .sel axis =>
    { safe := x.safe, form := .selector axis, range := { sign := { nn := true } }, zeroSlice := x.hasZeroSlice }
  | .co "where" =>
    let z := get (node.args.getD 2 st.size)
    { safe := x.safe && y.safe && z.safe
      range := { sign := y.sign.join z.sign, finite := y.range.finite && z.range.finite }
      zeroSlice := y.hasZeroSlice || z.hasZeroSlice }
  | .co "add" => add x y false
  | .co "sub" => add x y true
  | .co "mul" => product i j x y
  | .sharedMul =>
    { combine x y with range := { sign := { nn := true } }, zeroSlice := x.hasZeroSlice || y.hasZeroSlice }
  | .co "div" => divide x y
  | .co "rsqrt" =>
    let statZero := match x.form with
      | .shifted k _ _ => (get k).hasZeroSlice
      | _ => false
    reciprocalRoot x statZero
  | .co fn =>
    if node.args.length == 1 then unary fn i x
    else { top with dominated := x.dominated || y.dominated, zeroSlice := x.hasZeroSlice || y.hasZeroSlice }
  | .clamp q => normFloor q env.precision x
  | .red how axes localOnly _ groups nonempty =>
    let measured := if env.measured == some st.size then env.statistic else none
    if nonempty && (how == "mean" || how == "sum") then
      reduce get i axes (how == "mean") localOnly groups measured
    else
      -- A missing support witness costs the sign and divisor guard, not the statistic or its epsilon.
      let form := if how == "mean" || how == "sum" then
        (reduce get i axes false false groups none).form else .other
      -- An all-zero operand over a possibly empty set gives zeros or NaN: the zero slice stays (eps dominance).
      { top with form, dominated := x.dominated, zeroSlice := x.hasZeroSlice }
  | .ein =>
    let acc := node.args.foldl (fun a b => product st.size b a (get b)) { range := { sign := positive } }
    { acc with form := .other, floor := none }
  | .alias | .stop => x
  | .fold => if i == j then { safe := x.safe, zeroSlice := true } else x
  | .cat => node.args.drop 1 |>.foldl (fun acc k => cat acc (get k)) x
  | .copy | .radix => { x with raw := false, form := .other }
  | .patch =>
    { safe := x.safe, range := { sign := x.sign.join zero, finite := x.range.finite }, zeroSlice := x.hasZeroSlice }
  | .loop => { safe := x.safe && y.safe, zeroSlice := x.hasZeroSlice || y.hasZeroSlice }
  | .unsupported => { top with zeroSlice := true }

def facts (env : Env) (program : List Node) : Array Fact :=
  program.foldl (fun st node => st.push (transfer env st node)) #[]

def Op.isDiv : Op → Bool
  | .co "div" => true
  | _ => false

def Op.isRsqrt : Op → Bool
  | .co "rsqrt" => true
  | _ => false

/-- The nodes `w` reads, itself included. -/
def ancestors (ns : List Node) (w : Nat) : Array Bool :=
  ns.zipIdx.foldr (fun (n, i) acc => if acc.getD i false then n.args.foldl (·.setIfInBounds · true) acc else acc)
    ((Array.replicate ns.length false).setIfInBounds w true)

/-- A fact with its failure forgotten: a transfer over these reads only its node's own guard. -/
def Fact.bare (f : Fact) : Fact := { f with safe := true }

/-- Every node passes its own guard (`st` is the program's facts), but the computation of a row weight `w` after its
    scores `s` (`skip`), guarded by its row. A division or reciprocal root is exempt only as the weight itself. -/
def divisorsSafe (env : Env) (st : Array Fact) (ns : List Node) (skip : Option (Nat × Nat)) : Bool :=
  let row := skip.map (ancestors ns ·.1) |>.getD #[]
  ns.zipIdx.all fun (n, i) => (transfer env ((st.extract 0 i).map Fact.bare) n).safe ||
    match skip with
    | some (w, s) => (n.op.isDiv && w == i) || (!n.op.isDiv && !n.op.isRsqrt && decide (s < i) && row.getD i false)
    | none => false

/-- Some clamp or reciprocal root is set by its epsilon at a possible zero slice (`normFloor`'s or `reciprocalRoot`'s
    `dominated`), as far as the facts' zero-slice bits track one. -/
def anyDominated (st : Array Fact) : Bool := st.any (·.dominated)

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
  | .const _ | .epsilon | .mask | .leaf .. | .relation .. => .fixed
  | .fold => if i != j && (get i).inPlace then .affine else .other
  | .stop => if (get i).inPlace then .affine else .other
  | .radix => if get i == .input || get i == .view then .view else .other
  | .co fn =>
    if n.args.all (fun a => get a == .fixed) then .fixed
    else if fn == "identity" && same i then .affine
    else if ["add", "sub", "mul"].contains fn &&
      ((get j == .fixed && same i) || (get i == .fixed && same j)) then .affine
    else .other
  | _ => .other

def keeps (arity : Nat) (labels : Array (List Nat)) (ns : List Node) : Bool :=
  if arity != 1 then false else
  let st := ns.foldl (fun st n => st.push (entry labels st n)) #[]
  st.back?.any fun e => e.inPlace || e == .view

end TensorEngine.Core.Scalar
