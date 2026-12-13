/- A translation is indexed by all coordinates except those held constant by
   the generator. Preserve its identity through centring, and the identity of
   its exponential factor through the normalising sum. -/
import TensorEngine.Core.Equiv

namespace TensorEngine.Core.Equiv
open Term

inductive Axis where
  | positions | features | keys
  deriving BEq

def Axis.holds (a : Axis) (k : Kind) : Bool :=
  match a with
  | .positions => k == .batch || k == .position || k == .key
  | .features => k == .feature
  | .keys => k == .key

inductive Shift where
  | fixed | same | translated | scaled | unknown
  deriving BEq, Inhabited

namespace Shift

def plus (sub : Bool) (x y : Shift) : Shift :=
  match x, y with
  | .fixed, .same => if sub then .translated else .same
  | .fixed, .translated => .translated
  | .same, .fixed => .same
  | .same, .same => if sub then .fixed else .translated
  | .fixed, .fixed => .fixed
  | .scaled, .scaled => .scaled
  | .translated, .fixed | .translated, .same | .same, .translated | .translated, .translated => .translated
  | _, _ => .unknown

def reduce (f : String) : Shift → Shift
  | .fixed => .fixed
  | .same => if ["mean","max","min"].contains f then .same else if f == "sum" then .translated else .unknown
  | .translated => if ["mean","max","min","sum"].contains f then .translated else .unknown
  | .scaled => if ["mean","max","min","sum"].contains f then .scaled else .unknown
  | _ => .unknown

def equalTotals (d : Detail) : Bool := Id.run do
  let rows :: rest := d.extents | return false
  let cols := rest.prod
  if rows == 0 || cols == 0 || rows * cols != d.values.size then return false
  let total := fun j => ((List.range cols).map fun k => d.values.getD (j * cols + k) 0).sum
  return (List.range rows).all fun j => total j == total 0

def constantFactors (p : Program) (axis : Axis) : Array Bool := Id.run do
  let held := fun l => axis.holds (labelOf p.t l).sort
  let mut vs : Array Bool := #[]
  for i in [:p.t.nodes.size] do
    let x := node p.t i
    let fixed := !(x.labels.any held) || match x with
      | .co .. => x.operands.all (vs.getD · false)
      | .table ls rows .. =>
        (axis == .positions && rows == some 1) || ls.all (fun l => !held l || !varies p i l)
      | .leaf ls => p.tag i != "param" && ls.all (fun l => !held l || !varies p i l)
      | _ => false
    vs := vs.push fixed
  return vs

def step (p : Program) (slot : Nat) (axis : Axis) (constants : Array Bool) (vs : Array Shift) (i : Nat) : Shift := Id.run do
  let x := node p.t i
  if let some j := p.slot i then return if slot == j then .same else .fixed
  let read := fun j => vs.getD j .unknown
  let held := fun l => axis.holds (labelOf p.t l).sort
  let independent := fun j => constants.getD j false
  let args := x.operands
  let active := args.filter fun j => read j != .fixed
  if active.isEmpty then return .fixed
  match x with
  | .stop _ a | .fold _ a _ | .co _ "identity" [a] => return read a
  | .co _ "sub" [a,b] => return plus true (read a) (read b)
  | .co _ "add" [a,b] => return plus false (read a) (read b)
  | .co _ "where" [g,a,b] =>
    if read g == .fixed && (node p.t b matches .masked) && read a == .same then return .same
  | .co _ "exp" [a] => if read a == .same then return .scaled
  | .co _ "div" [a,b] =>
    if read a == .scaled && read b == .scaled then return .fixed
    if read b == .fixed && independent b && [.same,.translated].contains (read a) then return .translated
  | .red _ over a _ =>
    if over.all held then return reduce (p.tag i) (read a)
  | .co _ "mul" _ | .ein .. =>
    if let [j] := active then
      if [.same,.translated].contains (read j) then
        if args.all (fun a => a == j || independent a) then return .translated
        if let .ein ls [a,b] := x then
          let d := p.detail.getD a {}
          if axis == .positions && b == j && d.tag == "literal" && d.extents.length == 2 &&
              (p.labels a).length == 2 && (p.labels a).all held && equalTotals d then
            if let [r,k] := p.labels a then
              if ls.contains r && !ls.contains k && (p.labels b).contains k then return .translated
  | .move _ edges =>
    if let [j] := active then
      if [.same,.translated].contains (read j) then
        for (_,axes,action) in edges do
          match action with
          | .copy => pure ()
          | .radix _ ys =>
            if (axes ++ ys).any held && !(axes ++ ys).all held then return .unknown
          | .part l .. => if held l then return .unknown
          | .roll l .. | .slice l .. | .gather l .. => if held l && !axes.all held then return .unknown
          | .pick .. => pure ()
          | .affine w tap frames =>
            if (held w || tap.any held) && !(axes.all held && frames.all fun f => f.lo == .lit 0 && f.hi == .lit 0)
            then return .unknown
          | _ => return .unknown
        return .translated
  | _ => pure ()
  return .unknown

def infer (p : Program) (slot : Nat) (axis : Axis) : Shift :=
  let constants := constantFactors p axis
  let vs := (List.range p.t.nodes.size).foldl (fun vs i => vs.push (step p slot axis constants vs i)) #[]
  vs.getD p.t.root .unknown

end Shift

/-- A slice sign survives if only even functions of that slice enter its
    cross-coordinate statistics. A group partition need not commute with a permutation. -/
def slice (p : Program) (l : Nat) : Bool := Id.run do
  let mut signs := #[]
  let mut mixed := false
  for i in [:p.t.nodes.size] do
    let x := node p.t i
    let read := fun j => signs.getD j Sign.unknown
    let args := x.operands.map read
    let mut s := Sign.even
    if let .input 0 _ := x then s := .odd
    else if !(args.all (· == .even)) then
      match x, args with
      | .co _ "sq" _, [.odd] => s := .even
      | .co _ "mul" _, [.even,.odd] | .co _ "mul" _, [.odd,.even] | .co _ "div" _, [.odd,.even] => s := .odd
      | _, _ => s := .unknown
    if let .red _ axes _ _ := x then
      if axes.contains l then
        if (p.detail.getD i {}).groups != 1 || !axes.all (fun a => (labelOf p.t a).sort == .feature) then return false
        mixed := true
    match x with
    | .draw _ | .move .. | .sel .. | .recur .. | .pred .. | .table .. => return false
    | _ => pure ()
    if let .leaf ls := x then
      if ls.contains l && p.tag i != "param" then return false
    signs := signs.push s
  return mixed && signs.getD p.t.root .unknown == .odd

/-- A pure sequence of broadcasts and digit joins supplies the axes of copies.
    A repeated axis packs the original digit with a new broadcast digit. -/
def copies (p : Program) : List (Nat × Option Nat) := Id.run do
  if p.xs.length != 1 then return []
  let src := (p.xs.headD []).map Prod.snd
  let mut born := []
  let mut repeated := []
  for x in p.t.nodes do
    match x with
    | .input 0 _ => pure ()
    | .move ls [(j,_,.copy)] =>
      born := born ++ ls.filter fun l => !(node p.t j).labels.contains l
    | .move _ [(_,_,.radix [a,b] [c])] =>
      if src.contains a && born.contains b then repeated := (c, src.idxOf a) :: repeated else return []
    | _ => return []
  return p.y.zipIdx.filterMap fun ((_,l),k) =>
    if born.contains l then some (k, none) else (repeated.lookup l).map fun i => (k,some i)

end TensorEngine.Core.Equiv
