/- The sign program at init. The sweep supplies the law of each parameter,
   whether a draw was reused and the histories of transpose pairs. The term
   supplies the source actions and the reductions observed by that sweep. -/
import TensorEngine.Core.ActionPull

namespace TensorEngine.Core.Equiv
open Term

inductive Source where
  | constant
  | addition (broadcast : Bool)
  | factor
  | matrix (transpose growing : Bool)
  | projection
  deriving Inhabited

inductive Reduction where
  | none
  | sum (axes : List Nat)
  | positions
  | product (paired : Bool) (bound : Nat) (left right : List Nat)
  | state (query key axis : Nat)
  deriving Inhabited

structure Projection where
  source : Source := .constant
  reduction : Reduction := .none
  deriving Inhabited

def Projection.spreads (r : Projection) : Bool :=
  match r.reduction with
  | .sum .. | .product .. | .state .. => true
  | _ => false

/-- Look through the scalar multipliers and restored unit digits of a sum. -/
def aggregate (p : Program) : Nat := Id.run do
  let mut i := p.t.root
  for _ in [:p.t.nodes.size] do
    match node p.t i with
    | .co _ "mul" [a,b] =>
      if (p.labels b).isEmpty && (node p.t b matches .leaf _) && p.tag b != "param" then i := a
      else break
    | .move _ [(a,_,.copy)] => i := a
    | _ => break
  return i

def numbers (p : Program) (i : Nat) (labels : List Nat) : List Nat :=
  let slots := (p.xs.getD i []).map Prod.snd
  labels.filterMap fun l => if slots.contains l then some (slots.idxOf l) else none

/-- A state contraction reads a query against the accumulated writes.
    At zero state, only an operand in the fresh write can be its key. -/
def feedback (p : Program) : Option Reduction := do
  let .recur _ args state here nx out := node p.t p.t.root | none
  let .ein _ [q,s] := node p.t out | none
  guard (s == nx)
  let [axis] := (p.bound out).filter p.feature | none
  guard (p.grows axis)
  let bindings := here.zip args
  let qi ← bindings.lookup q
  let query ← direct p.t qi
  let [k] := here.filter (fun a => p.labels a == p.labels q && (below p.t [nx] (some state)).contains a)
    | none
  let key ← direct p.t (← bindings.lookup k)
  let [j] := numbers p query [axis] | none
  return .state query key j

def projection (p : Program) : Projection := Id.run do
  if let some b := added p then
    let broadcast := p.y.any fun (_,l) => !(p.labels b).contains l
    return {source := .addition broadcast}
  if let some reduction := feedback p then return {reduction}
  let i := aggregate p
  let axes := (p.bound i).filter p.feature
  let growing := axes.filter p.grows
  match node p.t i with
  | .red _ over a _ =>
    if direct p.t a == some 0 then
      if !growing.isEmpty then return {reduction := .sum (numbers p 0 (over.filter p.grows))}
      if over.any p.grows then return {reduction := .positions}
  | .ein _ [a,b] =>
    if let .input 0 _ := node p.t a then
      if let .input 1 _ := node p.t b then
        if !growing.isEmpty then
          let left := numbers p 0 growing
          let right := numbers p 1 growing
          return {reduction := .product (pairAxes p i).isSome axes.length left right}
    if (node p.t a matches .table ..) && direct p.t b == some 0 && (p.bound i).any p.grows then
      return {reduction := .positions}
  | _ => pure ()
  if p.param then
    for j in [:p.t.nodes.size] do
      if let .ein _ [a,b] := node p.t j then
        let contracted := (p.bound j).filter p.feature
        if p.tag b == "param" then
          if matrix p b then
            let sides := (p.labels b).zip (p.detail.getD b {}).sides
            let transposed := sides.any fun (l,side) => side == "out_dims" && contracted.contains l
            return {source := .matrix transposed (contracted.any p.grows)}
          if !contracted.isEmpty && (below p.t [a]).any (fun n => (direct p.t n).isSome) then
            return {source := .factor}
        if !contracted.isEmpty && (below p.t [b]).any (fun n => p.tag n == "param") &&
            (p.labels a).any (fun l => (labelOf p.t l).sort == .entries) then
          return {source := .projection}
  return {}

namespace Sign

/-- The extension of a symmetric draw to a simultaneous input flip, and
    the Gaussian leaf convention, are supplied by the init model. -/
structure Law where
  zero : Bool
  symmetric : Bool
  reread : Bool
  data : Bool
  gaussian : Bool
  after : Bool

def generic : Sign → Sign
  | .zero | .even => .even
  | _ => .unknown

def ownMixed : Sign → Sign
  | .odd => .unknown
  | a => a

def parameter (law : Law) (x w : Sign) : Source → Sign
  | .constant => .even
  | .projection => if law.zero then .zero else .even
  | .factor => if law.zero then .even else w
  | .addition _ =>
    if law.zero then .zero
    else if law.data || !law.symmetric then .even
    else if law.reread then w else if x == .odd then .odd else .even
  | .matrix _ growing =>
    if law.zero then .zero else if growing && !law.gaussian then generic w else w

/-- The transpose correction has sign f · x · leaf(f) under each flip.
    The fed vector's own signs are not signs of its Gaussian leaf. -/
def correction (y x w fed : Sign) (own : Bool) : Option Code :=
  let build : StateT Code (Except String) Nat := do
    let _ ← emit (.gen 0)
    let main ← emit (source y)
    let f ← emit (source fed)
    let dx ← emit (source x)
    let leaf ← emit (.bil (← emit (source (if own then .even else fed))) (← emit (source w)))
    let z ← emit (.bil (← emit (.bil f dx)) leaf)
    emit (.lin [(1,main),(1,z)])
  match build.run {sound := rfl} with
  | .error _ => none
  | .ok (k,c) => some {c with refs := #[k]}

def corrected (y x w fed : Sign) (own : Bool) : Sign :=
  match correction y x w fed own with
  | none => .unknown
  | some c => c.sign 0

def initial (p : Program) (law : Law) (own : Bool) (xs : Array Sign) (w fed : Sign) : Sign :=
  let r := projection p
  let gaussian := (r.source matches .matrix ..) && law.gaussian
  let inputs := if gaussian && own then xs.map (fun _ => Sign.even) else xs
  let y := result p (if p.param then inputs.push (parameter law (xs.getD 0 .unknown) w r.source) else inputs)
  match r.source with
  | .matrix _ growing =>
    if law.zero then .zero
    else if law.after && gaussian then corrected y (xs.getD 0 .unknown) w fed own
    else if law.after then
      if generic y == .even && generic fed == .even then .even else .unknown
    else if growing && !gaussian && own then ownMixed y else y
  | .addition broadcast =>
    if broadcast && own && law.symmetric && !law.data && !law.reread && !law.zero then ownMixed y else y
  | _ => if own && r.spreads then ownMixed y else y

end Sign
end TensorEngine.Core.Equiv
