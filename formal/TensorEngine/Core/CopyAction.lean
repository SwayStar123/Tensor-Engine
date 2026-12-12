/- Fixed points of label permutations. A normalized sum along a copied
   digit is a constant vector, even on the other digits. -/
import TensorEngine.Core.EquivShape

namespace TensorEngine.Core.Equiv

open Term

structure Given where
  copies : Array (List Nat)
  sums : Array (List Nat)
  shared : Bool

def held (p : Program) (ins : Array (List Nat)) (j l : Nat) : Bool :=
  (ins.getD j []).any fun k => ((p.xs.getD j [])[k]?).any (·.2 == l)

/-- Summing identical values against weights of fixed sum eliminates
    the weights. Without target coordinates the sum acts by a scalar. -/
def collapsed (p : Program) (g : Given) (i : Nat) (scale : Bool) : Option Nat := do
  let .ein _ [a,b] := node p.t i | none
  let .input ia la := node p.t a | none
  let .input ib lb := node p.t b | none
  let axes := p.bound i
  guard (!axes.isEmpty && axes.all (fun l => p.feature l && la.contains l && lb.contains l))
  let read := fun j => (direct p.t j).toList
  let [v] := vectors p i [a,b] read | none
  let w := if v == ia then ib else ia
  guard (axes.all (held p g.copies v))
  let scalar := scale && (p.labels (if w == ia then a else b)).all (fun l => !p.feature l || axes.contains l)
  guard (scalar || axes.any (held p g.sums w))
  return w

def fixedAlong (p : Program) (g : Given) (vs : Array (List Nat)) (i l : Nat) : Bool := Id.run do
  let x := node p.t i
  let constant := fun a => !(p.labels a).contains l || (vs.getD a []).contains l
  match x with
  | .input j _ => return held p g.copies j l
  | .leaf _ => return if p.tag i == "param" then g.shared else !varies p i l
  | .table .. => return !varies p i l
  | .shape .. => return p.tag i == "zero"
  | .pred .. | .draw .. | .opaque .. | .slot .. | .recur .. => return false
  | .co _ "div" [a,_] =>
    if let some k := normalAxis p i then
      if (vs.getD a []).contains k then return true
  | .ein _ [a,b] =>
    if let some w := collapsed p g i false then
      return constant (if direct p.t a == some w then b else a)
  | .sel _ axis _ => if axis == l then return false
  | .move _ edges =>
    for (a,xs,act) in edges do
      match act with
      | .copy => if !constant a then return false
      | .radix axes ys =>
        if axes != ys && ys.contains l then
          if !axes.all (vs.getD a []).contains then return false
        else if !constant a then return false
      | .affine win tap frames =>
        if win == l || tap == some l then
          if !xs.all (vs.getD a []).contains then return false
          if !(frames.all fun f => nonpositive f.lo && nonpositive f.hi) then return false
        else if !constant a then return false
      | .roll out .. | .slice out .. | .gather out .. =>
        if out == l then
          if !xs.all (vs.getD a []).contains then return false
        else if !constant a then return false
      | .part out .. => if out == l || !constant a then return false
      | _ => if !constant a then return false
    return true
  | _ => pure ()
  return x.operands.all constant
where
  nonpositive : Size → Bool
    | .lit n => n ≤ 0
    | .round _ q => q ≤ 0
    | _ => false

def identical (p : Program) (given : Given) : List Nat := Id.run do
  if p.storage then return []
  let mut vs : Array (List Nat) := #[]
  for i in [:p.t.nodes.size] do
    vs := vs.push ((p.labels i).filter (fixedAlong p given vs i))
  let result := vs.getD p.t.root []
  let created := copies p
  return p.y.zipIdx.filterMap fun ((_,l),j) =>
    if result.contains l && ((created.lookup j).isSome || p.xs.flatten.any (·.2 == l)) then some j else none

end TensorEngine.Core.Equiv
