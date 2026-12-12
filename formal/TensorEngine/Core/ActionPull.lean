/- Pull loss stabilizers back through a labelled expression. A shift may
   disappear, pass on the same fibre or become constant on a different one.
   A selection cell supplies local identities only. -/
import TensorEngine.Core.CopyAction
import TensorEngine.Core.Homogeneous

namespace TensorEngine.Core.Equiv
open Term

def allActions := ["any", "scale", "position", "keys", "features"]

def extent : Size → Option Int
  | .lit n => some n
  | .add a b => do return (← extent a) + (← extent b)
  | .mul a b => do return (← extent a) * (← extent b)
  | .div a b => do
    let d ← extent b
    guard (d > 0)
    return (← extent a) / d
  | _ => none

def oneFibre (p : Program) (axes : List Nat) (groups : Nat) : Bool :=
  let sizes := axes.mapM fun l => extent (labelOf p.t l).extent
  sizes.any fun ns => ns.prod == (groups : Int)

/-- Singletons and contractions with a copied operand may remove an
    argument entirely. The other paths from that argument still count. -/
def erased (p : Program) (g : Given) (scale : Bool) (slot : Nat) : Bool := Id.run do
  let mut vs : Array Bool := #[]
  for i in [:p.t.nodes.size] do
    let x := node p.t i
    let mut live := p.slot i == some slot || x.operands.any (vs.getD · false)
    match x with
    | .co _ "sub" [a,b] =>
      if let .red _ axes u _ := node p.t b then
        if a == u && p.tag b == "mean" && oneFibre p axes (p.detail.getD b {}).groups then
          live := false
    | .co _ "div" .. =>
      if let some k := normalAxis p i then
        if oneFibre p [k] 1 then live := false
    | .ein .. =>
      if collapsed p g i (scale && i == body p) == some slot then live := false
    | _ => pure ()
    vs := vs.push live
  return !vs.getD p.t.root true

/-- Adding an arbitrary parameter table gives a shift on any fibre over
    which the table lookup is constant. -/
def added (p : Program) : Option Nat := do
  let .co _ "add" [x,b] := node p.t (body p) | none
  guard (p.param && (direct p.t x).isSome)
  match node p.t b with
  | .leaf _ => guard (p.tag b == "param")
  | .move _ [(w,_,_)] => guard (p.tag w == "param")
  | .ein _ [ids,w] => guard (p.tag ids == "lookup" && p.tag w == "param")
  | _ => none
  return b

def hiddenAddition (p : Program) (paired : Bool) (out : List String) : Bool := Id.run do
  let some b := added p | return false
  let positions := out.contains "position"
  let keys := out.contains "keys"
  if let .ein _ [ids,_] := node p.t b then
    let d := p.detail.getD ids {}
    let [_,cols] := d.extents | return false
    if cols == 0 then return false
    let uniform := fun k => (List.range d.values.size).all fun j =>
      d.values.getD j 0 == d.values.getD (j / k * k) 0
    return (positions && uniform d.values.size) || (keys && uniform cols)
  let ls := p.labels b
  return ls.all p.feature && (positions || (keys && (paired || ls.isEmpty)))

structure Selection where
  scores : Nat
  values : Nat
  normalized : Bool
  offset : Bool
  count : Nat
  biased : Bool

/-- Recognise a selected product and division by its own sum. The predicate
    must select on that product's score, possibly plus a fixed ranking bias. -/
def selection (p : Program) : Option Selection := do
  let .co _ "mul" [i,c] := node p.t p.t.root | none
  guard ((p.labels c).isEmpty && (below p.t [c]).all (fun n => (p.slot n).isNone))
  let .ein ls [a,v] := node p.t i | none
  let some values := direct p.t v | none
  let (w,den) := match node p.t a with
    | .co _ "div" [u,d] => (u, some d)
    | _ => (a, none)
  let .co _ "mul" [s,g] := node p.t w | none
  let some scores := direct p.t s | none
  let .sel _ k rank := node p.t g | none
  guard (p.feature k && !ls.contains k && (p.labels v).contains k && (p.bound i).eraseDups == [k])
  if rank != s then
    let .co _ "add" [j,b] := node p.t rank | none
    guard (j == s && (below p.t [b]).all (fun n => (p.slot n).isNone))
  let offset ← match den with
    | none => some false
    | some d => do
      let .co _ "add" [r,e] := node p.t d | none
      let .red _ [axis] y true := node p.t r | none
      guard (y == w && k == axis && p.tag r == "sum" && (p.detail.getD r {}).groups == 1)
      guard ((node p.t e).operands.isEmpty && (p.slot e).isNone)
      some (p.tag e != "zero")
  return ⟨scores, values, den.isSome, offset, (p.detail.getD g {}).groups, rank != s⟩

def Selection.pull (s : Selection) (slot : Nat) (scale : Bool) : List String :=
  if slot == s.values then (if scale then ["scale"] else [])
  else if slot != s.scores || s.offset then []
  else if s.normalized && s.count == 1 then "local" :: allActions
  else if !s.normalized && !scale then []
  else if s.biased then ["local","scale"] else ["scale"]

def shiftProof (p : Program) : Bool := Id.run do
  let some n := normalizer p.t (node p.t p.t.root) | return true
  if (labelOf p.t n.axis).sort != .key || n.extra then return true
  match node p.t n.logits with
  | .input .. => return p.facts.contains "softmax_shift_invariant"
  | .co _ "where" [g,_,_] =>
    if let .pred _ (.le k _) := node p.t g then
      return k == n.axis && p.facts.contains "causal_softmax_shift_invariant"
    return false
  | _ => return false

def translations (p : Program) (slot : Nat) (out : List String) : List String := Id.run do
  if p.unplaced then return []
  if p.storage then
    let .move ls [(j,_,.radix [] [])] := node p.t p.t.root | return []
    let rank := (p.detail.getD j {}).rank
    if direct p.t j != some slot || (rank != 0 && rank != ls.length) then return []
    return if out.contains "position" then ["position"] else []
  if !shiftProof p then return []
  if let some (_,k) := pairAxes p (body p) then
    let .ein _ [_,b] := node p.t (body p) | return []
    if direct p.t b == some slot && (p.labels b).contains k && out.contains "keys" &&
        p.facts.contains "contract_key_shift" &&
        Shift.infer p slot .keys == .translated then return ["position"]
    return []
  let implicitAxis := match node p.t p.t.root with
    | .move _ ((_,_,.part l ..) :: _) => p.feature l
    | _ => scalarFactor p || !(copies p).isEmpty
  let mut kinds := []
  for (axis,name) in [(Axis.positions, "position"), (.features, "features"), (.keys, "keys")] do
    let action := Shift.infer p slot axis
    if axis == .keys && action == .translated && !implicitAxis && !p.t.labels.any (·.sort == .key) then
      continue
    if action == .fixed || (out.contains name && (action == .same || action == .translated)) then
      kinds := name :: kinds
  return kinds

/-- A common scale at one position only commutes with a radial projection
    if the statistic does not also read other positions. -/
def scaleFree (p : Program) (floor : Bool) (slot : Nat) : Bool := Id.run do
  if p.storage then return false
  let mut statistic := false
  for x in p.t.nodes do
    match x with
    | .red _ over .. =>
      if !over.all p.feature then return false
      statistic := true
    | .co .. | .leaf _ | .input .. => pure ()
    | _ => return false
  if !statistic then return false
  let w := Weight.infer p floor
  return coeff w.degree slot == 0 && w.ties.all (fun f => coeff f slot == 0)

def invariances (p : Program) (g : Given) (out : List String) (floor paired : Bool) : List (List String) :=
  let scale := out.contains "scale"
  let ignored := if out.contains "any" then allActions else []
  let outputs := (List.range p.xs.length).map fun slot => Id.run do
    if let some s := selection p then
      return (ignored ++ s.pull slot scale).eraseDups
    let mut kinds := ignored ++ translations p slot out
    if scaleFree p floor slot || (scale && (shape p).value == some slot && (shape p).order) then
      kinds := "scale" :: kinds
    let ds := p.xs.getD slot []
    if erased p g scale slot || (!p.storage && kinds.contains "features" && oneFibre p (ds.map Prod.snd) 1) then
      return allActions
    return kinds.eraseDups
  if p.param then outputs ++ [if hiddenAddition p paired out then allActions else ignored] else outputs

end TensorEngine.Core.Equiv
