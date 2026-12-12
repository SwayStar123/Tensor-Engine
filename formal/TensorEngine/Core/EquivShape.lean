/- Structural actions: the input degree with the parameters fixed, order, and
   the maps through which a value or a sum of values can be followed. -/
import TensorEngine.Core.Translation

namespace TensorEngine.Core.Equiv
open Term

structure Shape where
  degree : Nat := 0
  value : Option Nat := none
  gather : Bool := false
  order : Bool := false
  deriving Inhabited

def Shape.step (p : Program) (vs : Array Shape) (i : Nat) : Shape := Id.run do
  let x := node p.t i
  let get := fun j => vs.getD j {}
  let args := x.operands.map get
  let sum := (args.map Shape.degree).sum
  let high := (args.map Shape.degree).foldl max 0
  let top : Shape := { degree := if sum == 0 then 0 else 2 }
  match x with
  | .input j _ => return ⟨1, some j, true, j == 0⟩
  | .masked | .draw _ | .slot _ => return { degree := 2 }
  | .fold _ a _ | .stop _ a | .co _ "identity" [a] => return get a
  | .ein _ [a,b] =>
    let gather := (node p.t a matches .pred ..) && p.tag b == "param"
    return { degree := min 2 sum, gather }
  | .co _ "mul" _ | .ein .. => return { degree := min 2 sum }
  | .co _ "add" _ | .co _ "sub" _ | .co _ "neg" _ =>
    return { degree := high, gather := args.all Shape.gather }
  | .co _ "div" [a,b] => return if (get b).degree == 0 then {degree := (get a).degree} else top
  | .co _ "where" [a,b,c] =>
    let gather := p.tag c == "zero" && (get b).gather && (node p.t a).labels.all
      (fun l => (labelOf p.t l).sort != .feature)
    return if (get a).degree == 0 then {degree := high, gather} else top
  | .co _ f [a] =>
    let monotone := ["leaky_relu","sigmoid","exp","tanh","bounded_decay","softplus","sqrt_softplus","sqrt"].contains f
      || f.startsWith "leaky_relu@"
    return {top with order := monotone && (get a).order}
  | .red _ over a _ =>
    let gather := (get a).gather && over.all (fun l => (labelOf p.t l).sort == .position) &&
      (node p.t a matches .co _ "where" _)
    return if ["mean","sum"].contains (p.tag i) then { degree := high, gather } else top
  | .move ls es =>
    let gather := args.all Shape.gather && !["fill", "infinity"].contains (p.tag i)
    let value := match es with
      | [(a,_,.radix ..)] => (get a).value
      | [(a,_,.copy)] =>
        if ls.all fun l => (node p.t a).labels.contains l || (labelOf p.t l).sort == .entries
        then (get a).value else none
      | _ => none
    return { degree := high, value, gather }
  | .recur .. => return { degree := 2 }
  | .leaf _ => return { gather := p.tag i == "param" }
  | _ => return top

def shape (p : Program) : Shape :=
  let vs := (List.range p.t.nodes.size).foldl (fun vs i => vs.push (Shape.step p vs i)) #[]
  vs.getD p.t.root { degree := 2 }

def direct (t : Term) (i : Nat) : Option Nat :=
  match node t i with
  | .input j _ => some j
  | _ => none

def exchange (p : Program) : List Nat :=
  match node p.t p.t.root with
  | .co _ "add" [a,b] | .co _ "mul" [a,b] =>
    if direct p.t a == some 0 && direct p.t b == some 1 then [0,1] else []
  | .move _ ((_,_,.part l ..) :: _) =>
    let ds := p.xs.map Term.names
    if (labelOf p.t l).sort == .feature && ds.all (· == ds.headD []) then List.range ds.length else []
  | _ => []

def scalarFactor (p : Program) : Bool :=
  match node p.t p.t.root with
  | .co _ "mul" [a,b] => direct p.t a == some 0 && p.tag b == "factor"
  | _ => false

def diagonal (p : Program) : Bool :=
  match node p.t p.t.root with
  | .co _ "mul" [a,b] | .co _ "add" [a,b] =>
    direct p.t a == some 0 && (p.tag b == "param" || match node p.t b with
      | .move ls [(j,_,_)] => p.tag j == "param" && ls.all fun l => (labelOf p.t l).sort == .feature
      | _ => false)
  | _ => false

def history (p : Program) : Bool :=
  (node p.t p.t.root).labels.any fun l => (labelOf p.t l).sort == .entries

end TensorEngine.Core.Equiv

namespace TensorEngine.Core.Equiv
open Term

/-- Labels where the coordinate action is obstructed. A fixed leaf indexed by
    the axis must itself be symmetric; a parameter transforms with its inputs. -/
def obstructs (p : Program) (l i : Nat) : Bool :=
  let has := fun ls : List Nat => ls.contains l
  match node p.t i with
  | .leaf ls => has ls && p.tag i != "param"
  | .table ls .. =>
    let axes := ls.reverse.takeWhile fun a => (labelOf p.t a).sort == .feature
    let d := p.detail.getD i {}
    let singleton := d.tag == "literal" && axes.contains l && d.extents.reverse.getD (axes.idxOf l) 1 == 1
    has ls && !singleton
  | .pred ls _ | .draw ls => has ls
  | .red _ over .. => has over && (p.detail.getD i {}).groups != 1
  | .sel _ axis _ => axis == l
  | .move ls es => es.any fun (a,axes,action) =>
    match action with
    | .copy => false
    | .radix xs ys => xs != ys && (has xs || has ys)
    | _ => has axes || (has ls && !has (node p.t a).labels)
  | .opaque .. | .recur .. => true
  | _ => false

def symmetric (p : Program) (l : Nat) : Bool :=
  !(List.range p.t.nodes.size).any (obstructs p l)

/-- Joint permutation for a dim name; for a single output label, all its
    inputs must themselves be fixed to infer a constant slice. -/
def blocked (p : Program) : List String :=
  ((p.y ++ p.xs.flatten).filterMap fun (name,l) => if symmetric p l then none else some name).eraseDups

def identical (p : Program) (given : Array (List Nat)) (shared : Bool) : List Nat :=
  p.y.zipIdx.filterMap fun ((_,l),j) => Id.run do
    if let some origin := (copies p).lookup j then
      return if origin.all (given.getD 0 []).contains then some j else none
    for i in [:p.t.nodes.size] do
      if obstructs p l i then
        match node p.t i with
        | .red .. => pure ()
        | .move _ [(a,_,.affine ..)] =>
          if !shared || p.tag a != "param" || p.tag i == "fill" then return none
        | _ => return none
    if !shared && (List.range p.t.nodes.size).any (fun i => p.tag i == "param" && (node p.t i).labels.contains l)
    then return none
    let mut found := false
    for (dims,i) in p.xs.zipIdx do
      for ((_,a),k) in dims.zipIdx do
        if a == l then
          found := true
          if !(given.getD i []).contains k then return none
    return if found then some j else none

/-- The input edges that transport the output vector. A contraction starts
    a new space unless the whole free feature tuple comes from one factor. -/
def carriers (p : Program) : List Nat := Id.run do
  let mut vs : Array (List Nat) := #[]
  for i in [:p.t.nodes.size] do
    let x := node p.t i
    let read := fun j => vs.getD j []
    let feature := fun l => (labelOf p.t l).sort == .feature
    let inputAxis := fun l => p.xs.any fun dims => dims.any (·.2 == l)
    let mut ins := (x.operands.flatMap read).eraseDups
    match x with
    | .input j _ => ins := [j]
    | .red _ over .. => if over.any (fun l => inputAxis l && feature l) then ins := []
    | .sel .. => ins := []
    | .co _ "where" [_,a,b] => ins := read a ++ read b
    | .co _ "div" _ => if (normalizer p.t x).isSome then ins := []
    | .ein ls args =>
      let free := ls.filter feature
      let whole := args.filter fun a => free.all (node p.t a).labels.contains && !(read a).isEmpty
      if whole.length == 1 then ins := whole.flatMap read else ins := []
    | .recur _ args _ at_ next out =>
      let values := (args.zip at_).filter fun (_,a) =>
        (node p.t a).labels == (node p.t out).labels && (below p.t [next]).contains a
      ins := values.flatMap (fun (a,_) => read a)
    | _ => pure ()
    vs := vs.push ins
  return (List.range p.xs.length).filter (vs.getD p.t.root []).contains

end TensorEngine.Core.Equiv

namespace TensorEngine.Core.Equiv
open Term

/-- A normalising quotient, on its domain. A nonzero offset in the sum
    destroys the fixed-sum identity. -/
def fixedSums (p : Program) : List Nat := Id.run do
  let .co _ "div" [a,b] := node p.t p.t.root | return []
  let d := match node p.t b with
    | .co _ "add" [s,e] => if ["zero","numericZero"].contains (p.tag e) then s else b
    | _ => b
  let .red _ [axis] y true := node p.t d | return []
  if y != a || (p.detail.getD d {}).groups != 1 then return []
  return p.y.zipIdx.filterMap fun ((_,l),j) => if l == axis then some j else none

/-- Independent coordinate scales commute with homogeneous pointwise maps
    and with motion off those coordinates. A pure row-major feature regroup
    may split the independent rows into digits. -/
def coordinateMap (p : Program) : Bool := Id.run do
  if p.xs.length != 1 || p.param then return false
  let mut regroup := false
  let mut direct := true
  for x in p.t.nodes do
    match x with
    | .input .. => pure ()
    | .move _ [(_,_,.radix xs ys)] =>
      let axes := xs ++ ys
      if axes.all (fun l => (labelOf p.t l).sort == .feature) then regroup := true
      else if axes.any (fun l => (labelOf p.t l).sort == .feature) then return false
    | .red _ axes .. =>
      if axes.any (fun l => (labelOf p.t l).sort == .feature) then return false
      direct := false
    | .move ls [(j,_,.copy)] =>
      if ls.any (fun l => (labelOf p.t l).sort == .feature && !(node p.t j).labels.contains l) then return false
    | .move _ [(_,_,.affine ..)] | .move _ [(_,_,.roll ..)] | .co .. | .pred .. | .leaf .. | .table .. =>
      direct := false
    | _ => return false
  if regroup then return direct
  return (p.xs.headD []).map Prod.fst == p.y.map Prod.fst

end TensorEngine.Core.Equiv

namespace TensorEngine.Core.Equiv
open Term

def commonShift (p : Program) (l : Nat) : Bool := Id.run do
  let .co _ "div" [e,_] := node p.t p.t.root | return false
  let .co _ "exp" [a] := node p.t e | return false
  if let .co _ "sub" [_,s] := node p.t a then return !(node p.t s).labels.contains l
  return true

end TensorEngine.Core.Equiv
