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

/-- Peel a fixed scalar on either side of a product. -/
def body (p : Program) : Nat := Id.run do
  let mut i := p.t.root
  for _ in [:p.t.nodes.size] do
    match node p.t i with
    | .co _ "mul" [a,b] =>
      if (p.labels b).isEmpty && p.tag b == "factor" then i := a
      else if (p.labels a).isEmpty && p.tag a == "factor" then i := b
      else break
    | _ => break
  return i

/-- Transposing a pair contraction exchanges its two position axes. -/
def pairAxes (p : Program) (i : Nat) : Option (Nat × Nat) := do
  let .ein ls [a,b] := node p.t i | none
  let .input _ left := node p.t a | none
  let .input _ right := node p.t b | none
  let [q] := left.filter fun l => !right.contains l | none
  let [k] := right.filter fun l => !left.contains l | none
  guard (ls.contains q && ls.contains k && (labelOf p.t q).sort == .position &&
    (labelOf p.t k).sort == .key && left.map (fun l => if l == q then k else l) == right)
  return (q,k)

def exchange (p : Program) : List Nat :=
  match node p.t (body p) with
  | .ein _ [a,b] => Id.run do
    let some (q,k) := pairAxes p (body p) | return []
    let count := fun l => p.counts.ids.getD l 0
    if count q == 0 || count q != count k || p.counts.keys != p.counts.queries ||
        p.counts.explicitKey then return []
    return [a,b].filterMap (direct p.t)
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

/-- The suffix of the storage shape is broadcast against the named labels.
    All digits of a packed axis use the same test. -/
def Detail.constantAt (d : Detail) (slot : Nat) : Bool := Id.run do
  if d.tag != "literal" || d.values.isEmpty then return false
  let mut k := slot
  let mut axis := 0
  for width in d.widths do
    if k < width then break
    axis := axis + 1
    k := k - width
  let fromEnd := d.widths.length - axis
  if fromEnd == 0 then return false
  if fromEnd > d.extents.length then return true
  let extents := d.extents.reverse
  let step := (extents.take (fromEnd - 1)).prod
  let n := extents.getD (fromEnd - 1) 0
  if n == 0 || step == 0 then return false
  return (List.range d.values.size).all fun j =>
    d.values.getD j 0 == d.values.getD (j - (j / step % n) * step) 0

def varies (p : Program) (i l : Nat) : Bool :=
  let ls := p.labels i
  ls.contains l && !(p.detail.getD i {}).constantAt (ls.idxOf l)

/-- Labels where the coordinate action is obstructed. A fixed leaf indexed by
    the axis must itself be symmetric; a parameter transforms with its inputs. -/
def obstructs (p : Program) (l i : Nat) : Bool :=
  let has := fun ls : List Nat => ls.contains l
  match node p.t i with
  | .leaf _ => p.tag i != "param" && varies p i l
  | .table .. => varies p i l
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

/-- A parameter contraction can introduce a fresh space even if no output
    axis remains. Taps shared with the value channels preserve their space. -/
def matrix (p : Program) (i : Nat) : Bool :=
  let d := p.detail.getD i {}
  d.tag == "param" && d.sides.contains "in_dims"

/-- Which argument supplies the transported vector. A new copy of a bound
    digit is not an independent output feature. -/
def vectors (p : Program) (i : Nat) (args : List Nat) (read : Nat → List Nat) : List Nat := Id.run do
  let free := (p.labels i).filter p.feature
  let factors := args.filter fun j => !(read j).isEmpty
  if args.any (matrix p) then return []
  if let [a,b] := factors then
    if (pairAxes p i).isSome then return []
    let axes := (p.bound i).filter p.feature
    if !axes.isEmpty then
      for l in free do
        if let .axis source := (labelOf p.t l).extent then
          if axes.contains source && (p.labels a).contains source && !(p.labels a).contains l then return read a
      let left := (p.labels a).filter p.feature
      let right := (p.labels b).filter p.feature
      if left.take axes.length == axes && right.take axes.length == axes &&
          left.drop axes.length ++ right.drop axes.length == free then return read b
  let whole := factors.filter fun a => free.all (p.labels a).contains
  return if whole.length == 1 then whole.flatMap read else []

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
    | .ein _ args => ins := vectors p i args read
    | .co ls "mul" [a,b] =>
      let left := (p.labels a).filter feature
      let right := (p.labels b).filter feature
      if !left.isEmpty && !right.isEmpty && left ++ right == ls.filter feature &&
          left.all (fun l => !right.contains l) then ins := read b
    | .move _ [(_,_,.radix xs ys)] =>
      if xs.any feature && ys.any (fun l => (labelOf p.t l).sort == .entries) then ins := []
    | .recur _ args _ at_ next out =>
      let values := (args.zip at_).filter fun (_,a) =>
        (node p.t a).labels == (node p.t out).labels && (below p.t [next]).contains a
      ins := values.flatMap (fun (a,_) => read a)
    | _ => pure ()
    vs := vs.push ins
  return (List.range p.xs.length).filter (vs.getD p.t.root []).contains

/-- A normalising quotient, on its domain. A nonzero offset in the sum
    destroys the fixed-sum identity. -/
def normalAxis (p : Program) (i : Nat) : Option Nat := do
  let .co _ "div" [a,b] := node p.t i | none
  let d := match node p.t b with
    | .co _ "add" [s,e] => if ["zero","numericZero"].contains (p.tag e) then s else b
    | _ => b
  let .red _ [axis] y true := node p.t d | none
  guard (y == a && (p.detail.getD d {}).groups == 1)
  if let .co _ "add" [_,e] := node p.t b then
    guard (p.tag e != "numericZero" || p.facts.contains "eps_zero_column_sums_one")
  return axis

def fixedSums (p : Program) : List Nat :=
  p.y.zipIdx.filterMap fun ((_,l),j) => if normalAxis p p.t.root == some l then some j else none

/-- Only the executed sum of squares and mean square actions carry the
    corresponding external slice certificates. -/
def signAxis (p : Program) (l : Nat) : Bool := Id.run do
  if !slice p l then return false
  let mut found := false
  for i in [:p.t.nodes.size] do
    let x := node p.t i
    if let .co _ "clamp" _ := x then return false
    if let .red _ axes a _ := x then
      if axes.contains l then
        if (p.detail.getD i {}).axes then return false
        let .co _ "sq" [_] := node p.t a | return false
        let fact := match p.tag i with
          | "sum" => "l2_sign_equivariant"
          | "mean" => "rms_sign_equivariant"
          | _ => ""
        if !p.facts.contains fact then return false
        found := true
  return found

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

def commonShift (p : Program) (l : Nat) : Bool := Id.run do
  let .co _ "div" [e,_] := node p.t p.t.root | return false
  let .co _ "exp" [a] := node p.t e | return false
  if let .co _ "sub" [_,s] := node p.t a then return !(node p.t s).labels.contains l
  return true

inductive View where
  | unknown
  | order (slots : List Nat)
  | regroup (lead tail : Nat)

/-- Every held coordinate comes from a whole input digit or one contiguous
    feature regroup. No positional regroup or unknown storage map is crossed. -/
def view (p : Program) (s : Shape) : View := Id.run do
  let some i := s.value | return .unknown
  if p.storage then return .unknown
  let xs := (p.xs.getD i []).map Prod.snd
  let ys := p.y.map Prod.snd
  for n in p.t.nodes do
    if let .move ls [(j,_,.radix a b)] := n then
      if !(a ++ b).all p.feature then return .unknown
      let positions := fun labs : List Nat => labs.filter (!p.feature ·)
      if positions ls != positions (p.labels j) then return .unknown
  if ys.length == xs.length && ys.all xs.contains && ys.eraseDups.length == ys.length then
    return .order (ys.map xs.idxOf)
  let common := fun (us vs : List Nat) => ((us.zip vs).takeWhile fun (a,b) => a == b).length
  let lead := common xs ys
  let tail := common (xs.drop lead).reverse (ys.drop lead).reverse
  return .regroup lead tail

/-- A row of a matrix may split into independent digits. A permutation
    of physical features is not such a split. -/
def rowMap (p : Program) (dims : List String) : Bool := Id.run do
  if p.storage || !coordinateMap p then return false
  if !(dims.any (blocked p).contains) then return true
  if let .regroup .. := view p (shape p) then
    let xs := (p.xs.headD []).map Prod.fst
    return dims.all fun name => !xs.contains name || !(blocked p).contains name
  return false

end TensorEngine.Core.Equiv
