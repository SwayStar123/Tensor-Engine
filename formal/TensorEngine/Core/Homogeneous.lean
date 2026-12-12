/- Positive rescalings are linear forms in the slot log-factors. Ties are forms
   that have to vanish. Pinning a slot is tying its form to zero. -/
import TensorEngine.Core.Equiv

namespace TensorEngine.Core.Equiv
open Term

abbrev Form := List (Nat × Rat)

def times (q : Rat) (f : Form) : Form := f.map fun (j,a) => (j,q*a)

def coeff (f : Form) (i : Nat) : Rat :=
  (f.map fun (j,a) => if i == j then a else 0).sum

structure Weight where
  degree : Form := []
  ties : List Form := []
  stated : List Nat := []
  deriving Inhabited

namespace Weight

def power (x : Weight) (q : Rat) := { x with degree := times q x.degree }

def prod (x y : Weight) : Weight :=
  ⟨x.degree ++ y.degree, x.ties ++ y.ties, x.stated ++ y.stated⟩

def add (x y : Weight) : Weight :=
  ⟨x.degree, (x.degree ++ times (-1) y.degree) :: (x.ties ++ y.ties), x.stated ++ y.stated⟩

def pin (x : Weight) : Weight := ⟨[], x.degree :: x.ties, x.stated⟩

def negligible (x : Weight) : Weight := { x with stated := x.stated ++ x.degree.map Prod.fst }

def allPinned (xs : List Weight) : Weight := (xs.map pin).foldl prod {}

def radial (p : Program) (i : Nat) : Bool :=
  match node p.t i with
  | .input _ ls => !(ls.any fun l => (labelOf p.t l).sort == .entries)
  | .co _ "sub" [a,b] => match node p.t b with
    | .red _ _ u _ => a == u && p.tag b == "mean" && (node p.t a matches .input ..)
    | _ => false
  | _ => false

def transfer (p : Program) (floor : Bool) (vs : Array Weight) (i : Nat) : Weight := Id.run do
  if let some j := p.slot i then return { degree := [(j,1)] }
  let x := node p.t i
  let read := fun j => vs.getD j {}
  let args := x.operands.map read
  match x, args with
  | .ein .., _ | .co _ "mul" _, _ => return args.foldl prod {}
  | .co _ "div" _, [a,b] => return prod a (power b (-1))
  | .co _ "add" [_,j], [a,b] =>
    if p.tag j == "zero" then return a
    return add a b
  | .co _ "sub" [u,v], [a,b] =>
    return if (p.slot u).getD p.count > (p.slot v).getD p.count then add b a else add a b
  | .co _ "sq" _, [a] => return power a 2
  | .co _ "rsqrt" [j], [a] =>
    if !floor then
      if let .co _ "add" [r,e] := node p.t j then
        if let .red _ _ u _ := node p.t r then
          if let .co _ "sq" [z] := node p.t u then
            if radial p z && (node p.t e).operands.isEmpty && (p.slot e).isNone then
              let z := read r
              return power (if p.tag e == "zero" then z else negligible z) (-1/2)
    return power a (-1/2)
  | .co _ "clamp" [j], [a] =>
    if !floor then
      if let .co _ "sqrt0" _ := node p.t j then
        return if p.tag i == "zero" then a else negligible a
    return pin a
  | .co _ f _, [a] =>
    if f == "sqrt0" then return power a (1/2)
    if ["neg","relu","leaky_relu","identity","abs"].contains f || f.startsWith "leaky_relu@" then return a
    return pin a
  | .red _ _ j _, [a] =>
    -- A max consumes masked entries as its neutral element; a mask alone need not expose any finite entry.
    if p.tag i == "max" then
      if let .co _ "where" [g,v,k] := node p.t j then
        if node p.t k matches .masked then return prod (pin (read g)) (read v)
    return if ["sum","mean","max","min"].contains (p.tag i) then a else pin a
  | .move .., a :: rest =>
    if p.tag i == "fill" then return allPinned args
    return rest.foldl add a
  | .co _ "where" [_,_,k], [g,a,b] =>
    return prod (pin g) (if p.tag k == "zero" then a else add a b)
  | .fold _ a stream, [w] =>
    return if a == stream then w else prod w (if (below p.t [a]).contains stream then {} else pin (read stream))
  | _, _ => return allPinned args

def collect (n : Nat) (f : Form) : Form :=
  ((List.range n).map fun i => (i, coeff f i)).filter (·.2 != 0)

def sweep (p : Program) (floor : Bool) (state : Weight) : Array Weight :=
  (List.range p.t.nodes.size).foldl (fun vs i => Id.run do
    if let .slot _ := node p.t i then
      for x in p.t.nodes do
        if let .recur _ args j here .. := x then
          if i == j then return vs.push state
          if let some k := (here.zip args).lookup i then return vs.push (vs.getD k {})
    let w := transfer p floor vs i
    return vs.push ⟨collect p.count w.degree, w.ties.eraseDups, w.stated.eraseDups⟩) #[]

/-- Try the degree of the fresh summand for the state. Require the entire
    update to preserve it, including every tie made by its erasures. -/
def infer (p : Program) (floor : Bool) : Weight := Id.run do
  let vs := sweep p floor {}
  let .recur _ _ state _ nx out := node p.t p.t.root | return vs.getD p.t.root {}
  let candidate := (node p.t nx).operands.find? fun a => !(below p.t [a]).contains state
  let w := vs.getD (candidate.getD nx) {}
  let next := sweep p floor w
  let invariant := add (next.getD nx {}) w
  return prod (next.getD out {}) (power invariant 0)

def pins (ts : List Form) : List Nat :=
  ts.filterMap fun f => match f with
    | [(j,q)] => if q == 0 then none else some j
    | _ => none

def substitute (fixed : List Nat) (f : Form) :=
  if f.length == 1 then f else f.filter fun (j,_) => !fixed.contains j

def simplify (ts : List Form) : List Form :=
  ((ts.map (substitute (pins ts))).filter (!·.isEmpty)).eraseDups

def equations (n : Nat) (w : Weight) : List Form :=
  let ties := (w.ties.map (collect n)).filter (!·.isEmpty)
  let ts := (List.range n).foldl (fun ts _ => simplify ts) ties.reverse
  (ts.map fun t => if (t.headD (0,0)).2 < 0 then times (-1) t else t).eraseDups

end Weight
end TensorEngine.Core.Equiv

namespace TensorEngine.Core.Equiv

/-- Slotwise pullback. Only exact, untied degrees pass a downstream scale.
    A scalar parameter ranges over its sign component under positive scales. -/
def inheritAction (out own direct : List String) (wise scalar : Bool) (degree : Rat)
    (constraints : List Rat) (assumed : Bool) : List String :=
  let free := out.contains "scale" && !assumed && degree != 0 && constraints.all (· == 0)
  let ans := if free && scalar then ["any","scale","position","keys","features"]
             else if free && wise then "scale" :: direct else direct
  if out.contains "local" && ans.any (fun k => !own.contains k) then "local" :: ans else ans

end TensorEngine.Core.Equiv
