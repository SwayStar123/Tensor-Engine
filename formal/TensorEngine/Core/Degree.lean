/- Positive rescaling of one value slot, over the valued Defn DAG. At s + ε we
   can factor out either s's power or ε's. Keep the two residual powers on
   the *edges* of the addition: shared operands elsewhere remain untouched.
   Soundness, including the two exact interpolation identities: Proofs/Core/Degree. -/
import TensorEngine.Core.ScaleCodec
import TensorEngine.Core.TermEvalApi

namespace TensorEngine.Core.Degree

open Term

/-- A ray: input j scales by c^(weight j), every Param occurrence (not Fac) by c^param. -/
structure Slot where
  inputs : List Rat
  param : Rat

def Slot.weight (s : Slot) (j : Nat) : Rat := s.inputs.getD j 0

/-- One input alone, or (none) every Param occurrence. -/
def Slot.single : Option Nat → Slot
  | some i => ⟨(List.range (i + 1)).map fun j => if j = i then 1 else 0, 0⟩
  | none => ⟨[], 1⟩
abbrev Shift := Rat × Rat

structure Fact where
  degree : Option Rat := none
  literal : Option Rat := none
  constant : Bool := false
  shift : Shift := (0, 0)
  deriving Inhabited

def known (d : Rat) : Fact := {degree := some d}

def equal (x y : Rat) : Fact := if x = y then known x else {}

/-- Extract d from c^x a + c^y b, leaving c^(x-d) a + c^(y-d) b. -/
def splitAtDegree (x y d : Rat) : Fact :=
  {degree := some d, shift := (x - d, y - d)}

def plus (dominant : Bool) (a b : Fact) (x y : Rat) : Fact :=
  if a.literal = some 0 then known y
  else if b.literal = some 0 then known x
  else if a.constant then splitAtDegree x y (if dominant then x else y)
  else if b.constant then splitAtDegree x y (if dominant then y else x)
  else equal x y

/-- Extensions to TermEval's function vocabulary, value only. -/
inductive Function where
  | basic (f : Fn)
  | power | inv | leaky | other

def function (fn : String) (attr : Val) : Function :=
  match Fn.ofName fn with
  | some f => .basic f
  | none =>
    if fn == "clamp" && attr == .lit 0 then .basic .relu
    else if fn == "pow" then .power
    else if fn == "reciprocal" then .inv
    else if fn == "sqrt0" then .basic .sqrt
    else if fn == "leaky_relu" then .leaky
    else .other

def fixed (x : Rat) : Fact := if x = 0 then known 0 else {}

def unary (x : Rat) : Function → Fact
  | .basic .sq => known (x * 2)
  | .basic .sqrt => known (x * (1/2))
  | .basic .rsqrt => known (x * (-(1/2)))
  | .inv => known (-x)
  | .basic .abs | .basic .relu | .basic .neg | .basic .identity | .leaky => known x
  | _ => fixed x

def binary (dominant : Bool) (a b : Fact) (x y : Rat) : Function → Fact
  | .basic .mul => known (x + y)
  | .basic .div => known (x - y)
  | .basic .add => plus dominant a b x y
  | .basic .sub | .basic .max | .basic .min => equal x y
  | .power => match b.literal with
    | some q => known (x * q)
    | none => if x = 0 then fixed y else {}
  | _ => if x = 0 then fixed y else {}

/-- where(k, a, b) under a fixed condition k: a literal-zero branch takes the other's degree. -/
def select (a b : Fact) (x y : Rat) : Fact :=
  if b.literal = some 0 then known x else if a.literal = some 0 then known y else equal x y

def invariant (get : Nat → Fact) (args : List Nat) : Fact :=
  if args.all fun a => (get a).degree == some 0 then known 0 else {}

def coordinate (dominant : Bool) (fn : Function) (get : Nat → Fact) : List Nat → Fact
  | [a] => match (get a).degree with
    | some x => unary x fn
    | none => {}
  | [a,b] => match (get a).degree, (get b).degree with
    | some x, some y => binary dominant (get a) (get b) x y fn
    | _, _ => {}
  | [k,a,b] => match fn, (get k).degree, (get a).degree, (get b).degree with
    | .basic .where, some 0, some x, some y => select (get a) (get b) x y
    | _, _, _, _ => invariant get [k,a,b]
  | args => invariant get args

def total (get : Nat → Fact) : List Nat → Option Rat
  | [] => some 0
  | a :: as => return (← (get a).degree) + (← total get as)

/-- Value data absent from the VJP wire: products, group indexing and nonliteral constants. -/
inductive Extra where
  | prod | group | const | pad (mode : String) | none
  deriving BEq, DecidableEq, Inhabited

structure Diagram extends Valued where
  extra : Array Extra

def Diagram.tag (t : Diagram) (n : Nat) : Extra := t.extra.getD n .none

/-- Product degrees need the executed cardinality unless each factor
    is invariant. The label declaration alone does not establish that count. -/
def reduction (t : Diagram) (n : Nat) (x : Rat) : Fact :=
  if t.tag n == .prod then fixed x
  else match t.val n with
    | .how _ => known x
    | _ => {}

/-- The context routes a read to an operand or to zero. A nonzero
    constant pad does not implement such a map. -/
def movable (v : Val) : Extra → Bool
  | .pad "zeros" => v == .lit 0
  | .pad mode => ["circular","reflect","replicate"].contains mode
  | _ => true

def common : List (Option Rat) → Option Rat
  | some d :: ds => if ds.all (· == some d) then some d else none
  | _ => none

def transfer (t : Diagram) (i : Slot) (dominant : Bool) (get : Nat → Fact) (n : Nat) : Fact :=
  match t.nd n with
  | .input j _ => known (i.weight j)
  | .leaf _ => match t.val n with
    | .param => known i.param
    | .lit q => {degree := some 0, literal := some q, constant := true}
    | .buffer => {degree := some 0, constant := t.tag n == .const}
    | .factor => known 0
    | _ => {}
  | .draw _ | .shape .. | .table .. => known 0
  | .pred .. => match t.val n with
    | .pred _ => known 0
    | _ => {}
  | .stop _ a => {degree := (get a).degree}
  | .co _ name args => coordinate dominant (function name (t.val n)) get args
  | .ein _ args => {degree := total get args}
  | .red _ _ a _ => match (get a).degree with
    | some x => reduction t n x
    | none => {}
  | .move _ es =>
    -- Any fixed routing or fill keeps unscaled operands unscaled (the proof's `routed` model fills 0).
    let ds := es.map fun e => (get e.1).degree
    if movable (t.val n) (t.tag n) || ds.all (· == some 0) then {degree := common ds} else {}
  | .sel _ _ a => if (get a).degree == some 0 then known 0 else {}
  | _ => {}

def scan (t : Diagram) (i : Slot) (dominant : Bool) : Array Fact :=
  (List.range t.term.nodes.size).foldl
    (fun ds n => ds.push (transfer t i dominant (ds.getD · {}) n)) #[]

structure Profile where
  degree : Rat
  shifts : Array Shift

def profile (t : Diagram) (i : Slot) (dominant : Bool) : Option Profile := do
  let ds := scan t i dominant
  let d ← (ds.getD t.term.root {}).degree
  return ⟨d, ds.map (·.shift)⟩

inductive Answer where
  | exact (d : Rat)
  | floor (signal dominant : Profile)

def read (t : Diagram) (i : Slot) : Option Answer := do
  let a ← profile t i false
  if a.shifts.all (· == (0,0)) then return .exact a.degree
  return .floor a (← profile t i true)

/-- A fibre fixes the labels in keep. Reductions must stay inside it.
    Only the scaled input can introduce a kept axis, so pointwise broadcasts
    leave those coordinates alone. Grouping only reindexes reduced labels. -/
def withinRow (t : Diagram) (i : Nat) (keep : List Nat) (n : Nat) : Bool :=
  match t.nd n with
  | .input j ls => if j == i then ls == (t.nd t.term.root).labels else ls.all fun l => !keep.contains l
  | .leaf ls | .draw ls | .pred ls _ => ls.all fun l => !keep.contains l
  | .stop .. => true
  | .co _ name _ => match function name (t.val n) with
    | .other => false
    | _ => true
  | .red _ over .. => t.tag n != .prod && over.all fun l => !keep.contains l
  | _ => false

def ray (t : Diagram) (i : Nat) (keep : List Nat) : Bool :=
  keep.all (t.nd t.term.root).labels.contains &&
    (List.range t.term.nodes.size).all (withinRow t i keep) &&
    match read t (.single (some i)) with
    | some (.exact d) => d == 0
    | _ => false

/- A power profile for a single dense input. The statistic retains its DAG
    address, so that its executed box (not a dimension of equal size) is read.
    The scalar-law and divisor powers are independent until the final test. -/
namespace Row

inductive Form where
  | unknown | input | lit (q : Rat) | mag (p : Nat)
  | stat (site p : Nat) (eps exponent : Rat)
  | ratio (site p : Nat) (eps exponent : Rat)
  deriving Inhabited

def raiseTo (q : Rat) : Form → Form
  | .input =>
    let k := q.num.toNat / 2
    if 0 < k ∧ q = ((2*k : Nat) : Rat) then .mag (2*k) else .unknown
  | .mag p =>
    let k := q.num.toNat
    if 0 < k ∧ q = (k : Rat) then .mag (p*k) else .unknown
  | .stat i p e a =>
    -- A root chain only contracts exponents. Inversion, if any, is the final edge.
    if 0 < a ∧ -1 ≤ q ∧ q ≤ 1 then .stat i p e (a*q) else .unknown
  | _ => .unknown

def one (a : Form) : Function → Form
  | .basic .sq => raiseTo 2 a
  | .basic .sqrt => raiseTo (1/2) a
  | .basic .rsqrt => raiseTo (-(1/2)) a
  | .inv => raiseTo (-1) a
  | .basic .abs => match a with
    | .input => .mag 1
    | .mag p => .mag p
    | _ => .unknown
  | _ => .unknown

def times : Form → Form → Form
  | .input, .input => .mag 2
  | .mag m, .mag n => .mag (m+n)
  | .lit a, .lit b => .lit (a*b)
  | .input, .stat i p e q | .stat i p e q, .input => .ratio i p e q
  | _, _ => .unknown

def plus : Form → Form → Form
  | .stat i p e a, .lit q | .lit q, .stat i p e a =>
    if a = 1 ∧ e = 0 ∧ 0 ≤ q then .stat i p q 1 else .unknown
  | _, _ => .unknown

def two (a b : Form) : Function → Form
  | .basic .mul => times a b
  | .basic .add => plus a b
  | .basic .div => match a, b with
    | .input, .stat i p e q => .ratio i p e (-q)
    | _, _ => .unknown
  | .power => match b with
    | .lit q => raiseTo q a
    | _ => .unknown
  | _ => .unknown

def transfer (t : Diagram) (axes : List Nat) (get : Nat → Form) (n : Nat) : Form :=
  match t.nd n with
  | .input i ls => if i = 0 ∧ ls = (t.nd t.term.root).labels then .input else .unknown
  | .leaf _ => match t.val n with
    | .lit q => .lit q
    | _ => .unknown
  | .red _ over a _ =>
    if over = axes ∧ t.tag n = .none then
      match t.val n, get a with
      | .how .mean, .mag p => .stat n p 0 1
      | _, _ => .unknown
    else .unknown
  | .co _ name [a] => one (get a) (function name (t.val n))
  | .co _ name [a,b] => two (get a) (get b) (function name (t.val n))
  | _ => .unknown

def scan (t : Diagram) (axes : List Nat) : Array Form :=
  (List.range t.term.nodes.size).foldl
    (fun ds n => ds.push (transfer t axes (ds.getD · .unknown) n)) #[]

def result : Form → Option (Nat × Nat × Rat)
  | .ratio i p e q => if 0 < p ∧ q = -(1 / (p : Rat)) then some (i,p,e) else none
  | _ => none

def read (t : Diagram) (axes : List Nat) : Option (Nat × Nat × Rat) :=
  result ((scan t axes).getD t.term.root .unknown)

/-- Cuts only propose regions. The bound term must pass `read` again. -/
def cuts (t : Diagram) (axes : List Nat) : List Nat :=
  (scan t axes).toList.zipIdx.filterMap fun (f,n) => (result f).map fun _ => n

/-- Which side of the absolute moment is determined by the RMS bound.
    Return the exact ratio; in particular a rounded quotient never selects a branch. -/
def bound (p : Nat) (eps b : Rat) (lo hi : Bool) : Option (Bool × Bool × Rat) :=
  if 0 < p ∧ p ≤ 32 ∧ 0 < eps ∧ 0 < b then
    some (lo && decide (2 ≤ p), hi && decide (p ≤ 2), eps / b^p)
  else none

end Row

/-! Joint rays. `propose` mirrors `transfer` over linear forms in a ray's weights (inputs, then the
    parameter) and collects the equalities its exact read needs; `read` alone decides each ray it proposes. -/

abbrev Form := Array Rat

def Form.unit (k j : Nat) : Form := (Array.range k).map fun i => if i = j then 1 else 0

def Form.add (a b : Form) : Form := Array.zipWith (· + ·) a b

def Form.smul (q : Rat) (a : Form) : Form := a.map (q * ·)

def Form.sub (a b : Form) : Form := a.add (b.smul (-1))

structure Lin where
  form : Option Form := none
  literal : Option Rat := none
  constant : Bool := false
  deriving Inhabited

/-- A node's form and the forms that must vanish. -/
abbrev Step := Lin × List Form

def give (x : Form) (eqs : List Form := []) : Step := ({form := some x}, eqs)

def nil (k : Nat) : Form := Array.replicate k 0

def linUnary (k : Nat) (x : Form) : Function → Step
  | .basic .sq => give (x.smul 2)
  | .basic .sqrt => give (x.smul (1/2))
  | .basic .rsqrt => give (x.smul (-(1/2)))
  | .inv => give (x.smul (-1))
  | .basic .abs | .basic .relu | .basic .neg | .basic .identity | .leaky => give x
  | _ => give (nil k) [x]

def linBinary (k : Nat) (a b : Lin) (x y : Form) : Function → Step
  | .basic .mul => give (x.add y)
  | .basic .div => give (x.sub y)
  | .basic .add =>
    if a.literal = some 0 then give y else if b.literal = some 0 then give x else give x [x.sub y]
  | .basic .sub | .basic .max | .basic .min => give x [x.sub y]
  | .power => match b.literal with
    | some q => give (x.smul q)
    | none => give (nil k) [x, y]
  | _ => give (nil k) [x, y]

def linSelect (a b : Lin) (x y : Form) (eqs : List Form) : Step :=
  if b.literal = some 0 then give x eqs else if a.literal = some 0 then give y eqs else give x (x.sub y :: eqs)

def linTransfer (t : Diagram) (k : Nat) (get : Nat → Lin) (n : Nat) : Step :=
  let forms (args : List Nat) := args.mapM fun a => (get a).form
  match t.nd n with
  | .input j _ => give (Form.unit k j)
  | .leaf _ => match t.val n with
    | .param => give (Form.unit k (k - 1))
    | .lit q => ({form := some (nil k), literal := some q, constant := true}, [])
    | .buffer => ({form := some (nil k), constant := t.tag n == .const}, [])
    | .factor => give (nil k)
    | _ => ({}, [])
  | .draw _ | .shape .. | .table .. => give (nil k)
  | .pred .. => match t.val n with
    | .pred _ => give (nil k)
    | _ => ({}, [])
  | .stop _ a => ({form := (get a).form}, [])
  | .co _ name args => match forms args, args, function name (t.val n) with
    | some [x], _, f => linUnary k x f
    | some [x, y], [a, b], f => linBinary k (get a) (get b) x y f
    | some [z, x, y], [_, a, b], .basic .where => linSelect (get a) (get b) x y [z]
    | some xs, _, _ => if xs.length == 2 then ({}, []) else give (nil k) xs
    | none, _, _ => ({}, [])
  | .ein _ args => match forms args with
    | some xs => give (xs.foldl Form.add (nil k))
    | none => ({}, [])
  | .red _ _ a _ => match (get a).form with
    | some x => if t.tag n == .prod then give (nil k) [x] else match t.val n with
      | .how _ => give x
      | _ => ({}, [])
    | none => ({}, [])
  | .move _ es => match movable (t.val n) (t.tag n), forms (es.map (·.1)) with
    | true, some (x :: xs) => give x (xs.map x.sub)
    | false, some (x :: xs) => give x (x :: xs)
    | _, _ => ({}, [])
  | .sel _ _ a => match (get a).form with
    | some x => give (nil k) [x]
    | none => ({}, [])
  | _ => ({}, [])

/-- Reduce a row against pivots (column, row with 1 there). -/
def reduce (pivots : List (Nat × Form)) (r : Form) : Form :=
  pivots.foldl (fun r (p, row) => r.sub (row.smul (r.getD p 0))) r

def insertRow (pivots : List (Nat × Form)) (r : Form) : List (Nat × Form) :=
  let r := reduce pivots r
  match (List.range r.size).find? (r.getD · 0 != 0) with
  | none => pivots
  | some p =>
    let r := r.smul (r.getD p 0)⁻¹
    (p, r) :: pivots.map fun (q, row) => (q, row.sub (r.smul (row.getD p 0)))

/-- A basis of the forms' common null space over k weights, one ray per free column. -/
def nullBasis (k : Nat) (rows : List Form) : List Form :=
  let pivots := rows.foldl insertRow []
  (List.range k).filterMap fun f =>
    if pivots.any (·.1 == f) then none
    else some ((Form.unit k f).sub (pivots.foldl (fun v (p, row) => v.add ((Form.unit k p).smul (row.getD f 0))) (nil k)))

/-- Rays over the allowed weights (others pinned): the null space of the equalities `linTransfer` collects. -/
def propose (t : Diagram) (arity : Nat) (allowed : List Nat) : List Slot :=
  let k := arity + 1
  let (ls, eqs) := (List.range t.term.nodes.size).foldl
    (fun (ls, eqs) n => let (l, e) := linTransfer t k (ls.getD · {}) n; (ls.push l, eqs ++ e)) (#[], [])
  let pins := ((List.range k).filter (!allowed.contains ·)).map (Form.unit k)
  if (ls.getD t.term.root {}).form.isNone then [] else
  (nullBasis k (eqs ++ pins)).map fun v => ⟨v.toList.take arity, v.getD arity 0⟩

/-- The proposed rays `read` decides exact, each with its degree. -/
def joint (t : Diagram) (arity : Nat) (allowed : List Nat) : List (Slot × Rat) :=
  (propose t arity allowed).filterMap fun s => match read t s with
    | some (.exact d) => some (s, d)
    | _ => none

open Protocol

def showRat (q : Rat) := s!"{ScaleCodec.showInt q.num} {ScaleCodec.showInt q.den}"

def rowBound : Parser String := do
  let some (l,h,r) := Row.bound (← nat) (← rat) (← rat) (← flag) (← flag) | return "_"
  return s!"{l} {h} {showRat r}"

def Profile.tokens (p : Profile) : List String :=
  showRat p.degree :: toString p.shifts.size ::
    p.shifts.toList.flatMap fun (x,y) => [showRat x, showRat y]

def tokensOf : Option Answer → List String
  | none => ["_"]
  | some (.exact d) => [showRat d]
  | some (.floor a b) => "floor" :: a.tokens ++ b.tokens

/-- Moves need only the operands: routing includes broadcasting a resized
    singleton at every coordinate of a subsequent use. An ordinary TermEval
    pull is not sufficient, even for some single-operand gathers. -/
def parseNode : Parser Node := do
  if (← get).head? == some "route" then
    let _ ← token
    let ls ← ids
    return .move ls ((← ids).map fun a => (a, [], .unknown))
  ReadsApi.node

/-- Only the split label of a grouped reduction survives among the reduced
    axes. The input labels determine the exact order of the result. -/
def reductionLabels (t : Diagram) (n a : Nat) (ls over : List Nat) : Bool :=
  let split := if t.tag n == .group then
    over.find? (fun l => (labelOf t.term l).sort == .feature)
    else none
  (t.tag n != .group || split.isSome) &&
    ls == (t.nd a).labels.filter (fun l => !over.contains l || split == some l)

/-- Bound the reused parsers' lookahead (size and predicate fuel) to
    this record, never the remaining DAG. -/
def record (parser : Parser α) : Parser α := do
  let k ← nat
  let ts ← get
  set (ts.drop k)
  match parser.run (ts.take k) with
  | .ok (a, []) => return a
  | .ok _ => throw "trailing record input"
  | .error msg => throw msg

/-- The valued wire without read-specific masks or dimension links. Multiple
    Input nodes can name the same scaled slot. -/
inductive Mode where
  | slots | ray | joint

def run (mode : Mode) (moment : Bool := false) (cuts : Bool := false) : Parser String := do
  let arity ← nat
  let labels ← repeatP (record ReadsApi.label) (← nat)
  let nodes ← repeatP (record parseNode) (← nat)
  let t : Term := ⟨labels.toArray, nodes.toArray, nodes.length - 1, []⟩
  let vs ← repeatP (record Val.parse) nodes.length
  let extra ← repeatP (do
    match ← token with
    | "prod" => pure Extra.prod
    | "pad" => Extra.pad <$> token
    | "const" => pure Extra.const
    | "group" => pure Extra.group
    | "_" => pure Extra.none
    | tag => throw s!"bad degree tag {tag}") nodes.length
  let scope ← if let .ray := mode then do pure (some (← nat, ← ids)) else pure none
  let allowed ← if let .joint := mode then ids else pure []
  if !(← get).isEmpty then throw "trailing input"
  let slots := (List.range arity).map (Slot.single ∘ some) ++ [.single none]
  let diagram : Diagram := ⟨⟨t, vs.toArray⟩, extra.toArray⟩
  let valid := nodes.zipIdx.all fun (nd, n) => match nd with
    | .input j _ => j < arity
    | .move .. => nd.refs.all (· < n)
    | .red ls over a _ => nd.valid t [] n && over.Nodup && reductionLabels diagram n a ls over
    | _ => nd.valid t [] n
  if let some (i, keep) := scope then
    if moment then
      if valid && arity == 1 && i == 0 then
        if cuts then return " ".intercalate ("sites" :: (Row.cuts diagram keep).map toString)
        if let some (site,p,eps) := Row.read diagram keep then
          return s!"{site} {p} {showRat eps}"
      return "_"
    return if valid && i < arity && ray diagram i keep then "1" else "_"
  if let .joint := mode then
    let rays := if valid then joint diagram arity allowed else []
    return " ".intercalate (toString rays.length ::
      rays.flatMap fun (s, d) => (List.range arity).map (showRat ∘ s.weight) ++ [showRat s.param, showRat d])
  if !valid then return " ".intercalate (slots.map fun _ => "_")
  return " ".intercalate (slots.flatMap fun i => tokensOf (read diagram i))

end TensorEngine.Core.Degree
