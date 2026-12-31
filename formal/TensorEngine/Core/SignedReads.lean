/- Reverse affine DAG, consumers first. A demand pairs a boundary cotangent with a
   signed, reindexed copy of the perturbation at this node. Equal maps add BEFORE
   the zero test, including maps made equal by a further projection. -/
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.SignedReads

inductive Unary where
  | reverse | roll (period : Nat) (shift : Int) | opaqueMap (node : Nat)
  deriving DecidableEq

/-- One input coordinate: zero (a dropped singleton) or an output slot, followed
    by unary maps. Each opaque unary map is named by its own movement node. -/
structure Axis where
  slot : Option Nat := none
  via : List Unary := []
  deriving DecidableEq, Inhabited

abbrev Projection := List Axis

/-- Normal form on each cyclic axis: one translation, then possibly a reversal.
    An opaque map is a boundary between such segments. -/
def reflect : List Unary → List Unary
  | .reverse :: rest => rest
  | xs => .reverse :: xs

def shift (n : Nat) (s : Int) (xs : List Unary) :=
  let t := s % (n : Int)  -- zero is the unknown period: s % 0 = s
  if t = 0 then xs else .roll n t :: xs

def push : Unary → List Unary → List Unary
  | .reverse, .roll n s :: rest => shift n (-s) (reflect rest)
  | .reverse, xs => reflect xs
  | .roll n s, .roll m t :: rest =>
    if n = m then shift n (s+t) rest else shift n s (.roll m t :: rest)
  | .roll n s, xs => shift n s xs
  | u, xs => u :: xs

def chain (a b : List Unary) := a.foldr push b

def Axis.through (p : Projection) (a : Axis) : Axis :=
  let b := ((a.slot.bind (p[·]?))).getD {}
  { b with via := chain a.via b.via }

/-- All other unary maps stay opaque. Slice bounds are signed; omitted
    bounds are not integers (in particular the end is not a literal -1). -/
inductive Index where
  | other
  | roll (period : Nat) (shift : Int)
  | slice (start stop step : Option Int)
  deriving DecidableEq

def Index.symbol (j : Nat) : Index → Unary
  | .roll n s => .roll n s
  | .slice none none (some (-1)) => .reverse
  | _ => .opaqueMap j

/-- Facts at one use of shared storage. All nontrivial transformations are barriers. -/
structure Binding where
  stored : List Nat
  placed : List Nat
  fan : List Nat
  leaves : Nat
  folded : Bool
  detached : Bool
  mapped : Bool
  view : Bool
  differential : Bool

def Binding.direct (b : Binding) : Bool :=
  b.stored == b.placed && b.fan.isEmpty && b.leaves == 1 && !b.folded &&
  !b.detached && !b.mapped && !b.view && !b.differential

/-- (output label, literal extent or zero if symbolic) of a row-major view. -/
abbrev Digits := List (Nat × Nat)

def digits (ds : Digits) := ds.filter fun d => d.2 != 1

/-- The affine fragment of a labelled term, one action per operand. -/
inductive Rule where
  | copy | add | neg | sub (slot : Nat) | mul (factor : Rat)
  | storage (binding : Binding)
  | radix (axis : Nat) (outs : Digits)
  | drop (axis : Nat)
  | gather (axis : Nat) (target : Option Nat) (ix : Index)

structure Edge where
  consumer : Nat
  output : List Nat
  input : List Nat
  rule : Rule

def Edge.supported (e : Edge) : Bool :=
  match e.rule with
  | .radix _ ds => (digits ds).length == 1
  | .storage b => b.direct
  | _ => true

def Edge.slope (e : Edge) : Rat :=
  match e.rule with
  | .neg => -1
  | .sub i => if i = 0 then 1 else -1
  | .mul q => q
  | _ => 1

def Edge.axis (e : Edge) (l : Nat) : Axis :=
  let same : Axis := ⟨e.output.idxOf? l, []⟩
  match e.rule with
  | .radix k ds =>
    if l = k then ⟨(digits ds).head?.bind (fun d => e.output.idxOf? d.1), []⟩ else same
  | .drop k => if l = k then {} else same
  | .gather k t r =>
    if l = k then ⟨t.bind (e.output.idxOf? ·), [r.symbol e.consumer]⟩ else same
  | _ => same

def Edge.axes (e : Edge) : Projection := e.input.map e.axis

/-- None is a boundary: loss, untracked consumer, etc. Its total cotangent is arbitrary. -/
abbrev Node := Option (List Edge)

/-- Boundary number and projection from its coordinates (none: identity). -/
abbrev Key := Nat × Option Projection
abbrev Piece := Key × Rat
abbrev Form := List Piece

/-- A value samples its operand; a cotangent reindexes a perturbation.
    These are the two directions of composition of the same coordinate map. -/
def pull (forward : Bool) (e : Edge) (t : Piece) : Piece :=
  let axes := t.1.2.elim e.axes fun p =>
    if forward then p.map (Axis.through e.axes) else e.axes.map (Axis.through p)
  ((t.1.1, some axes), t.2 * e.slope)

def collect (t : Piece) : Form → Form
  | [] => if t.2 = 0 then [] else [t]
  | x :: xs =>
    if t.1 = x.1 then
      if t.2 + x.2 = 0 then xs else (x.1, t.2 + x.2) :: xs
    else x :: collect t xs

/-- Bound state per DAG node, not path count. Overflow is unknown, never zero. -/
def bounded (f : Form) : Bool :=
  f.length ≤ 32 && f.all fun t =>
    t.2.num.natAbs.log2 ≤ 4096 && t.2.den.log2 ≤ 4096 &&
      t.1.2.all (fun p => p.all (fun a => a.via.length ≤ 32))

abbrev State := Array Form

def extend (forward : Bool) (a : State) (acc : Option Form) (e : Edge) : Option Form := do
  let f ← acc
  let g ← a[e.consumer]?
  let out := g.foldl (fun s t => collect (pull forward e t) s) f
  guard (bounded out && e.supported)
  return out

/-- A failed expansion is a fresh independent value at this node, never zero.
    Its consumers may still cancel without knowing its internal expression. -/
def step (forward : Bool) (a : State) (n : Node) : Form :=
  (n.bind (fun es => es.foldl (extend forward a) (some []))).getD [((a.size, none), 1)]

def sweep (forward : Bool) (ns : List Node) : State :=
  ns.foldl (fun a n => a.push (step forward a n)) #[]

def zeros (forward : Bool) (ns : List Node) : Array Bool :=
  (sweep forward ns).map (fun f => decide (f = []))

open Protocol

def literal : Parser (Option Rat) := do
  match ← token with
  | "lit" => some <$> rat
  | "fac" =>
    let fixed ← flag
    let normalized ← flag
    let q ← rat
    return if fixed && !normalized then some q else none
  | _ => return none

def bound : Parser (Option Int) := do
  if (← flag) then some <$> int else return none

def instruction : Parser (Option Rule) := do
  match ← token with
  | "co" =>
    let fn ← token
    let arity ← nat
    let i ← nat
    let sibling ← literal
    return match fn, arity with
      | "add", 2 => some .add
      | "sub", 2 => some (.sub i)
      | "mul", 2 => sibling.map Rule.mul
      | "neg", 1 => some .neg
      | _, _ => none
  | "line" => return some (.mul (← rat))  -- Chart.action_sound: global affine slope
  | "in" | "bc" => return some .copy
  | "radix" =>
    let axes ← ids
    let outs ← repeatP (do pure (← nat, ← nat)) (← nat)
    return match axes with
      | [] => some .copy
      | [a] => some (.radix a outs)
      | _ => none
  | "drop" => return some (.drop (← nat))
  | "storage" =>
    return some (.storage ⟨← ids, ← ids, ← ids, ← nat, ← flag, ← flag, ← flag, ← flag, ← flag⟩)
  | "roll" =>
    return some (.gather (← nat) (some (← nat)) (.roll (← nat) (← int)))
  | "gather" =>
    let axis ← nat
    let target ← nat
    let ix ← if (← flag) then Index.slice <$> bound <*> bound <*> bound else pure Index.other
    return some (.gather axis (if target = 0 then none else some target) ix)
  | _ => return none

def edge : Parser (Option Edge) := do
  let j ← nat
  let output ← ids
  let input ← ids
  let some r ← instruction | return none
  if output.eraseDups != output || input.eraseDups != input then return none
  let e : Edge := ⟨j, output, input, r⟩
  if !e.supported then return none
  for l in input do
    let absent := match r with
      | .drop k | .gather k none _ => k == l
      | _ => false
    if !absent && (e.axis l).slot.isNone then return none
  return some e

def run (forward : Bool) : Parser String := do
  let ns ← (List.range (← nat)).mapM fun _ => do
    let k ← nat
    if k = 0 then return none
    let edges ← (List.range k).mapM fun _ => edge
    -- Reverse edges name their movement by consumer. A forward edge names
    -- its operand instead: never equate two opaque gathers of that operand.
    if forward && edges.any (fun o => o.any fun e => match e.rule with
      | .gather _ _ r => match r.symbol e.consumer with | .opaqueMap _ => true | _ => false
      | _ => false) then return none
    return edges.mapM id
  if !(← get).isEmpty then throw "trailing input"
  return String.ofList ((zeros forward ns).toList.map (fun b => if b then '1' else '0'))

/-- Local evidence from the verified scalar and key readers plus raw literal
    and boundary facts. An input may be masked only at a guarded row. -/
structure Site where
  inputs : List Nat
  dataOK : Bool
  sentinel : Bool
  masked : Bool
  row : Bool
  safe : Bool
  boundary : Bool
  deriving Inhabited

def Site.allowed (s : Site) (ns : Array Site) (a : Array Bool) : Bool :=
  s.dataOK && (!s.boundary || !s.masked) &&
    (if s.masked then s.sentinel && !s.row else s.safe && (!s.sentinel || s.row)) &&
    s.inputs.all fun j => decide (a[j]? = some true) && (s.row || !ns[j]!.masked)

/-- Check each upstream cone once; an unsupported sibling does not invalidate a real value. -/
def accepts (ns : Array Site) (n : Nat) : Array Bool :=
  (List.range n).foldl (fun a i => a.push (ns[i]!.allowed ns a)) #[]

def domain : Parser String := do
  let ns ← repeatP (do pure (Site.mk (← ids) (← flag) (← flag) (← flag) (← flag) (← flag) (← flag))) (← nat)
  if !(← get).isEmpty then throw "trailing input"
  return String.ofList ((accepts ns.toArray ns.length).toList.map (fun b => if b then '1' else '0'))

end TensorEngine.Core.SignedReads
