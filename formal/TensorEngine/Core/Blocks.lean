/- Restrict a reader's labelled adjoint to a concatenated block. The test is
   equivariance under *arbitrary* rescaling along one axis of the peer, not
   equality of the two tensors' dimensions or of their marginal laws. -/
import TensorEngine.Core.ScalarApi
import TensorEngine.Core.ScaleCodec
import TensorEngine.Core.Reads

namespace TensorEngine.Core.Blocks

open Scalar

/-- Extent identities are exact lengths (fixed) or interned symbolic dimensions.
    The slots are the concat operands in execution order, not a set of sizes. -/
structure Join where
  slots : List Nat
  sizes : List Nat
  placements : List (Nat × List (Nat × Nat))
  declared : List (List (Nat × Nat))

/-- The selected Cat label in each argument's own (label, extent) layout. -/
def Join.cuts (j : Join) := j.placements.map fun (axis, layout) => layout.lookup axis

/-- A Cat pullback is restriction, not a sum over broadcast copies,
    only when all other labelled extents agree (including positions). -/
def Join.frames (j : Join) := j.placements.map fun (axis, layout) => layout.filter (fun (entry : Nat × Nat) => entry.1 != axis)

def Join.direct (j : Join) : Bool :=
  (!j.sizes.isEmpty && j.slots == List.range j.sizes.length) && j.cuts == j.sizes.map some &&
  j.frames == List.replicate j.sizes.length (j.frames.headD []) &&
  j.placements.map Prod.snd == j.declared

inductive Weight
  | unknown | fixed | linear
  deriving DecidableEq, Inhabited

inductive Kernel
  | unknown | fixed | source | product (i j : Nat) | plus (i j : Nat) (sub : Bool)
  deriving Inhabited

/-- At fixed joined coordinate every Einstein product here is bilinear
    between fibres (the other axes may still be summed or broadcast). -/
def kernel (target peer axis : Nat) (like : Array Nat) (labels : Array (List Nat)) (k : Nat) (n : Node) : Kernel :=
  let has := fun i => (labels[i]?.getD []).contains axis
  match n.op, n.args with
  | .input i _, [] => if i == peer && has k then .source else .unknown
  | .state, [] | .const _, [] | .leaf .., [] => if has k then .unknown else .fixed
  | .ein, [i,j] | .co "mul", [i,j] =>
    -- Differential's expand/sum_to_size may squeeze a retained axis.
    -- There, accept only an ordinary product or the actual target join's shape.
    let shape := like[k]?.getD (target + 2)
    if (has i || has j) == has k && (!has k || shape == 0 || shape == target + 1)
    then .product i j else .unknown
  | .co "add", [i,j] => if has i == has k && has j == has k then .plus i j false else .unknown
  | .co "sub", [i,j] => if has i == has k && has j == has k then .plus i j true else .unknown
  | _, _ => .unknown

def step (st : Array Weight) (op : Kernel) : Weight :=
  let get := fun i => st[i]?.getD .unknown
  match op with
  | .source => .linear
  | .fixed => .fixed
  | .product i j => match get i, get j with
    | .fixed, w | w, .fixed => w
    | _, _ => .unknown
  | .plus i j _ => if get i == get j then get i else .unknown
  | .unknown => .unknown

def weights (f : Nat → Node → Kernel) (ns : List Node) :=
  ns.foldl (fun st n => st.push (step st (f st.size n))) #[]

/-- A checked cuts vector is interned once. Bind its occurrence to
    the consumer's executed slots, including the leading row axes. -/
structure Port where
  axis : Nat
  cuts : Nat
  output : List (Nat × Nat)
  input : List (Nat × Nat)

/-- (feature slot or 0, number of physical axes). An extra row label
    on one side requires a proof of where the executor inserts a
    broadcast axis on the other. Do not infer this from feature cuts. -/
def Port.rows (a : Port) := a.input.filter fun slot => slot.1 == 0

def paired (a b : Port) (target peer : Nat) (like : Array Nat) (p : Program) : Bool :=
  a.output == a.input && b.output == b.input && a.rows == b.rows &&
  a.axis == b.axis && a.cuts == b.cuts &&
  (weights (kernel target peer b.axis like p.labels) p.nodes).back? == some .linear

open Protocol

def frame : Parser (List (Nat × Nat)) := do
  repeatP (Prod.mk <$> nat <*> nat) (← nat)

/-- Verify a proposed union of connected components, including all
    data edges and shared parameter uses. Extra unproved dependencies
    can only shrink this union. -/
def covers (marked good : Array Bool) (edges : List (Nat × Nat)) :=
  (List.range marked.size).all (fun i => !(marked[i]?.getD false) || good[i]?.getD false) &&
  edges.all (fun e => marked[e.1]?.getD false == marked[e.2]?.getD false)

/-- Directed dataflow, in either topological order. Edges to parameter
    vertices distinguish separate uses from an actual shared allocation.
    A gate restricts paths to e.g. certified zeros. -/
structure Vertex where
  seed : Bool
  gate : Bool
  prev : List Nat

abbrev ReachTable := Array (Bool × Bool)

def entry (st : ReachTable) (i : Nat) := st[i]?.getD (false,false)

def mark (st : ReachTable) (x : Vertex) :=
  let strict := x.gate && x.prev.any (fun i => (entry st i).1)
  (x.gate && x.seed || strict, strict)

def reach (rows : List Vertex) : ReachTable :=
  rows.foldl (fun st x => st.push (mark st x)) #[]

def ordered (rows : List Vertex) : Bool :=
  rows.zipIdx.all fun (x,i) => x.prev.all (· < i)

def reachable : Parser String := do
  let mut rows := #[]
  for _ in [:← nat] do
    rows := rows.push (Vertex.mk (← flag) (← flag) (← ids))
  if !(← get).isEmpty then throw "trailing input"
  if !ordered rows.toList then return "?"
  return " ".intercalate ((reach rows.toList).toList.map fun (hit,strict) =>
    ScalarApi.bit hit ++ ScalarApi.bit strict)

def component : Parser String := do
  let marked ← repeatP flag (← nat)
  let good ← repeatP flag (← nat)
  let edges ← frame
  if !(← get).isEmpty then throw "trailing input"
  return toString (covers marked.toArray good.toArray edges)

/-- Physical extents, last first. Zero denotes an unknown carrier
    width. Only a singleton can be broadcast into such a slot. -/
def fits : List Nat → List Nat → Bool
  | [], _ => true
  | _ :: _, [] => false
  | t :: ts, n :: ns => (t == 1 || (t != 0 && t == n)) && fits ts ns

def tableShape : Parser String := do
  let ok := fits (← ids) (← ids)
  if !(← get).isEmpty then throw "trailing input"
  return toString ok

/-- The measured endpoints are supplied after conversion to the
    requested dtype, not extra assumptions about the table's entries. -/
def tableSign (lo hi : Rat) : Sign :=
  ⟨decide (0 ≤ lo), decide (hi ≤ 0), decide (0 < lo), decide (hi < 0)⟩

def signs : Parser String := do
  let s := tableSign (← rat) (← rat)
  if !(← get).isEmpty then throw "trailing input"
  return String.intercalate " " ([s.nn, s.np, s.pos, s.neg].map ScalarApi.bit)

def nonexpanding (xs : List Rat) := xs.all fun x => decide (-1 ≤ x ∧ x ≤ 1)

def tableValues : Parser String := do
  let ok := nonexpanding (← boundedList rat)
  if !(← get).isEmpty then throw "trailing input"
  return toString ok

/-- A preliminary range check on chains of fixed scalar arithmetic.
    A level k is an absolute bound 2^k. Bound each step by another
    exactly representable power, at most 2^15 even in binary16. -/
inductive Arithmetic
  | source (i : Nat)
  | literal (q : Rat)
  | add (i j : Nat) (sub : Bool)
  | mul (i j : Nat)
  | unitLeaf
  | carry (args : List Nat)
  | contraction (i j count : Nat)
  | draw (bound : Nat)
  | unknown

def arithmetic (count : Nat) (n : Node) : Arithmetic :=
  match n.op, n.args with
  | .input i _, [] => .source i
  | .const q, [] => .literal q
  | .co "add", [i,j] => .add i j false
  | .co "sub", [i,j] => .add i j true
  | .co "mul", [i,j] | .sharedMul, [i,j] => .mul i j
  | .ein, [i,j] => .contraction i j count
  | .draw, [] => .draw count
  | .leaf .., [] | .param .., [] | .epsilon, [] | .relation .., [] => .unitLeaf
  | .cat, xs => .carry xs
  | .alias, [i] | .stop, [i] | .copy, [i] | .radix, [i] | .patch, [i] => .carry [i]
  | .co "neg", [i] | .co "identity", [i] | .co "abs", [i] | .co "relu", [i] => .carry [i]
  | .co "div", [i,_] => .carry [i]  -- separately certified by divisor_sound
  | _, _ => .unknown

def encloses (q : Rat) (k : Nat) := decide (-((2 : Rat)^k) ≤ q ∧ q ≤ (2 : Rat)^k)

def level (counts inputs st : Array Nat) (n : Node) : Nat :=
  let get := fun i => st[i]?.getD 0
  match arithmetic (counts[st.size]?.getD 0) n with
  | .source i => inputs[i]?.getD 0
  | .literal q => ((List.range 16).find? (encloses q)).getD 16
  | .add i j _ => max (get i) (get j) + 1
  | .mul i j => get i + get j
  | .unitLeaf => 0
  | .carry js => js.foldl (fun k i => max k (get i)) 0
  | .contraction i j c =>
    let k := if c == 0 then 16 else ((List.range 16).find? fun k => decide (c ≤ 2^k)).getD 16
    get i + get j + k
  | .draw c => if c == 0 then 16 else ((List.range 16).find? fun k => decide (c ≤ 2^k)).getD 16
  | .unknown => 16

def rangePass (counts inputs : Array Nat) (st : Array Nat) : List Node → Option (Array Nat)
  | [] => some st
  | n :: ns =>
    let k := level counts inputs st n
    if k ≤ 15 then rangePass counts inputs (st.push k) ns else none

/-- Per instruction: leaf extents (in label order, zero if unknown),
    a possibly expanded table flag, and the keep probability of a fixed inverted Bernoulli, if any. -/
abbrev Evidence := Array (List Nat × Bool × Rat)

def width (p : Program) (e : Evidence) (i a : Nat) : Nat :=
  let labels := p.labels[i]?.getD []
  let (sizes, expands, _) := e[i]?.getD ([],false,0)
  let n := sizes[labels.idxOf a]?.getD 0
  if !labels.contains a then 1 else if expands && n == 1 then 0 else n

/-- A known nonsingleton pins the length even when the opposite
    operand is unknown: a successful broadcast cannot enlarge it. -/
def span (a b : Nat) : Nat :=
  if a > 1 then a else if b > 1 then b else a * b

def contracted (p : Program) (k i j : Nat) :=
  ((p.labels[i]?.getD [] ++ p.labels[j]?.getD []).eraseDups).filter
    fun a => !(p.labels[k]?.getD []).contains a

def volume (p : Program) (e : Evidence) (k i j : Nat) :=
  ((contracted p k i j).map fun a => span (width p e i a) (width p e j a)).prod

def drawBound (q : Rat) : Nat :=
  if 0 < q ∧ q ≤ 1 then
    (((List.range 16).find? fun k => decide (1 ≤ (2 : Rat)^k * q)).map (2 ^ ·)).getD 0
  else 0

def counts (p : Program) (e : Evidence) : Array Nat :=
  (p.nodes.zipIdx.map fun (n,k) =>
    match n.op, n.args with
    | .ein, [i,j] => volume p e k i j
    | .draw, [] => drawBound (e[k]?.getD ([],false,0)).2.2
    | _, _ => 0).toArray

def checkRange : Parser String := do
  let inputs ← ids
  let evidence ← repeatP (Prod.mk <$> ids <*> (Prod.mk <$> flag <*> rat)) (← nat)
  let p ← ScalarApi.program
  let roots ← if (← get).isEmpty then pure [p.nodes.length-1] else ids
  if !(← get).isEmpty then throw "trailing input"
  let levels := rangePass (counts p evidence.toArray) inputs.toArray #[] p.nodes
  return " ".intercalate (roots.map fun i => (levels.bind (·[i]?)).elim "?" toString)

/-- A computed integer up to 256 in magnitude is exactly representable
    even in bfloat16. Constants already arrive in the requested dtype. -/
def exactResult (q : Rat) : Option Rat :=
  if q.den == 1 && decide (-256 ≤ q.num ∧ q.num ≤ 256) then some q else none

def evaluateFixed (st : Array (Option Rat)) : Arithmetic → Option Rat
  | .literal q => some q
  | .add i j sub => do
    let x ← st[i]?.join
    let y ← st[j]?.join
    exactResult (if sub then x - y else x + y)
  | .mul i j => do
    exactResult ((← st[i]?.join) * (← st[j]?.join))
  | _ => none

def fixedValues (ns : List Node) :=
  ns.foldl (fun st n => st.push (evaluateFixed st (arithmetic 0 n))) #[]

def divisor (st : Array (Option Rat)) (n : Node) : Bool :=
  match n.op, n.args with
  | .co "div", [_,j] => st[j]?.join.any fun q => decide (q ≤ -1 ∨ 1 ≤ q)
  | .co "rsqrt", _ => false
  | _, _ => true

/-- An arithmetic node creates a real result or carries one of its
    inputs. Check this separately from the computed divisor bound:
    the generic sign transfer can lose strictness after rounding. -/
def realNode (n : Node) : Bool :=
  match n.op with
  | .input _ r => r.finite
  | .mask | .red .. | .unsupported | .fold => false
  | .co f => f != "where"
  | .cat | .alias | .stop | .copy | .radix | .patch => !n.args.isEmpty
  | _ => true

/-- Shared physical label occurrences. Zero is unmeasured; positive
    codes are one plus the actual size, so length zero stays distinct. -/
def broadcastable (rows : List (List Nat)) :=
  rows.all fun row =>
    let sizes := row.filter (fun n => n != 0 && n != 2)
    sizes.all (· == sizes.headD 0)

def broadcast : Parser String := do
  let rows ← repeatP ids (← nat)
  if !(← get).isEmpty then throw "trailing input"
  return toString (broadcastable rows)

/-- A nonzero divisor alone does not exclude masked (-infinity) entries.
    Require all upstream programs to be real before using exact support. -/
def realEntries (gains : List Rat) (p : Program) : Bool :=
  nonexpanding gains && p.nodes.all (divisor (fixedValues p.nodes)) &&
    p.nodes.zipIdx.all fun (n,k) => realNode n && n.args.all (· < k)

def domain : Parser String := do
  let gains ← boundedList rat
  let p ← ScalarApi.program
  if !(← get).isEmpty then throw "trailing input"
  return toString (realEntries gains p)

/-- For one alternative (a minimum), the signed powers of its zero
    inputs in each monomial. Negative powers are not licensed by a zero
    fact, even alongside positive powers of other zeros. -/
def project (powers : List (List Rat)) : Option Bool :=
  if powers.all (fun ps => ps.all fun q => decide (0 ≤ q)) then
    some (powers.all fun ps => ps.all fun q => q == 0)
  else none

def limit : Parser String := do
  let powers ← repeatP (do repeatP rat (← nat)) (← nat)
  if !(← get).isEmpty then throw "trailing input"
  return (project powers).elim "?" toString

def placement : Parser (Nat × List (Nat × Nat)) := do
  return (← nat, ← frame)

/-- A nested partition is used as a single piece in the next Cat.
    Zero is an unknown width and never a certificate of a fixed total. -/
def assembled (width : Nat) (parts : List Nat) :=
  width != 0 && parts.all (· != 0) && parts.sum == width

def checkTotal : Parser String := do
  let ok := assembled (← nat) (← ids)
  if !(← get).isEmpty then throw "trailing input"
  return toString ok

/-- An old placement may record only a position's order (code 0);
    its concrete axes must agree with the current producer's execution. -/
def agrees : List Nat → List Nat → Bool
  | [], [] => true
  | a :: xs, b :: ys => (a == 0 || a == b) && agrees xs ys
  | _, _ => false

/-- A straight-line program of physical lengths. Each reference is
    an earlier occurrence, including the operand of an implicit Mod.
    Unsupported maps have no image, not a guessed declared length. -/
inductive Image
  | unknown
  | literal (n : Nat)
  | atom (i : Nat)
  | plus (i j : Nat)
  | times (i j : Nat)
  | positive (i : Nat)
  | fitsAxis (i width : Nat)
  | quotient (i j : Nat)
  | gather (source : Nat) (indices : List Int)
  | slice (i : Nat) (lo hi step : Option Int)
  | roll (i : Nat) (count : Option Nat)
  | radix (i : Nat)
  | expand (i : Nat)
  | require (i j : Nat)
  | common (i j : Nat)

/-- A fixed length or an exact integer multiple of one symbolic axis. -/
abbrev Length := Nat × Option Nat

def getLength (st : Array (Option Length)) (i : Nat) := st[i]?.join

def spanOf (n : Nat) (lo hi step : Option Int) := (Reads.sliceLen n lo hi step).toNat

def Image.length (x : Image) (st : Array (Option Length)) : Option Length :=
  let get := getLength st
  match x with
  | .unknown | .require .. | .positive _ | .fitsAxis .. => none
  | .literal n => some (n, none)
  | .atom i => some (1, some i)
  | .gather _ ids => some (ids.length, none)
  | .roll i count => get (count.getD i)
  | .radix i | .expand i => get i
  | .common i j => do
    let a ← get i
    let b ← get j
    if a == (1, none) then some b
    else if b == (1, none) || a == b then some a else none
  | .plus i j => do
    let a ← get i
    let b ← get j
    if a.2 == b.2 then some (a.1 + b.1, a.2) else none
  | .times i j => do
    let a ← get i
    let b ← get j
    if a.2.isNone then some (a.1 * b.1, b.2)
    else if b.2.isNone then some (a.1 * b.1, a.2) else none
  | .quotient i j => do
    let a ← get i
    let b ← get j
    if b.2.isNone && b.1 != 0 && a.1 % b.1 == 0 then some (a.1 / b.1, a.2) else none
  | .slice i lo hi step => do
    let a ← get i
    if a.2.isNone then some (spanOf a.1 lo hi step, none)
    else if lo.getD 0 == 0 && hi.isNone && step.getD 1 == 1 then some a else none

def Image.ok (x : Image) (st : Array (Option Length)) :=
  match x with
  | .common .. => (x.length st).isSome
  | .require i j => (getLength st i).isSome && getLength st i == getLength st j
  | .fitsAxis i width => width == 1 || getLength st i == some (width, none)
  | .positive i =>
    match getLength st i with
    | some (n, none) => n != 0
    | _ => false
  | .slice _ _ _ step => step.getD 1 != 0
  | .gather i ids =>
    match getLength st i with
    | some (n, none) => ids.all fun k => decide (-(n : Int) ≤ k ∧ k < (n : Int))
    | _ => false
  | _ => true

def images (st : Array (Option Length)) : List Image → Bool
  | [] => true
  | x :: xs => if x.ok st then images (st.push (x.length st)) xs else false

def optInt : Parser (Option Int) := do
  if ← flag then return some (← int) else return none

def parseImage : Parser Image := do
  match ← token with
  | "?" => return .unknown
  | "n" => return .literal (← nat)
  | "a" => return .atom (← nat)
  | "+" => return .plus (← nat) (← nat)
  | "*" => return .times (← nat) (← nat)
  | "p" => return .positive (← nat)
  | "f" => return .fitsAxis (← nat) (← nat)
  | "/" => return .quotient (← nat) (← nat)
  | "g" =>
    let source ← nat
    let mut entries := #[]
    for _ in [:← nat] do
      entries := entries.push (← int)
    return .gather source entries.toList
  | "s" => return .slice (← nat) (← optInt) (← optInt) (← optInt)
  | "m" => return .roll (← nat) none
  | "M" => return .roll (← nat) (some (← nat))
  | "r" => return .radix (← nat)
  | "b" => return .expand (← nat)
  | "=" => return .require (← nat) (← nat)
  | "c" => return .common (← nat) (← nat)
  | _ => throw "unknown image instruction"

/-- The normalized length of each common subexpression, with the
    symbolic atom still scoped to the calling placement pass. -/
def lengths (xs : List Image) : Array (Option Length) :=
  xs.foldl (fun st x => st.push (x.length st)) #[]

def showLength : Option Length → String
  | none => "?"
  | some (n, none) => toString n
  | some (n, some i) => toString n ++ ":" ++ toString i

def checkImages : Parser String := do
  let mut xs := #[]
  for _ in [:← nat] do
    xs := xs.push (← parseImage)
  if !(← get).isEmpty then throw "trailing input"
  -- Keep the certified prefix when a later obligation fails. The
  -- returned lengths still belong to an images_sound program.
  let mut st := #[]
  for x in xs do
    if !x.ok st then break
    st := st.push (x.length st)
  let kept := xs.toList.take st.size
  if !images #[] kept then throw "invalid image kept"
  return " ".intercalate (toString (st.size == xs.size) :: (lengths kept).toList.map showLength)

/-- Physical parameter slots used by an execution, in effective order.
    A raw view needs a complete, injective axis correspondence. -/
def storage (stored : Array Nat) (axes declared : List Nat) : Bool :=
  axes.length == stored.size && axes.eraseDups.length == axes.length &&
  axes.map (fun i => stored[i]?) == declared.map some

def checkStorage : Parser String := do
  let ok := storage (← ids).toArray (← ids) (← ids)
  if !(← get).isEmpty then throw "trailing input"
  return toString ok

def checkFrame : Parser String := do
  let ok := agrees (← ids) (← ids)
  if !(← get).isEmpty then throw "trailing input"
  return toString ok

def checkJoin : Parser String := do
  let j : Join := ⟨← ids, ← ids, ← repeatP placement (← nat), ← repeatP frame (← nat)⟩
  if !(← get).isEmpty then throw "trailing input"
  return toString j.direct

def port : Parser Port := do return ⟨← nat, ← nat, ← frame, ← frame⟩

/-- All outgoing edges, in reverse topological order. Only an
    independently verified uniform multiple is wired as a transport. -/
inductive Use
  | seed
  | reader (occurrence : Nat)
  | transport (next : Nat)
  deriving Inhabited

def uniqueUse (st : Array (Option Nat)) : List Use → Option Nat
  | [.reader i] => some i
  | [.transport i] => st[i]?.join
  | _ => none

def flow (rows : List (List Use)) :=
  rows.foldl (fun st es => st.push (uniqueUse st es)) #[]

def readUse : Parser Use := do
  match ← token with
  | "s" => return .seed
  | "r" => return .reader (← nat)
  | "t" => return .transport (← nat)
  | _ => throw "invalid use"

def routes : Parser String := do
  let rows ← repeatP (do repeatP readUse (← nat)) (← nat)
  if !(← get).isEmpty then throw "trailing input"
  return " ".intercalate ((flow rows).toList.map fun x => x.elim "_" toString)

def run : Parser String := do
  let a ← port
  let b ← port
  let ok := paired a b (← nat) (← nat) (← ids).toArray (← ScalarApi.program)
  if !(← get).isEmpty then throw "trailing input"
  return toString ok

/-- Compare a block with its size-weighted whole on *all* scaling rays.
    The gain of the normalized adjoint is common only under the block law. -/
def alike (x whole : Scale) : Option Bool :=
  match x.le whole, whole.le x with
  | .ok true, .ok true => some true
  | .ok false, _ | _, .ok false => some false
  | _, _ => none

def compareBlock : Parser String := do
  let ok := alike (← ScaleCodec.scale) (← ScaleCodec.scale)
  if !(← get).isEmpty then throw "trailing input"
  return ok.elim "undecided" (fun b => if b then "equal" else "unequal")

/-- A value can require one operand at its joined coordinate, even
    after reducing other labels. Intersect *before* eliminating this one. -/
inductive Need
  | any | left | right | zero
  deriving DecidableEq, Inhabited

def meet (keep : Bool) : Need → Need → Need
  | .zero, _ | _, .zero | .left, .right | .right, .left => .zero
  | .any, b | b, _ => if keep then b else .any

inductive Factor
  | input (right : Bool)
  | times (i j : Nat)
  | plus (i j : Nat) (sub : Bool)
  | other

def factor (n : Node) : Factor :=
  match n.op, n.args with
  | .input 0 _, [] => .input false
  | .input 1 _, [] => .input true
  | .ein, [i,j] | .co "mul", [i,j] => .times i j
  | .co "add", [i,j] => .plus i j false
  | .co "sub", [i,j] => .plus i j true
  | _, _ => .other

/-- A sum or difference inherits any shared certificate of its summands.
    In particular two independent zero products still sum to zero. -/
def common (x y : Need) := if x == y then x else .any

def requireAt (st : Array Need) (keep : Bool) : Factor → Need
  | .input right => if keep then (if right then .right else .left) else .any
  | .plus i j _ => common (st[i]?.getD .any) (st[j]?.getD .any)
  | .times i j => meet keep (st[i]?.getD .any) (st[j]?.getD .any)
  | .other => .any

def needs (axis : Nat) (ls : Array (List Nat)) (ns : List Node) :=
  ns.foldl (fun st n => st.push (requireAt st ((ls[st.size]?.getD []).contains axis) (factor n))) #[]

abbrev Mask := List (Bool × Bool)

def disjoint (mask : Mask) : Bool := mask.all fun pair => pair.1 || pair.2

def restricts (axis : Nat) (p : Program) :=
  (needs axis p.labels p.nodes).back? == some .zero

def forward : Parser String := do
  let ok := disjoint (← repeatP (Prod.mk <$> flag <*> flag) (← nat))
  if !(← get).isEmpty then throw "trailing input"
  return toString ok

/-- Finite changes. At each coordinate the left stays zero, the right
    stays zero, or both stay fixed. A one-sided value keeps that side's
    property up to the product that consumes its label. -/
structure Motion where
  left : Bool
  right : Bool
  fixed : Bool

def Motion.ok (m : Motion) := m.left || m.right || m.fixed

def moving (keep : Bool) : Need → Need → Need
  | .any, _ | _, .any => .any
  | .left, .right | .right, .left | .zero, .zero => .zero
  | .zero, b | b, _ => if keep then b else .any

inductive Change
  | fixed | input (right : Bool) | times (i j : Nat) | plus (i j : Nat) (sub : Bool) | other

def change (n : Node) : Change :=
  match n.op, n.args with
  | .const _, [] | .leaf _ true, [] => .fixed
  | _, _ => match factor n with
    | .input b => .input b
    | .times i j => .times i j
    | .plus i j sub => .plus i j sub
    | .other => .other

def propagate (st : Array Need) (keep : Bool) : Change → Need
  | .fixed => .zero
  | .input b => if keep then (if b then .right else .left) else .any
  | .plus i j _ => common (st[i]?.getD .any) (st[j]?.getD .any)
  | .times i j => moving keep (st[i]?.getD .any) (st[j]?.getD .any)
  | .other => .any

def motions (axis : Nat) (ls : Array (List Nat)) (ns : List Node) :=
  ns.foldl (fun st n => st.push (propagate st ((ls[st.size]?.getD []).contains axis) (change n))) #[]

def still (ms : List Motion) := ms.all Motion.ok

def preserves (axis : Nat) (p : Program) :=
  (motions axis p.labels p.nodes).back? == some .zero

/-- Per program, independent of the runtime masks shared by all readers of a pair. -/
def effects : Parser String := do
  let axis ← nat
  let p ← ScalarApi.program
  if !(← get).isEmpty then throw "trailing input"
  return toString (restricts axis p) ++ " " ++ toString (preserves axis p)

def motion : Parser Motion := do
  let a ← flag
  let b ← flag
  let da ← flag
  let x ← flag
  let y ← flag
  let db ← flag
  return ⟨a && b, x && y, !da && !db⟩

def changes : Parser String := do
  let ok := still (← repeatP motion (← nat))
  if !(← get).isEmpty then throw "trailing input"
  return toString ok

/-- A transport can only multiply in place, by fixed scalar leaves.
    In particular a labelled constant can transpose an equally shaped
    input during alignment. The general direction test alone does not
    exclude that or discharge a nonzero-divisor premise. -/
def gainOp (p : Program) (fac : Array Bool) (k : Nat) (n : Node) : Kernel :=
  let ls := p.labels[k]?.getD []
  let aligned := ls == p.labels.back?.getD []
  match n.op, n.args with
  | .input 0 _, [] => if aligned then .source else .unknown
  | .const q, [] => if ls.isEmpty && q != 0 then .fixed else .unknown
  | .leaf _ true, [] => if ls.isEmpty && fac[k]?.getD false then .fixed else .unknown
  | .co "mul", [i,j] => if aligned || ls.isEmpty then .product i j else .unknown
  | _, _ => .unknown

/-- All roots over one binding share the same verified weight scan.
    Keep the scalar direction and definedness gates at each root. -/
structure GainBank where
  program : Program
  fac : Array Bool
  classes : Array Weight
  checked : classes = weights (gainOp program fac) program.nodes
  direction : Array Direction
  guards : Array Fact

def GainBank.accepts (b : GainBank) (i : Nat) :=
  b.program.arity == 1 && b.direction[i]? == some .multiple &&
  (b.guards[i]?).any (·.safe) && b.classes[i]? == some .linear

def readBank : Parser GainBank := do
  let p ← ScalarApi.program
  let fac := (← repeatP flag (← nat)).toArray
  let base ← rat
  return ⟨p, fac, weights (gainOp p fac) p.nodes, rfl,
    directions ⟨[], fac, base⟩ p.nodes, facts ⟨.exact, [], none, none, none⟩ p.nodes⟩

def transport : Parser String := do
  let b ← readBank
  let roots ← ids
  if !(← get).isEmpty then throw "trailing input"
  return String.join (roots.map fun i => ScalarApi.bit (b.accepts i))

/-- On a unit reference, a product of two individually representable
    attenuations can round to zero. Track a lower bound 2^(-k), only
    through powers that are normal even in the narrowest carrier. -/
inductive Multiplier
  | input
  | literal (q : Rat)
  | product (i j : Nat)
  | other

def multiplier (gain : Rat) (fac : Array Bool) (k : Nat) (n : Node) : Multiplier :=
  match n.op, n.args with
  | .input 0 _, [] => .input
  | .const q, [] => .literal q
  | .leaf _ true, [] => if fac[k]?.getD false then .literal gain else .other
  | .co "mul", [i,j] => .product i j
  | _, _ => .other

def attenuation (limit source : Nat) (st : Array Nat) : Multiplier → Nat
  | .input => source
  | .literal q => ((List.range (limit+1)).find? fun k =>
      decide (1 ≤ (2 : Rat)^k * q ∨ 1 ≤ (2 : Rat)^k * (-q))).getD (limit+1)
  | .product i j => min (limit+1) ((st[i]?.getD (limit+1)) + (st[j]?.getD (limit+1)))
  | .other => (limit+1)

def losses (limit source : Nat) (gain : Rat) (fac : Array Bool) (ns : List Node) :=
  ns.foldl (fun st n => st.push (attenuation limit source st (multiplier gain fac st.size n))) #[]

def gainFloor : Parser String := do
  let limit ← nat
  let source ← nat
  let gain ← rat
  let p ← ScalarApi.program
  let fac ← repeatP flag (← nat)
  let roots ← ids
  if !(← get).isEmpty then throw "trailing input"
  let levels := losses limit source gain fac.toArray p.nodes
  return " ".intercalate (roots.map fun i =>
    let k := levels[i]?.getD (limit+1)
    if k ≤ limit then toString k else "?")

/-- Forward graph occurrences, as opposed to the reverse uses in flow.
    A proposed unary edge carries its complete scalar gain program. -/
structure Producer where
  inputs : List Nat
  joined : Bool
  gain : Option (GainBank × Nat)
  deriving Inhabited

def inheritJoin (st : Array (Option Nat)) (row : Producer) : Option Nat :=
  if row.joined then some st.size
  else match row.inputs, row.gain with
    | [i], some (bank,k) => if bank.accepts k then st[i]?.join else none
    | _, _ => none

def origins (rows : List Producer) :=
  rows.foldl (fun st row => st.push (inheritJoin st row)) #[]

structure Link where
  reader : Nat
  port : Nat
  source : Nat

def linked (rows : Array Producer) (st : Array (Option Nat)) (l : Link) : Bool :=
  let origin := do
    let row ← rows[l.reader]?
    let input ← row.inputs[l.port]?
    st[input]?.join
  origin == some l.source

def readProducer (banks : Array GainBank) : Parser Producer := do
  let inputs ← ids
  match ← token with
  | "j" => return ⟨inputs,true,none⟩
  | "t" =>
    let some bank := banks[← nat]? | throw "missing gain program"
    return ⟨inputs,false,some (bank,← nat)⟩
  | "_" => return ⟨inputs,false,none⟩
  | _ => throw "unknown producer"

def lineage : Parser String := do
  let banks := (← repeatP readBank (← nat)).toArray
  let mut rows := #[]
  for _ in [:← nat] do
    rows := rows.push (← readProducer banks)
  let st := origins rows.toList
  let mut verdicts := #[]
  for _ in [:← nat] do
    let l := Link.mk (← nat) (← nat) (← nat)
    verdicts := verdicts.push (ScalarApi.bit (linked rows st l))
  if !(← get).isEmpty then throw "trailing input"
  return String.join verdicts.toList

end TensorEngine.Core.Blocks
