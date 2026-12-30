/- Slice support of a labelled term (also of its VJP). An edge names one operand
   slice, not a dim name: two occurrences of the same dim need not be copies.
   Source 0 is uncontrolled variation, 1 the cotangent, 2 the weight, 3+i input i.
   Onset reads only emptiness and extra unknowns 3 (packed) and 4 (split); its inputs start at 5. -/
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Copy

inductive Slice
  | port (source : Nat) (shared : Bool)
  | table (rows : List Nat)
  | gather (size : Nat) (indices : List Int) (arg : Nat) (warn : Bool)
  | regroup (args : List Nat) (split pieces : Bool)
  | apply (args : List Nat)
  | join (parts args : List Nat)
  | transport (weight target source : Nat) (fixedSum : Bool)
  | unknown

def uniform (xs : List Nat) := xs.all (· == xs.headD 0)

/-- All axes of a shift fibre are copies. An empty axis declaration gives no information. -/
def covered (axes copies : List Nat) := !axes.isEmpty && axes.all copies.contains

/-- Extra unknown sources in the onset projection only. Once a varying axis packs
    equal digits, a split may expose them again. Do not lose that obligation. -/
def regroup (get : Nat → List Nat) (args : List Nat) (split pieces : Bool) :=
  let deps := (args.flatMap get).eraseDups
  let mixed := deps.contains 3 || args.any fun i => (get i).isEmpty
  if deps.isEmpty || !(mixed || pieces) then deps
  else (if split && mixed then 4 else 3) :: deps

/-- Python-style signed indexing, conditional on the kernel accepting the index. -/
def coordinate (n : Nat) (i : Int) := if i < 0 then (n : Int) + i else i

/-- Zero size on the wire means unknown, not an empty source. -/
def sameIndex (size : Nat) (ids : List Int) :=
  let key := fun i => if size == 0 then i else coordinate size i
  ids.all fun i => key i == key (ids.headD 0)

def unresolved (size : Nat) (ids : List Int) :=
  size == 0 && ids.any (· < 0) && ids.any (· ≥ 0)

def support (get : Nat → List Nat) : Slice → List Nat
  | .port s shared => if shared then [] else [s]
  | .table rows => if uniform rows then [] else [0]
  | .gather n ids a warn =>
    if sameIndex n ids then []
    else if warn && unresolved n ids && !(get a).isEmpty then 4 :: get a else get a
  | .regroup args split pieces => regroup get args split pieces
  | .apply args => (args.flatMap get).eraseDups
  | .join parts args => if uniform parts then (args.flatMap get).eraseDups else [0]
  | .transport w t s fixed =>
    if fixed && (get s).isEmpty then get t else (get w ++ get t).eraseDups
  | .unknown => [0]

/-- A certificate for a whole expression, not a set of possibly independent
    summands. All entries use the same two ordered input assignments.
    A direction bit means strict decrease (true) or strict increase (false).
    A positive bit is a strict value witness on the second assignment.
    Neither an unknown support bit nor a source ID is a certificate. -/
structure Path where
  reduced : Bool := false
  block : Bool := false
  contrast : Bool := false
  pos : Bool := false
  direct : Bool := false
  direction : Option Bool := none
  factor : Option Bool := none   -- nonzero constant: true means negative

def source (free pos : Bool) : Path :=
  { direct := free, direction := if free then some false else none, pos }

def literal (q : Rat) : Path :=
  { pos := 0 < q, factor := if q == 0 then none else some (decide (q < 0)) }

/-- A certified zero cannot supply a strict witness. Keep the obligations. -/
def zeroed (x : Path) : Path :=
  { reduced := x.reduced, block := x.block, contrast := x.contrast }

/-- Opaque maps can depend on all their arguments. There is deliberately
    no branch for distinct occurrences or disjoint sets of possible roots. -/
def inheritPaths (xs : List Path) : Path :=
  { reduced := xs.any Path.reduced, block := xs.any Path.block, contrast := xs.any Path.contrast }

def increasing : Option Term.Fn → Bool
  | some .identity | some .exp | some .tanh | some .sigmoid => true
  | _ => false

def scalar (fn : Option Term.Fn) (xs : List Path) : Path :=
  match xs with
  | [x] => { zeroed x with
      direction := if increasing fn then x.direction else none
      pos := fn == some .rsqrt && x.pos }
  | _ => inheritPaths xs

def contract (args : List (Bool × Path)) : Path :=
  { inheritPaths (args.map Prod.snd) with
    pos := !args.isEmpty && (args.filter Prod.fst).length ≤ 1 &&
      args.all (fun a => a.1 || a.2.pos) }

def negate (x : Path) : Path :=
  { zeroed x with direction := x.direction.map (!·), factor := x.factor.map (!·) }

def multiply (x y : Path) : Path :=
  { inheritPaths [x,y] with
    pos := x.pos && y.pos
    direction := match x.factor, y.factor with
      | some s, _ => y.direction.map (· != s)
      | _, some s => x.direction.map (· != s)
      | _, _ => none }

/-- The rounded endpoints of a fractional unit-stride window stay
    inside the source, so no fill value is inserted. -/
def inside (lo hi : Rat) := decide (0 ≤ lo ∧ lo ≤ hi ∧ hi ≤ 1)

/-- A selection may destroy a previously used two-coordinate contrast.
    Pointwise strict witnesses survive pure reindexing, not inserts. -/
def move (x : Path) (inserts : Bool) : Option Path :=
  if x.contrast then none
  else if inserts then some (zeroed x)
  else some { x with direct := false }

/-- All blocks must witness positivity on the same assignment. -/
def joined (xs : List Path) (deps : List Nat) : Option Path :=
  let x := inheritPaths xs
  if x.contrast then none else
    some { x with block := x.block || !deps.isEmpty, pos := !xs.isEmpty && xs.all Path.pos }

/-- On a nonempty fibre, a strict change at every entry in the same
    direction survives summing or averaging. A possible copy can mark
    the route, but is never used as evidence of equality or variation. -/
def reduce (x : Path) (deps : List Nat) : Option Path :=
  let marked := deps.isEmpty || x.reduced
  if x.contrast || (x.block && marked && !x.pos) then none else
    some { x with reduced := marked, direct := false, factor := none }

/-- Exact extent on a direct input (zero if unknown), and a constancy
    certificate. A false bit makes NO assertion of variation. -/
abbrev Axis := Nat × Bool

def variesApart (x : Path) (left right : List Axis) :=
  x.direct && (left.zip right).any fun p => decide (1 < p.1.1) && p.2.2

def sumPath (x y : Path) : Path :=
  { inheritPaths [x,y] with
    pos := x.pos && y.pos
    direction := if x.direction == y.direction then x.direction else none }

/-- Whitelist for an actual marked addition. Either the whole sum has a
    strict positive value, both terms move strictly together, or a free
    port has a contrast against a certified constant shift. -/
def route (x y : Path) (left right : List Axis) : Option Path :=
  let z := sumPath x y
  if !z.reduced || z.pos || z.direction.isSome then some z
  else if variesApart x left right || variesApart y right left then some { z with contrast := true }
  else none

/-- Witness for a lost copy certificate: a newly live parameter whose
    gradient must have passed through this edge. A fork loses the witness. -/
def exclusive (uses paramUses : Nat) (first : Bool) (parents : List Bool) :=
  uses == 1 && ((paramUses == 1 && first) || parents.any id)

/-- A missing dependency (including a forward reference) gives no information. -/
def read (st : Array (List Nat)) (k : Nat) := st[k]?.getD [0]

def step (st : Array (List Nat)) (n : Slice) := st.push (support (read st) n)

/-- Permutation checks also visit *bound* labels, even if the free slice has no dependence on them.
    An indexed instruction singles out coordinates; a port must follow its stored axis. -/
inductive Action
  | symmetric
  | indexed (axes : List Nat)
  | port (stored used : Nat)
  | table (axis : Nat) (rows : List Nat)

def allows (axis : Nat) : Action → Bool
  | .symmetric => true
  | .indexed axes => !axes.contains axis
  | .port s u => (s == axis) == (u == axis)
  | .table a rows => a != axis || uniform rows

/-- A pointwise pullback built from the seed, negation, addition, and
    multiplication by a broadcast weight. -/
inductive Pull
  | seed
  | neg (x : Nat)
  | add (x y : Nat)
  | weight (x : Nat)

abbrev Coeff := Option (Int × Int)

def coeff (st : Array Coeff) (i : Nat) := st[i]?.getD none

/-- Coefficients of g(a + bw), failing at a nonlinear weight dependence. -/
def linear (st : Array Coeff) : Pull → Coeff
  | .seed => some (1, 0)
  | .neg x => (coeff st x).map fun (a, b) => (-a, -b)
  | .add x y => do
    let (a, b) ← coeff st x
    let (c, d) ← coeff st y
    return (a + c, b + d)
  | .weight x => do
    let (a, b) ← coeff st x
    if b == 0 then some (0, a) else none

def coefficients (ns : List Pull) :=
  ns.foldl (fun st n => st.push (linear st n)) #[]

/-- Can y's whole scale be used for x's weight variation? The direct
    summand in x need not have that scale. -/
def anchor (ns : List Pull) (x y : Nat) :=
  let st := coefficients ns
  match coeff st x, coeff st y with
  | some (_, b), some (0, d) => b != 0 && (b == d || b == -d)
  | _, _ => false

end TensorEngine.Core.Copy
