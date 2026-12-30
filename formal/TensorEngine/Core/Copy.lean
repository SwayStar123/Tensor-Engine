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

/-- Two shared experiments, one per corner. Free data is a unit
    impulse at that corner, ordinary weights are positive. A hit is
    nonnegative everywhere AND strictly positive at the chosen corner. -/
inductive Pulse
  | unknown | quiet | hit
  deriving DecidableEq

def Pulse.keepZero : Pulse → Pulse
  | .quiet => .quiet
  | _ => .unknown

def Pulse.add : Pulse → Pulse → Pulse
  | .quiet, b => b
  | a, .quiet => a
  | .hit, .hit => .hit
  | _, _ => .unknown

def Pulse.mul : Pulse → Pulse → Pulse
  | .quiet, _ | _, .quiet => .quiet
  | .hit, .hit => .hit
  | _, _ => .unknown

/-- One certificate per expression. Free data and unconstrained normal
    draws use two common assignments (all zero, all positive). Neither
    an unknown support bit nor a source ID is a variation certificate. -/
structure Path where
  reduced : Bool := false
  block : Bool := false
  contrast : Bool := false
  pos : Bool := false       -- positive at high, nonnegative at low
  startsZero : Bool := false -- when pos: zero at low instead of positive
  zero : Bool := false      -- identically zero at this state
  direct : Bool := false
  direction : Option Bool := none  -- false increasing, true decreasing
  factor : Option Bool := none     -- nonzero constant: true means negative
  total : Nat := 0          -- axis with a fixed positive sum; zero if unknown
  data : Bool := false      -- a tensor branch, not just a scalar or stored parameter
  pulse : Bool → Pulse := fun _ => .unknown

def source (free pos : Bool) (data : Bool := true) : Path :=
  { direct := free, startsZero := pos, pos, data
    pulse := fun _ => if pos then .hit else .unknown }

def literal (q : Rat) : Path :=
  { pos := 0 < q, zero := q == 0, factor := if q == 0 then none else some (decide (q < 0))
    pulse := fun _ => if q == 0 then .quiet else if 0 < q then .hit else .unknown }

/-- A positive reading following a zero is a strict change.
    Positivity by itself is deliberately NOT a change. -/
def trend (x : Path) := if x.pos && x.startsZero then some false else x.direction

def forget (x : Path) : Path :=
  { reduced := x.reduced, block := x.block, contrast := x.contrast, data := x.data }

/-- Opaque maps can depend on all their arguments. There is deliberately
    no branch for distinct occurrences or disjoint sets of possible roots. -/
def inheritPaths (xs : List Path) : Path :=
  { reduced := xs.any Path.reduced, block := xs.any Path.block, contrast := xs.any Path.contrast
    data := xs.isEmpty || xs.any Path.data }

/-- Every marked input counts, including repeated uses. Also check
    reconvergence with an unmarked data branch: it can mask the witness. -/
def meets (xs : List Path) :=
  xs.any Path.reduced && (xs.filter fun x => x.reduced || x.data).length ≥ 2

/-- Neither a carried contrast nor equality of summaries is evidence.
    Require a result certificate at the meeting itself. -/
def witnessed (p : Path) :=
  p.zero || p.pos || p.factor.isSome || p.direction.isSome ||
    decide (p.pulse false = .hit) || decide (p.pulse true = .hit)

def checked (xs : List Path) (p : Path) : Option Path :=
  if meets xs && !witnessed p then none else some p

def increasing : Option Term.Fn → Bool
  | some .identity | some .exp | some .tanh | some .sigmoid => true
  | _ => false

def scalar (fn : Option Term.Fn) (xs : List Path) : Path :=
  match xs with
  | [x] => { forget x with
      direction := if increasing fn then trend x else none
      pos := fn == some .sigmoid || fn == some .exp || (fn == some .rsqrt && x.pos && !x.startsZero) }
  | [x,y] => { inheritPaths xs with
      pos := fn == some .div && x.pos && y.pos && !y.startsZero
      startsZero := x.startsZero }
  | _ => inheritPaths xs

def contract (args : List (Bool × Path)) : Path :=
  { inheritPaths (args.map Prod.snd) with
    pos := !args.isEmpty && (args.filter Prod.fst).length ≤ 1 &&
      args.all (fun a => a.1 || a.2.pos)
    startsZero := args.any (fun a => !a.1 && a.2.startsZero)
    zero := args.any (fun a => !a.1 && a.2.zero)
    pulse := fun s => if args.all (fun a => decide (a.2.pulse s = .hit)) then .hit else .unknown }

def negate (x : Path) : Path :=
  { forget x with
    direction := (trend x).map (!·), factor := x.factor.map (!·), zero := x.zero
    pulse := fun s => (x.pulse s).keepZero }

def multiply (x y : Path) (leftScalar rightScalar : Bool) : Path :=
  { inheritPaths [x,y] with
    pos := x.pos && y.pos
    startsZero := x.startsZero || y.startsZero
    pulse := fun s => (x.pulse s).mul (y.pulse s)
    zero := x.zero || y.zero
    factor := x.factor.bind fun s => y.factor.map (· != s)
    total := if leftScalar && x.factor == some false then y.total
      else if rightScalar && y.factor == some false then x.total else 0
    direction := match x.factor, y.factor with
      | some s, _ => (trend y).map (· != s)
      | _, some s => (trend x).map (· != s)
      | _, _ => none }

/-- Rounded endpoints of a fractional unit-stride window stay inside
    the source, so no fill value is inserted. -/
def inside (lo hi : Rat) := decide (0 ≤ lo ∧ lo ≤ hi ∧ hi ≤ 1)

/-- A selection may destroy a previously used two-coordinate contrast.
    Pointwise strict witnesses survive pure reindexing, not inserts. -/
def move (x : Path) (inserts : Bool) (kept : List Nat) : Option Path :=
  if x.contrast then none
  else if inserts then some (forget x)
  else some { x with
    direct := false, total := if kept.contains x.total then x.total else 0
    pulse := fun s => (x.pulse s).keepZero }

/-- Sufficient inequalities for a rounded half-open interval to omit
    the first (false) or last (true) source coordinate. -/
def misses (n : Nat) (lo hi : Rat) (last : Bool) :=
  n != 0 && inside lo hi &&
    (if last then decide (n * hi ≤ (n : Rat) - 1) else decide (1 ≤ n * lo))

def crop (x : Path) (n : Nat) (lo hi : Rat) (kept : List Nat) : Option Path := do
  let y ← move x (!inside lo hi) kept
  return { y with pulse := fun s =>
    if x.direct && misses n lo hi s then .quiet else y.pulse s }

/-- All blocks must agree on the low sign. A concatenation has a
    constant positive total on its joined axis only if every block does. -/
def joined (xs : List Path) (deps : List Nat) (axis : Nat) : Option Path :=
  let x := inheritPaths xs
  let z := xs.all Path.startsZero
  if x.contrast || (meets xs && !xs.any Path.pos && !xs.all Path.zero) then none else
    some { x with
      pulse := fun s => if xs.all (fun a => decide (a.pulse s = .quiet)) then .quiet else .unknown
      block := x.block || !deps.isEmpty
      pos := !xs.isEmpty && xs.all Path.pos && (z || !xs.any Path.startsZero)
      startsZero := z
      total := if !xs.isEmpty && xs.all (·.total == axis) then axis else 0 }

/-- On a nonempty fibre, a strict common change survives summing or
    averaging. Only a certified fixed total on the actual reduced axis
    gives a new constant. A possible copy can only mark a path. -/
def reduce (x : Path) (deps : List Nat) (axis : Nat) : Option Path :=
  let marked := deps.isEmpty || x.reduced
  if x.contrast || (x.block && marked && !x.pos) then none else
    some { x with
      reduced := marked, direct := false, total := 0
      pulse := fun s => (x.pulse s).keepZero
      factor := if axis != 0 && x.total == axis then some false else none }

/-- Exact extent on a direct input (zero if unknown), and a constancy
    certificate. A false bit makes NO assertion of variation. -/
abbrev Axis := Nat × Bool

def variesApart (x : Path) (left right : List Axis) :=
  x.direct && (left.zip right).any fun p => decide (1 < p.1.1) && p.2.2

def fixed (x : Path) := x.zero || x.factor.isSome

def sumPath (x y : Path) : Path :=
  { inheritPaths [x,y] with
    pos := x.pos && y.pos
    startsZero := x.startsZero && y.startsZero
    pulse := fun s => (x.pulse s).add (y.pulse s)
    factor := if x.zero then y.factor else if y.zero then x.factor
      else if x.factor == y.factor then x.factor else none
    direction := if fixed x then trend y else if fixed y then trend x
      else if trend x == trend y then trend x else none }

/-- Only a proved nonzero constant, a strict change of every nonconstant
    contribution in the same direction, or a free-port contrast against
    a certified constant shift may discharge a marked sum. -/
def route (x y : Path) (left right : List Axis) : Option Path :=
  let z := sumPath x y
  if !z.reduced || z.factor.isSome || z.direction.isSome then some z
  else if variesApart x left right || variesApart y right left then some { z with contrast := true }
  else none

/-- The verified alternating kernel is a single positive operation.
    Its input marks and every copied sum inside the schedule survive. -/
def normalized (xs : List Path) (sums : List (List Nat)) (axis : Nat) : Path :=
  { inheritPaths xs with
    reduced := xs.any Path.reduced || sums.any List.isEmpty
    pos := true, total := axis }

/-- Witness for a lost copy certificate: a newly live parameter whose
    gradient must have passed through this edge. A fork loses the witness. -/
def exclusive (uses paramUses : Nat) (first : Bool) (parents : List Bool) :=
  uses == 1 && ((paramUses == 1 && first) || parents.any id)

/-- A missing dependency (including a forward reference) gives no information. -/
def read (st : Array (List Nat)) (k : Nat) := st[k]?.getD [0]

def step (st : Array (List Nat)) (n : Slice) := st.push (support (read st) n)

/-- Slice (i, j) of a table's two axes of extent n, its ids row-major. -/
def entry (n : Nat) (ids : List Nat) (i j : Nat) := ids.getD (i * n + j) 0

def diagonal (n : Nat) (ids : List Nat) := (List.range n).map fun i => entry n ids i i

def offDiagonal (n : Nat) (ids : List Nat) :=
  (List.range n).flatMap fun i => ((List.range n).filter (· != i)).map (entry n ids i)

/-- Both axes permuted together fix the table: c1 I + c2 11^T, slice by slice. -/
def jointlySymmetric (n : Nat) (ids : List Nat) :=
  ids.length == n * n && uniform (diagonal n ids) && uniform (offDiagonal n ids)

/-- Permutation checks also visit *bound* labels, even if the free slice has no dependence on them.
    An indexed instruction singles out coordinates; a port must follow its stored axis; a paired table has two
    axes on one label, permuted together. -/
inductive Action
  | symmetric
  | indexed (axes : List Nat)
  | port (stored used : Nat)
  | table (axis : Nat) (rows : List Nat)
  | pair (axis n : Nat) (ids : List Nat)

def allows (axis : Nat) : Action → Bool
  | .symmetric => true
  | .indexed axes => !axes.contains axis
  | .port s u => (s == axis) == (u == axis)
  | .table a rows => a != axis || uniform rows
  | .pair a n ids => a != axis || jointlySymmetric n ids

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
