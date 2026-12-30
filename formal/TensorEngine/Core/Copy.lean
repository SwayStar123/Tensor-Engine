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

/-- Signed value paths modulo positive scalar factors. Keep the coordinate
    profile of each summand, not the profile of their sum, across reassociation.
    Powers are compressed: squaring a shared product doesn't unroll its DAG.
    For an indirect value the keys are only possible sources. On an ordered
    scalar ray the sign describes the direction of change, not the value. -/
structure Ray where
  powers : List (Nat × Nat)
  negative : Bool := false
  reduced : Bool := false
  profile : List Bool := []
  block : Bool := false
  indirect : Bool := false
  ordered : Bool := false
  direct : Bool := false   -- unreindexed graph input, never a derived value
  pos : Bool := false      -- strictly positive at one common positive specialization
  deriving DecidableEq

abbrev Origin := List Ray

def atom (k : Nat) (direct pos : Bool) : Origin := [{ powers := [(k, 1)], direct, pos }]

def literal (q : Rat) : Origin :=
  if q == 0 then [] else [{ powers := [], negative := q < 0, pos := 0 < q }]

def sources (x : Ray) := x.powers.map Prod.fst

/-- Strict order certificates for the real scalar operations of Term.eval. -/
def increasing : Option Term.Fn → Bool
  | some .identity | some .exp | some .tanh | some .sigmoid => true
  | _ => false

/-- All summands, not just some surviving formal coordinate, must
    have the same strict witness. The empty sum has no such witness. -/
def positive (xs : Origin) := !xs.isEmpty && xs.all Ray.pos

/-- No occurrence ID. A scalar may depend on any input source, including
    through another scalar. Only one signed source to the first power
    gives a direction: it can be read at two ordered values. -/
def scalar (fn : Option Term.Fn) (xs : Origin) : Ray :=
  let keys := (xs.flatMap sources).eraseDups
  let ordered := increasing fn && xs.length == 1 && keys.length == 1 &&
    xs.all (fun a => a.powers == keys.map (·, 1)) && !xs.any Ray.indirect && !xs.any Ray.block
  { powers := keys.map (·, 1)
    negative := ordered && xs.any Ray.negative
    reduced := xs.any Ray.reduced
    block := xs.any Ray.block
    indirect := true
    ordered
    pos := fn == some .rsqrt && positive xs }

/-- A nonempty contraction of positive factors is positive; one
    one-hot factor can instead select a nonempty sub-sum. -/
def contract (args : List (Bool × List Origin)) : Ray :=
  let allPos := args.all fun a => !a.2.isEmpty && (a.1 || a.2.all positive)
  { scalar none ((args.flatMap Prod.snd).flatten) with
    pos := !args.isEmpty && (args.filter Prod.fst).length ≤ 1 && allPos }

def constant (x : Ray) := !x.indirect && x.powers.isEmpty

def power (x : Ray) (k : Nat) := (x.powers.lookup k).getD 0

def multiply (x y : Ray) : Ray :=
  let keys := (sources x ++ sources y).eraseDups.mergeSort
  -- Both factors are located on the product axes before distributing.
  let axes := x.profile.zipWith (· || ·) y.profile
  ⟨keys.map fun k => (k, power x k + power y k), x.negative != y.negative, x.reduced || y.reduced,
    axes, x.block || y.block, x.indirect || y.indirect,
    (x.ordered && constant y) || (y.ordered && constant x), false, x.pos && y.pos⟩

def product (x y : Origin) := (x.flatMap fun a => y.map (multiply a)).eraseDups

def negate (x : Origin) := x.map fun a => { a with negative := !a.negative, pos := false }

/-- Move a summand's variation along the source coordinates of each output.
    New coordinates and not-yet-located atoms defer to the current slice support. -/
def reindex (x : Origin) (refs : List (List Nat)) (inserts : Bool) :=
  x.map fun a => { a with direct := false, pos := a.pos && !inserts, profile := refs.map fun (src : List Nat) =>
    src.isEmpty || src.any fun i => a.profile[i]?.getD true }

/-- A reduction can read several blocks of a join. Take all their
    possible sources and marks, but only their common positivity witness. -/
def aggregate (xs : List Origin) (deps : List Nat) : Ray :=
  let x := scalar none xs.flatten
  { x with reduced := deps.isEmpty || x.reduced, pos := !xs.isEmpty && xs.all positive }

/-- Unresolved blocks may cancel within a reduction itself. Do not
    turn a marked mixture into a single separation witness without a
    common positive assignment. Non-block choices (e.g. zero states)
    remain separate for a copied reduction. -/
def reduce (xs : List Origin) (deps : List Nat) : Option (List Origin) :=
  if deps.isEmpty && !xs.flatten.any Ray.block then
    some (xs.map fun x => x.map fun a => { a with reduced := true, direct := false })
  else
    let x := aggregate xs deps
    if x.block && x.reduced && !x.pos then none else some [[x]]

/-- A join selects one block, not all rays of all blocks at once. Check
    possible pairs separately: an impossible cross term cannot witness
    separation of the actual pair. Unknown alignment may cost a refusal. -/
abbrev Choices := List Origin

def joined (parts : List Choices) (deps : List Nat) : Choices :=
  let mark := fun (x : Origin) => x.map fun a => { a with block := a.block || !deps.isEmpty }
  (parts.flatten.map mark).eraseDups

def combine (xs ys : Choices) (f : Origin → Origin → Option Origin) : Option Choices := do
  let pairs := xs.flatMap fun x => ys.map (f x)
  return (← pairs.mapM id).eraseDups

def located (x : Origin) (axes : List Bool) :=
  x.map fun a => { a with profile :=
    if a.profile.length == axes.length then a.profile.zipWith (· && ·) axes else axes }

def opposes (a b : Ray) :=
  a.powers == b.powers && a.profile == b.profile && a.negative != b.negative

/-- Only a free input has independently assignable coordinates. Support
    of a derived value is not evidence that it actually varies. -/
def variesApart (a b : Ray) :=
  a.direct && (a.profile.zip b.profile).any fun p => p.1 && !p.2

/-- A block summary may hide a literal contribution or internal
    opposition. Never rely on disjoint source lists in this case. -/
def common (a b : Ray) :=
  a.block || b.block || ((sources a).isEmpty && (sources b).isEmpty) || (sources a).any (sources b).contains

/-- An unverified scalar sharing sources cannot witness separation by
    syntactic inequality. Require a coordinate or a common strict direction. -/
def compatible (a b : Ray) :=
  !(a.indirect || b.indirect) || !common a b || variesApart a b || variesApart b a ||
    (a.ordered && b.ordered && a.negative == b.negative)

/-- Check the formal signed sum. Before deduplication, require a common
    positive specialization or resolve the possible scalar collisions. -/
def route (x y : Origin) (left right : List Bool) : Option Origin :=
  let terms := located x left ++ located y right
  let rays := terms.eraseDups
  if rays.any Ray.reduced && ((!positive terms && !decide (terms.Pairwise fun a b => compatible a b = true)) ||
      rays.all (fun a => rays.any (opposes a))) then none else some rays

/-- Whole-axis variation does not separate rays on a proper block. In
    that case route on the signed sources alone, for both operands. -/
def aligned (x y : Origin) (l r : List Bool) :=
  if x.any Ray.block || y.any Ray.block then route x y [] [] else route x y l r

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
