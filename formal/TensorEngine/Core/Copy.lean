/- Slice support of a labelled term (also of its VJP). An edge names one operand
   slice, not a dim name: two occurrences of the same dim need not be copies.
   Source 0 is uncontrolled variation, 1 the cotangent, 2 the weight, 3+i input i.
   Onset reads only emptiness and extra unknowns 3 (packed) and 4 (split); its inputs start at 5. -/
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
    Powers are compressed: squaring a shared product doesn't unroll its DAG. -/
structure Ray where
  powers : List (Nat × Nat)
  negative : Bool := false
  reduced : Bool := false
  profile : List Bool := []
  deriving DecidableEq

abbrev Origin := List Ray

def atom (k : Nat) : Origin := [{ powers := [(k, 1)] }]

def literal (q : Rat) : Origin :=
  if q == 0 then [] else [{ powers := [], negative := q < 0 }]

def power (x : Ray) (k : Nat) := (x.powers.lookup k).getD 0

def multiply (x y : Ray) : Ray :=
  let keys := (x.powers.map Prod.fst ++ y.powers.map Prod.fst).eraseDups.mergeSort
  -- Both factors are located on the product axes before distributing.
  let axes := x.profile.zipWith (· || ·) y.profile
  ⟨keys.map fun k => (k, power x k + power y k), x.negative != y.negative, x.reduced || y.reduced, axes⟩

def product (x y : Origin) := (x.flatMap fun a => y.map (multiply a)).eraseDups

def negate (x : Origin) := x.map fun a => { a with negative := !a.negative }

/-- Move a summand's variation along the source coordinates of each output.
    New coordinates and not-yet-located atoms defer to the current slice support. -/
def reindex (x : Origin) (refs : List (List Nat)) :=
  x.map fun a => { a with profile := refs.map fun (src : List Nat) =>
    src.isEmpty || src.any fun i => a.profile[i]?.getD true }

/-- Only a reduction on copied axes transports its summand as a value.
    Other functions (including coefficients formed from statistics) start new atoms. -/
def reduce (k : Nat) (x : Origin) (deps : List Nat) :=
  if deps.isEmpty then x.map fun a => { a with reduced := true } else atom k

def sameSources (x y : Origin) :=
  x.all fun a => y.any fun b => a.powers == b.powers && a.negative == b.negative

/-- A join repeating one signed source set keeps all possible reduction
    obligations, even if only one block was reduced. Not a proof of equality. -/
def joined (k : Nat) : List Origin → Origin
  | [] => atom k
  | x :: rest =>
    if rest.all (fun y => sameSources x y && sameSources y x) then
      (x :: rest).flatten.eraseDups
    else atom k

def located (x : Origin) (axes : List Bool) :=
  x.map fun a => { a with profile :=
    if a.profile.length == axes.length then a.profile.zipWith (· && ·) axes else axes }

def opposes (a b : Ray) :=
  a.powers == b.powers && a.profile == b.profile && a.negative != b.negative

/-- Check the actual signed sum. A copied reduction can cancel the whole
    expression only if every formal coordinate has both signs. -/
def route (x y : Origin) (left right : List Bool) : Option Origin :=
  let rays := (located x left ++ located y right).eraseDups
  if rays.any Ray.reduced && rays.all (fun a => rays.any (opposes a)) then none else some rays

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
