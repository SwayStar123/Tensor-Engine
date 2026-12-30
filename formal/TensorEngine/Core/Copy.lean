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

/-- An origin follows a single-source path. The flag records a reduction with
    empty slice support on all of its reduced axes. At an additive join we
    require a separate law if such a path meets its own source again. -/
abbrev Origin := Nat × Bool

def route (fresh : Nat) (sources : List Origin) (reductions : List (List Nat)) (add : Bool) :
    Option Origin :=
  match sources with
  | [x] => some (x.1, x.2 || reductions.any List.isEmpty)
  | [x, y] => if add && x.1 == y.1 && (x.2 || y.2) then none else some (fresh, false)
  | xs => if add && xs.any Prod.snd then none else some (fresh, false)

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
