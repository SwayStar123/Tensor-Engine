/- The normal form of flat scales (`exponents.normal`), the order search it runs on (ported from the recorded twin
   `exponents._violation`, in its order) and the summands of two normal forms (`exponents._summands`). Steps are
   metered one per candidate a search tries (`exponents.search_budget`). A scale is the max over groups of each group's
   min. Soundness: `Proofs/Core/FlatNormal.lean`, `FlatSearch.lean`, `FlatSummands.lean`. -/
import TensorEngine.Core.Flat

namespace TensorEngine.Core.Flat

abbrev Group := List Mono
abbrev Scale := List Group

inductive Stop where
  | exhausted
  | error (why : String)

/-- The searches' steps so far (`exponents._spend`), refused past the budget read (`none`: unlimited). -/
abbrev M := ReaderT (Option Nat) (StateT Nat (Except Stop))

def spend : M Unit := do
  let n := (← get) + 1
  if let some limit ← read then
    if limit < n then throw .exhausted
  set n

def lift {α : Type} : Except String α → M α
  | .ok a => pure a
  | .error e => throw (.error e)

/-- The first `some` of `k` along the list. -/
def firstSome {α β : Type} (k : α → M (Option β)) : List α → M (Option β)
  | [] => pure none
  | a :: as => do
    match ← k a with
    | some b => pure (some b)
    | none => firstSome k as

/-- `exponents._choose`: a ray positive on `rows` where every option `(F, first)` has a member `h` of `first` strictly
    below the rest of `first` and every other member of `F`, trying each option's candidates in order; `ray`, positive on
    `rows`, serves where it lies in the new cone too. -/
def choose : List (Group × List Mono) → List Mono → Option Mono → M (Option Mono)
  | [], _, ray => pure ray
  | (F, first) :: rest, rows, ray => firstSome (fun h => do
      spend
      let new := (F.filter (· != h)).map (Mono.sub · h) ++ (first.filter (· != h)).map (Mono.sub · h)
      let w ← match ray with
        | some r => if new.all fun row => 0 < Mono.dot r row then pure (some r) else lift (positive (rows ++ new))
        | none => lift (positive (rows ++ new))
      match w, rest with
      | some w, _ :: _ => choose rest (rows ++ new) (some w)
      | w, _ => pure w) first

/-- `exponents._search`: the options by their candidates' count (stable), none if one has no candidate. -/
def search (options : List (Group × List Mono)) : M (Option Mono) :=
  if options.any (·.2.isEmpty) then pure none
  else if options.isEmpty then pure (some #[])
  else choose (options.mergeSort fun a b => a.2.length ≤ b.2.length) [] none

/-- `exponents._violation`: a ray where `f` exceeds `g`, or none. A member of a group of `g` that a member of `F`
    lies below is never below `min F`. -/
def violation (f g : Scale) : M (Option Mono) :=
  firstSome (fun F => search (g.map fun H => (F, H.filter fun h => !F.any (Mono.le · h)))) f

/-- `f` at most `g` on every ray: no violation. -/
def below (f g : Scale) : M Bool := return (← violation f g).isNone

/-- `exponents._same`: each at most the other. -/
def same (f g : Scale) : M Bool := do
  if !(← below f g) then return false
  below g f

/-- A sorted list's repeats dropped. -/
def dedup {α : Type} [BEq α] : List α → List α
  | a :: b :: rest => if a == b then dedup (b :: rest) else a :: dedup (b :: rest)
  | l => l

/-- Python's order on groups (`exponents._sorted`): their monomials in turn, a prefix first. -/
def groupCmp : Group → Group → Ordering
  | [], [] => .eq
  | [], _ :: _ => .lt
  | _ :: _, [] => .gt
  | a :: as, b :: bs => match Mono.cmp a b with
    | .eq => groupCmp as bs
    | o => o

/-- `exponents._sorted`: each group's distinct monomials sorted, then the distinct groups sorted. -/
def sorted (groups : Scale) : Scale :=
  dedup ((groups.map fun g => dedup (g.mergeSort fun a b => Mono.cmp a b != .gt)).mergeSort
    fun g h => groupCmp g h != .gt)

/-- The members of a group no other member lies below. -/
def undominated (g : Group) : Group := g.filter fun m => !g.any fun o => Mono.le o m && o != m

/-- `_normal_form`'s first phase on one group: its undominated members, then each dropped in turn where the rest's
    min lies below it on every ray. -/
def trimGroup (g : Group) : M Group := do
  let g := undominated g
  g.foldlM (init := g) fun g m => do
    let rest := g.filter (· != m)
    if rest.isEmpty then return g
    if ← below [rest] [[m]] then return rest
    return g

/-- The second phase: each group in turn, shortest first, kept unless it lies below the kept ones, dropping the kept
    ones that then lie below the rest. -/
def insertGroups (groups : Scale) : M Scale :=
  (groups.mergeSort fun g h => g.length ≤ h.length).foldlM (init := []) fun kept g => do
    if !kept.isEmpty then
      if ← below [g] kept then return kept
    let kept ← kept.foldlM (init := kept) fun kept h => do
      if ← below [h] ((kept ++ [g]).filter (· != h)) then pure (kept.erase h) else pure kept
    pure (kept ++ [g])

/-- One pass of the third phase: each group's monomials whose removal leaves the max unchanged dropped, then (if
    one was) the groups below the rest. Whether a monomial was dropped. -/
def trimPass (kept : Scale) : M (Scale × Bool) := do
  let (kept, changed) ← (List.range kept.length).foldlM (init := (kept, false)) fun (kept, changed) i =>
    kept[i]!.foldlM (init := (kept, changed)) fun (kept, changed) m => do
      let fewer := kept[i]!.filter (· != m)
      if fewer.isEmpty then return (kept, changed)
      if ← below [fewer] kept then return (kept.set i fewer, true)
      return (kept, changed)
  if !changed then return (sorted kept, false)
  let kept ← kept.foldlM (init := kept) fun kept g => do
    let rest := kept.filter (· != g)
    if rest.isEmpty then return kept
    if ← below [g] rest then return kept.erase g
    return kept
  pure (sorted kept, true)

/-- The third phase: passes until one drops nothing (each other pass drops a monomial, so `fuel` passes, one more
    than the monomials, suffice). -/
def trim : Nat → Scale → M Scale
  | 0, _ => throw (.error "the normal form's passes did not settle")
  | fuel + 1, kept => do
    let (kept, changed) ← trimPass kept
    if changed then trim fuel kept else pure kept

/-- `Envelope.get`: the max over groups of the min of their monomials' exponents of axis `x`. -/
def value (s : Scale) (x : Int) : Rat := ((s.map fun g => (g.map (Mono.get · x)).min?.getD 0).max?).getD 0

/-- `exponents.normal`: `_sorted`, `_reduced` and `_normal_form`. A normal form that is a min or a max of its own
    monomials is renormalised as one, at most once more (`fuel`). -/
def normal : Nat → Scale → M Scale
  | 0, _ => throw (.error "the normal form recursed past its depth")
  | fuel + 1, groups => do
    let groups := sorted ((sorted groups).map undominated)
    let singles := groups.filterMap fun | [h] => some h | _ => none
    let groups := groups.filter fun g => !g.any fun m => singles.any fun h => Mono.le m h && g != [h]
    let kept ← insertGroups (sorted (← groups.mapM trimGroup))
    let kept ← trim (kept.foldl (· + ·.length) 1) (sorted kept)
    match kept with
    | [[m]] => pure [[m]]
    | _ =>
      let axes := dedup ((kept.flatMap fun g => g.flatMap fun m => (Mono.axes m).toList).mergeSort (· ≤ ·))
      let linear := Mono.ofValues (axes.map fun x => (x, value kept x))
      if ← same kept [[linear]] then return [[linear]]
      if 1 < kept.length && kept.any (1 < ·.length) then
        let monos := kept.flatten.eraseDups
        let above ← monos.filterM fun m => below kept [[m]]
        if !above.isEmpty then
          if ← same kept [above] then return ← normal fuel [above]
        let under := (← monos.filterM fun m => below [[m]] kept).map ([·])
        if !under.isEmpty then
          if ← same kept under then return ← normal fuel under
      pure kept

/-- `exponents._summands`' options for one group: every other group, its members not strictly above one of the
    group's. -/
def summandOptions (groups : Scale) (group : Group) : List (Group × List Mono) :=
  (groups.filter (· != group)).map fun hs => (group, hs.filter fun h => !group.any fun m => Mono.le m h && m != h)

/-- `exponents._summands`: pairs of groups (by index) whose groups of pairwise sums have `f + g` as their max. -/
def summands (f g : Scale) : M (List (Nat × Nat)) :=
  ((List.range f.length).flatMap fun i => (List.range g.length).map fun j => (i, j)).filterM fun (i, j) =>
    return (← search (summandOptions f f[i]! ++ summandOptions g g[j]!)).isSome

end TensorEngine.Core.Flat
