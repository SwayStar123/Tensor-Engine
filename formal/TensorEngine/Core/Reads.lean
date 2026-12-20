/- The verified core's read analysis: the per-op transfer of `tensor_engine/index_maps.py` (what an op reads of each
   input for what is read of its output) and the count arithmetic its certainty rests on, in Lean core only. The graph
   walk stays in Python (`index_maps.reads`). Soundness: `Proofs/Core/Reads.lean`.

   Positions are anchored (k ≥ 0 from the start, k < 0 from the end); a feature dim's read parts are intervals of its
   fraction [0, 1). The transfer asks its count comparisons of an oracle (`Cmp`): `floorCmp` decides them with each
   free count at least its floor (proved sound there); `eventualCmp` answers them for every large enough count and
   records the floor each answer holds from (untrusted: it only proposes the floors `floorCmp` then runs at). -/

namespace TensorEngine.Core.Reads

def maxListed : Int := 64
def maxBlocks : Nat := 16
def valuesSearched : Nat := 4096

/-- A count expression (`graph.count_value`'s): `dim` a fixed dim (id, extent), `leaf` a free count; `other` a kind
    outside the class (its kind, its fixed value where it has one, its sub-expressions). -/
inductive CExpr where
  | const (n : Int)
  | dim (id : String) (extent : Int)
  | leaf (id : String)
  | add (args : List CExpr)
  | mul (args : List CExpr)
  | floordiv (a b : CExpr)
  | slice (e : CExpr) (start stop step : Option Int)
  | max (args : List CExpr)
  | min (args : List CExpr)
  | other (kind : String) (exact : Option Int) (args : List CExpr)
  deriving Repr, Inhabited

mutual
/-- Structural equality (a derived `BEq` of a nested type is partial, so opaque to proofs). -/
def CExpr.beq : CExpr → CExpr → Bool
  | .const a, .const b => a == b
  | .dim i a, .dim j b => i == j && a == b
  | .leaf i, .leaf j => i == j
  | .add as, .add bs | .mul as, .mul bs | .max as, .max bs | .min as, .min bs => CExpr.beqList as bs
  | .floordiv a b, .floordiv c d => a.beq c && b.beq d
  | .slice e a b c, .slice f a' b' c' => e.beq f && a == a' && b == b' && c == c'
  | .other k v as, .other k' v' bs => k == k' && v == v' && CExpr.beqList as bs
  | _, _ => false

def CExpr.beqList : List CExpr → List CExpr → Bool
  | [], [] => true
  | a :: as, b :: bs => a.beq b && CExpr.beqList as bs
  | _, _ => false
end

instance : BEq CExpr := ⟨CExpr.beq⟩

/-- Python's `slice(start, stop, step).indices(n)` (n clamped to 0; step 0 reads as 1). -/
def indices (n : Int) (start stop step : Option Int) : Int × Int × Int :=
  let len := Max.max n 0
  let s := match step with | some 0 | none => 1 | some s => s
  if s > 0 then
    let clamp (b : Int) := if b < 0 then Max.max (b + len) 0 else Min.min b len
    ((start.map clamp).getD 0, (stop.map clamp).getD len, s)
  else
    let clamp (b : Int) := if b < 0 then Max.max (b + len) (-1) else Min.min b (len - 1)
    ((start.map clamp).getD (len - 1), (stop.map clamp).getD (-1), s)

/-- Python's `len(range(n)[start:stop:step])`. -/
def sliceLen (n : Int) (start stop step : Option Int) : Int :=
  let (a, b, s) := indices n start stop step
  if s > 0 then Max.max 0 ((b - a + s - 1) / s) else Max.max 0 ((a - b - s - 1) / (-s))

namespace CExpr

/-- `count_value` with free leaf `i` at `ρ i`; max / min of lower bounds by their values (`_value`). -/
def valueWith (ρ : String → Int) : CExpr → Int
  | const n => n
  | dim _ n => n
  | leaf i => ρ i
  | add as => (as.map (valueWith ρ)).sum
  | mul as => (as.map (valueWith ρ)).foldl (· * ·) 1
  | floordiv a b => Int.fdiv (valueWith ρ a) (valueWith ρ b)
  | slice e a b c => sliceLen (valueWith ρ e) a b c
  | max as => match as.map (valueWith ρ) with | [] => 0 | v :: vs => vs.foldl Max.max v
  | min as => match as.map (valueWith ρ) with | [] => 0 | v :: vs => vs.foldl Min.min v
  | other _ v _ => v.getD 0

/-- `_value`: every free leaf at `F`. -/
def value (F : Int) (e : CExpr) : Int := e.valueWith fun _ => F

/-- `graph.exact_count`: the value at every shape, where no free leaf is read. -/
def exact : CExpr → Option Int
  | const n => some n
  | dim _ n => some n
  | leaf _ => none
  | add as => (as.mapM exact).map List.sum
  | mul as => (as.mapM exact).map (·.foldl (· * ·) 1)
  | floordiv a b => match exact a, exact b with | some x, some y => some (Int.fdiv x y) | _, _ => none
  | slice e a b c => (exact e).map (sliceLen · a b c)
  | max as => (as.mapM exact).bind fun | [] => none | v :: vs => some (vs.foldl Max.max v)
  | min as => (as.mapM exact).bind fun | [] => none | v :: vs => some (vs.foldl Min.min v)
  | other _ v _ => v

/-- Definedness for substituting a computed count. The total Lean
    operations alone do not witness a Python division or slice. -/
def defined : CExpr → Bool
  | const _ | dim .. | leaf _ => true
  | add xs | mul xs | max xs | min xs => (xs.map defined).all id
  | floordiv a b => a.defined && b.defined && b.exact.getD 0 != 0
  | slice a _ _ step => a.defined && step.getD 1 != 0
  | other .. => false

/-- `_leaves`: the free leaves, each once, in first-seen order. -/
def leaves : CExpr → List String
  | const _ | dim _ _ => []
  | leaf i => [i]
  | add as | mul as | max as | min as | other _ _ as => (as.flatMap leaves).eraseDups
  | floordiv a b => (leaves a ++ leaves b).eraseDups
  | slice e _ _ _ => leaves e

def free (e : CExpr) : Bool := !e.leaves.isEmpty

/-- `_in_class`: affine in the free counts with nonnegative coefficients (any constant term), a floor by a positive
    constant of one, or its slice by literal bounds of positive step not from the end to a fixed stop. -/
def inClass : CExpr → Bool
  | const _ | dim _ _ | leaf _ => true
  | add as => (as.map inClass).all id
  | mul as => (as.filter free).length ≤ 1 && (as.map fun a =>
      if a.free then a.inClass else match a.exact with | some v => 0 ≤ v | none => false).all id
  | floordiv a b => a.inClass && !b.free && (b.exact.getD 0) > 0
  | slice e a b c =>
      let fromEnd := match a, b with | some a, some b => a < 0 && 0 ≤ b | _, _ => false
      c.all (0 < ·) && !fromEnd && e.inClass
  | max _ | min _ | other _ _ _ => false

end CExpr

/-- An eventual value: finite, or unbounded. -/
inductive Lim where
  | fin (n : Int)
  | inf
  deriving Repr, BEq, Inhabited

namespace Lim

def ge : Lim → Int → Bool | fin n, c => c ≤ n | inf, _ => true

def le : Lim → Int → Bool | fin n, c => n ≤ c | inf, _ => false

def add : Lim → Lim → Lim | fin a, fin b => fin (a + b) | _, _ => inf

def max : Lim → Lim → Lim | fin a, fin b => fin (Max.max a b) | _, _ => inf

def min : Lim → Lim → Lim
  | fin a, fin b => fin (Min.min a b) | fin a, inf | inf, fin a => fin a | inf, inf => inf

/-- `min(limit, c)` as an integer. -/
def minInt : Lim → Int → Int | fin n, c => Min.min n c | inf, c => c

end Lim

namespace CExpr

/-- `_limit`: the value `value F` tends to as F grows (reached at a finite F). -/
def limit (e : CExpr) : Lim :=
  if !e.free then .fin (e.value 1) else
  match e with
  | add as => (as.map limit).foldl Lim.add (.fin 0)
  | mul as =>
      let k := ((as.filter (!·.free)).map (value 1)).foldl (· * ·) 1
      let lf : Option Lim := ((as.map fun a => (a.free, a.limit)).find? (·.1)).map (·.2)
      if k == 0 then .fin 0 else match lf with | some (.fin n) => .fin (k * n) | _ => .inf
  | floordiv a b => match a.limit with | .fin n => .fin (Int.fdiv n (b.value 1)) | .inf => .inf
  | max as => match as.map limit with | [] => .fin 0 | l :: ls => ls.foldl Lim.max l
  | min as => match as.map limit with | [] => .fin 0 | l :: ls => ls.foldl Lim.min l
  | slice s a b c =>
      match s.limit with
      | .fin n => .fin (sliceLen n a b c)
      | .inf =>
          if b.all (· < 0) && a.all (0 ≤ ·) then .inf
          else .fin (sliceLen (1 + (([a, b].filterMap id).map Int.natAbs).foldl Nat.max 0) a b c)
  | _ => .inf

end CExpr

/-- Over positive free counts, a bounded-size expression containing
    every value of a shared monotone count. The fresh leaf is local to
    this enclosure; it must never be treated as an eventual growth law. -/
def enclose (e : CExpr) : Option (Int × Option Int) :=
  if e.inClass then
    let offset := e.value 1 - 1
    some (offset, match e.limit with
      | .fin n => some (n - offset)
      | .inf => none)
  else none

def enclosed (name : String) (offset : Int) (stop : Option Int) : CExpr :=
  .add [.const offset, .slice (.leaf name) (some 0) stop none]

/-- `_bound`: a lower bound at every shape, itself where in the class, else 0. -/
def bound (e : CExpr) : CExpr := if e.inClass then e else .const 0

/-- What `_at_least` compares: a max / min of lower bounds, else its `bound` (a max / min `_floors` builds is of
    bounds already, so this is `_at_least`'s expression there). -/
def lower : CExpr → CExpr
  | .max as => .max (as.map lower)
  | .min as => .min (as.map lower)
  | e => bound e

/-- `_from`: the least floor from which `value` reaches `c` (doubling, then bisection; untrusted). -/
def fromFloor (e : CExpr) (c : Int) : Nat := Id.run do
  let mut high : Nat := 1
  for _ in [0:512] do
    if e.value high < c then high := 2 * high
  let mut low := high / 2
  for _ in [0:512] do
    if high - low > 1 then
      let mid := (low + high) / 2
      if c ≤ e.value mid then high := mid else low := mid
  return high

/-- The first `y` in `[x, x + fuel)` with `f y > b`. -/
def firstAbove (f : Int → Int) (b : Int) : Int → Nat → Option Int
  | _, 0 => none
  | x, fuel + 1 => if b < f x then some x else firstAbove f b (x + 1) fuel

/-- Each free count's floor (`_FLOOR`, per leaf: an eventual run's thresholds name the leaves they hold for). -/
abbrev Floors := String → Nat

/-- `_values` at floors: the values at most `b` that `e` takes with each free leaf at least its floor and the leaves
    independent; none where not determined (outside the class, or too many assignments). -/
def valuesAt (fl : Floors) (e : CExpr) (b : Int) : Option (List Int) :=
  if !e.inClass then none else
  let ls := e.leaves
  let at_ (assigned : List (String × Int)) : Int := e.valueWith fun i => (assigned.lookup i).getD (fl i)
  let stops := ls.mapM fun l => firstAbove (fun v => at_ [(l, v)]) b (fl l) (valuesSearched + 1)
  match stops with
  | none => none
  | some ends =>
      let ranges := (ls.zip ends).map fun (l, stop) =>
        (List.range (stop - fl l).toNat).map fun (j : Nat) => (j : Int) + fl l
      if (ranges.map List.length).foldl (· * ·) 1 > valuesSearched then none else
      let assigns := ranges.foldr (fun r acc => r.flatMap fun v => acc.map (v :: ·)) [[]]
      some ((assigns.map fun vs => at_ (ls.zip vs)).filter (· ≤ b)).eraseDups

/-- The comparisons the transfer makes: `atLeast e c` (is `lower e` at least `c`), `values e b` (`_values`). -/
structure Cmp (m : Type → Type) where
  atLeast : CExpr → Int → m Bool
  values : CExpr → Int → m (Option (List Int))

/-- At floors `fl`: each comparison with every free count at least its floor. `ev`: `values` takes an expression's
    eventual value where it holds from the floors on (as the eventual run does). -/
def floorCmp (ev : Bool) (fl : Floors) : Cmp Id where
  atLeast e c := pure (decide (c ≤ (lower e).valueWith fun i => fl i))
  values e b :=
    if !e.inClass then none
    else if ev && e.limit.minInt (b + 1) ≤ e.valueWith (fun i => fl i) then
      some (if e.limit.le b then match e.limit with | .fin n => [n] | .inf => [] else [])
    else valuesAt fl e b

/-- A recorded floor: the free leaves of a comparison and the floor its eventual answer holds from. -/
abbrev Threshold := List String × Nat

/-- For every large enough count (`EVENTUALLY`), recording each answer's floor above 1 (untrusted). -/
def eventualCmp : Cmp (StateM (List Threshold)) where
  atLeast e c := do
    let x := lower e
    let holds := x.limit.ge c
    if holds then
      let start := fromFloor x c
      if start > 1 then modify (· ++ [(x.leaves, start)])
    pure holds
  values e b := do
    if !e.inClass then return none
    let start := fromFloor e (e.limit.minInt (b + 1))
    if start > 1 then modify (· ++ [(e.leaves, start)])
    pure (some (if e.limit.le b then match e.limit with | .fin n => [n] | .inf => [] else []))

/-! ### Read sets -/

abbrev Parts := List (Rat × Rat)

/-- Sorted, duplicate-free: one list per set, so `==` is set equality. -/
def norm (l : List Int) : List Int := (l.mergeSort (· ≤ ·)).eraseDups

def normNat (l : List Nat) : List Nat := (l.mergeSort (· ≤ ·)).eraseDups

/-- `index_maps.Reads` without its blocks: `must` / `may` positions (none: every one, `must` but the `missing`),
    `some`, per feature dim its read parts (absent: all of it), and the certainty level: `every` (EVERY), each certain
    position read at every point of the box and, with `some`, every point read at some position; else (SOMEWHERE)
    each certain position read at some point and, with `some`, some entry read. -/
structure Flat where
  must : Option (List Int)
  may : Option (List Int)
  anyRead : Bool
  features : List (String × Parts) := []
  missing : List Nat := []
  every : Bool := true
  deriving Repr, BEq, Inhabited

/-- `index_maps.Reads`: its fields, and where readers pair different positions with different features the product
    reads (`blocks`) whose union it is. -/
structure Reads extends Flat where
  blocks : List Flat := []
  deriving Repr, BEq, Inhabited

def Flat.unread (r : Flat) : Bool := r.may == some [] || r.features.any (·.2.isEmpty)

def Flat.exact (r : Flat) : Bool := r.must == r.may && r.missing.isEmpty

def NONE : Flat := ⟨some [], some [], false, [], [], true⟩
def ALL : Flat := ⟨none, none, true, [], [], true⟩
def TOP : Flat := ⟨some [], none, false, [], [], true⟩
def SOME : Flat := ⟨some [], none, true, [], [], true⟩

def exactly : Option (List Int) → Flat
  | none => ALL
  | some [] => NONE
  | some ks => ⟨some (norm ks), some (norm ks), true, [], [], true⟩

def unionPos : Option (List Int) → Option (List Int) → Option (List Int)
  | some a, some b => some (norm (a ++ b))
  | _, _ => none

/-- `_merged`: sorted, overlapping or touching parts merged, empty ones dropped. -/
def merged (parts : Parts) : Parts :=
  let sorted := parts.mergeSort fun p q => p.1 < q.1 || (p.1 == q.1 && p.2 ≤ q.2)
  (sorted.foldl (fun out (lo, hi) => match out with
    | (a, b) :: rest => if lo ≤ b then (a, Max.max b hi) :: rest else if hi > lo then (lo, hi) :: out else out
    | [] => if hi > lo then [(lo, hi)] else []) []).reverse

/-- `dict(features)`: each dim once, at its first place, with its last parts. -/
def featDict (fs : List (String × Parts)) : List (String × Parts) :=
  (fs.map (·.1)).eraseDups.map fun d => (d, ((fs.reverse.find? (·.1 == d)).map (·.2)).getD [])

def featEq (a b : List (String × Parts)) : Bool :=
  let a := featDict a
  let b := featDict b
  a.length == b.length && a.all fun (d, p) => b.lookup d == some p

/-- `_features_joined`: a dim's parts joined where both read parts of it, else all. -/
def featuresJoined (a b : Flat) : List (String × Parts) :=
  let theirs := featDict b.features
  (featDict a.features).filterMap fun (d, p) => (theirs.lookup d).map fun q => (d, merged (p ++ q))

/-- A dim's read parts, all of it where not listed. -/
def partsOf (fs : List (String × Parts)) (d : String) : Parts := merged (((featDict fs).lookup d).getD [(0, 1)])

/-- The dims on which two reads' parts differ: their product's parts are the union of theirs (a box) only where at
    most one does. -/
def differing (a b : Flat) : Nat :=
  (((featDict a.features).map (·.1) ++ (featDict b.features).map (·.1)).eraseDups.filter fun d =>
    (a.features.any (·.1 == d)) != (b.features.any (·.1 == d)) || partsOf a.features d != partsOf b.features d).length

/-- Proven unread, or a listed feature excludes all points in [0, 1). The latter need not imply unread on untracked dims. -/
def Flat.void (r : Flat) : Bool :=
  r.unread || r.features.any fun (_, ps) => ps.all fun (lo, hi) => !(lo < hi && lo < 1 && 0 < hi)

/-- A dim listed twice (its parts would be read as both). -/
def Flat.repeats (r : Flat) : Bool := !decide (r.features.map (·.1)).Nodup

def Flat.certain (r : Flat) : Option (List Int) × List Nat × Bool := (r.must, r.missing, r.anyRead)

/-- `_product`: two product reads as one. -/
def product (a b : Flat) : Flat :=
  let features := featuresJoined a b
  let every := a.every && b.every
  match a.must, b.must with
  | some am, some bm => ⟨some (norm (am ++ bm)), unionPos a.may b.may, a.anyRead || b.anyRead, features, [], every⟩
  | none, none => ⟨none, unionPos a.may b.may, a.anyRead || b.anyRead, features,
      a.missing.filter (b.missing.contains), every⟩
  | none, some om => ⟨none, unionPos a.may b.may, a.anyRead || b.anyRead, features,
      a.missing.filter fun k => !om.contains (k : Int), every⟩
  | some om, none => ⟨none, unionPos a.may b.may, a.anyRead || b.anyRead, features,
      b.missing.filter fun k => !om.contains (k : Int), every⟩

/-- `_common`: two reads as one product certain only where both are; nothing certain where their parts differ on two
    dims (their union is no box). -/
def common (a b : Flat) : Flat :=
  let features := featuresJoined a b
  let every := a.every && b.every
  if differing a b > 1 then ⟨some [], unionPos a.may b.may, false, features, [], every⟩ else
  match a.must, b.must with
  | none, none => ⟨none, unionPos a.may b.may, a.anyRead && b.anyRead, features,
      normNat (a.missing ++ b.missing), every⟩
  | some am, some bm => ⟨some (am.filter bm.contains), unionPos a.may b.may, a.anyRead && b.anyRead, features, [],
      every⟩
  | none, some listed => ⟨some (listed.filter fun k => 0 ≤ k && !a.missing.contains k.toNat),
      unionPos a.may b.may, a.anyRead && b.anyRead, features, [], every⟩
  | some listed, none => ⟨some (listed.filter fun k => 0 ≤ k && !b.missing.contains k.toNat),
      unionPos a.may b.may, a.anyRead && b.anyRead, features, [], every⟩

/-- Merge `block` into `blocks` while one reads its features, or its certain positions with parts differing on one dim
    at most (`join`'s inner loop; Python merged on any certain positions, over-claiming where two dims differ). -/
def absorb : Nat → List Flat → Flat → List Flat
  | 0, blocks, block => blocks ++ [block]
  | fuel + 1, blocks, block =>
      match blocks.findIdx? fun x => featEq x.features block.features
          || (x.certain == block.certain && differing x block ≤ 1) with
      | some i => absorb fuel (blocks.eraseIdx i) (product blocks[i]! block)
      | none => blocks ++ [block]

def Reads.parts (r : Reads) : List Flat := if r.blocks.isEmpty then [r.toFlat] else r.blocks

def Reads.ofFlat (f : Flat) : Reads := { f with }

/-- `join`: two readers' reads of one tensor. -/
def join (a b : Reads) : Reads :=
  if a.unread then b else if b.unread then a else
  -- Outside the unread case, void prevents a uniform box witness but does not prove emptiness.
  if (a.parts ++ b.parts).any (fun f => f.repeats || (f.void && !f.unread)) then .ofFlat TOP else
  let blocks := (b.parts.filter (!·.void)).foldl (fun bs block => absorb (bs.length + 1) bs block)
    (a.parts.filter (!·.void))
  match blocks with
  | [] => .ofFlat NONE
  | [x] => .ofFlat x
  | x :: xs =>
      if blocks.length > maxBlocks then .ofFlat (xs.foldl common x)
      else { xs.foldl product x with blocks := blocks }

/-! ### The per-op transfer -/

/-- A tensor's position axis extent (`index_maps.extents`): none on it, not derived, or a count expression. -/
inductive Span where
  | free
  | none
  | expr (e : CExpr)
  deriving Repr, Inhabited

def Span.beq : Span → Span → Bool
  | .free, .free | .none, .none => true
  | .expr a, .expr b => a.beq b
  | _, _ => false

instance : BEq Span := ⟨Span.beq⟩

/-- A span's extent where it reads no free count. -/
def Span.exact : Span → Option Int | .expr e => if e.free then .none else e.exact | _ => .none

def Span.one (s : Span) : Bool := s.exact == some 1

/-- What `_at_least` reads of a span: its expression, 0 where it has none. -/
def Span.bound : Span → CExpr | .expr e => e | _ => .const 0

/-- A slice bound: absent, a literal integer, or anything else. -/
inductive Bound where
  | none
  | lit (n : Int)
  | other
  deriving Repr, Inhabited, BEq

def Bound.lit? : Bound → Option (Option Int) | .none => some .none | .lit n => some (some n) | .other => .none

/-- `index_maps`'s position relations: how an output position reads the input's. -/
inductive Rel where
  | identity | pfx | across | all | permute | gather | regroup | top | reduce | block
  | pick (k : Int)
  | slice (start stop step : Bound)
  | part (i : Nat)
  | table (supports : List (List Int))
  | window (covers : Bool)
  deriving Repr, Inhabited, BEq

/-- A feature relation `(kind, output dim, input dim, lo, hi)`: kind "place", "take", "prefix" or "rotate". -/
structure Feature where
  kind : String
  outDim : String
  inDim : String
  lo : Rat
  hi : Rat
  deriving Repr, Inhabited, BEq

/-- A row-major regroup of feature dims: `joint` holds cells of `major`, each the whole of `minor`. `split`: the
    input names `joint` and the output `major` and `minor`; else the reverse (a merge). The cell count is `cells` at
    every shape, or (`scaled`) a positive multiple of it (a major extent that grows with width). -/
structure Regroup where
  joint : String
  major : String
  minor : String
  cells : Nat
  split : Bool
  scaled : Bool := false
  deriving Repr, Inhabited, BEq

/-- `index_maps.Map`; `whole`: the input dims each output entry reads in full (a contraction over them). An input
    dim neither related by a feature or a regroup, passed (`passes`) nor whole is read at some coordinate, which is
    not known. `moves`: an output entry reads one related position, which depends on its other coordinates (a fold or
    unfold between positions and features). With `covers`, each input point has an output point where every shown
    entry reads it. -/
structure Map where
  rel : Rel
  features : List Feature := []
  passes : Bool := false
  detached : Bool := false
  lag : Nat := 0
  unsure : Bool := false
  whole : List String := []
  moves : Bool := false
  covers : Bool := false
  regroups : List Regroup := []
  deriving Repr, Inhabited, BEq

/-- One input of an op as the transfer reads it: its map, span, `_floors` bound (none: no positions) and dims. -/
structure Input where
  map : Map
  span : Span
  floor : Option CExpr
  dims : List String
  deriving Repr, Inhabited

def run (missing : List Nat) (q : Nat) : Nat :=
  ((List.range (missing.length + 1)).find? fun n => !missing.contains (q + n)).getD 0

/-- `_before`: the positions a causal read of `may` reaches. -/
def before : Option (List Int) → Option (List Int)
  | none => none
  | some [] => some []
  | some ks =>
      let top := ks.foldl Max.max 0
      if ks.any (· < 0) || top ≥ maxListed then none else some ((List.range (top.toNat + 1)).map fun (j : Nat) => (j : Int))

/-- Python's `range(start, stop, step)` with a positive step. -/
structure PyRange where
  start : Int
  stop : Int
  step : Int

def PyRange.len (r : PyRange) : Nat := (Max.max 0 ((r.stop - r.start + r.step - 1) / r.step)).toNat

def PyRange.get (r : PyRange) (i : Nat) : Int := r.start + i * r.step

def PyRange.toList (r : PyRange) : List Int := (List.range r.len).map r.get

/-- `graph.selected_positions` of a slice. -/
def selected (start stop step : Bound) : Option PyRange := do
  let a ← start.lit?
  let b ← stop.lit?
  let c ← step.lit?
  let s := c.getD 1
  match b with
  | some b => if s > 0 && a.all (0 ≤ ·) && 0 ≤ b then return ⟨a.getD 0, b, s⟩ else
      if s == 1 && a.any (· < 0) && b < 0 then return ⟨a.getD 0, b, 1⟩ else failure
  | .none => if s == 1 && a.any (· < 0) then return ⟨a.getD 0, 0, 1⟩ else failure

section
variable {m : Type → Type} [Monad m] (C : Cmp m)

/-- `_exists`: a listed position exists at every shape (the nearest does). -/
def exists_ (must : List Int) (extent : Span) : m Bool :=
  match must.map (fun k => if 0 ≤ k then k + 1 else -k) with
  | [] => pure false
  | d :: ds => C.atLeast extent.bound (ds.foldl Min.min d)

/-- `_caused`: a causal read of `found`. -/
def caused (found : Flat) (extent : Span) : m Flat := do
  if found.must.isSome || found.missing.isEmpty then
    return ⟨found.must, before found.may, found.anyRead, [], [], true⟩
  let missing ← found.missing.filterM fun q => do
    return !(← C.atLeast extent.bound (q + run found.missing q + 1 : Nat))
  return ⟨none, before found.may, found.anyRead, [], missing, true⟩

/-- `_tabled`: the input positions a fixed table's output rows read. -/
def tabled (supports : List (List Int)) (out : Flat) : Flat :=
  let n : Int := supports.length
  let columns (rows : List Int) : List Int :=
    norm (rows.flatMap fun k =>
      if -n ≤ k && k < n then (supports.getD (k % n).toNat []).filter (0 ≤ ·) else [])
  let every := (List.range supports.length).map fun (j : Nat) => (j : Int)
  let must := match out.must with
    | none => columns (every.filter fun k => !out.missing.contains k.toNat)
    | some ks => columns ks
  let may := columns (out.may.getD every)
  if may.isEmpty then NONE else ⟨some must, some may, out.anyRead && !must.isEmpty, [], [], true⟩

/-- `_sliced`: the input positions a slice of the position axis reads. -/
def sliced (start stop step : Bound) (out : Flat) (extent : Span) : m Flat := do
  if (start == .none || start == .lit 0) && stop == .none && step == .none then return out
  match start, stop, step with
  | .lit k, .none, .none | .lit k, .none, .lit 1 =>
    if 0 < k && k ≤ maxListed then
      let moved (ks : List Int) := norm (ks.map fun q => if 0 ≤ q then q + k else q)
      match out.must with
      | some must =>
          let kept ← must.filterM fun q => if 0 ≤ q then pure true else C.atLeast extent.bound (k - q)
          return ⟨some (moved kept), out.may.map moved, out.anyRead, out.features, [], true⟩
      | none =>
          let shifted := out.missing.map fun q => q + k.toNat
          match extent.exact with
          | some ex =>
              if ex ≤ k then return NONE
              if ex ≤ maxListed then
                let kept := (List.range (ex - k).toNat).map fun (j : Nat) => (j : Int) + k
                let certain := kept.filter fun q => !shifted.contains q.toNat
                return ⟨some certain, some kept, out.anyRead && !certain.isEmpty, out.features, [], true⟩
              return { out with may := out.may.map moved, missing := normNat ((List.range k.toNat) ++ shifted) }
          | none => return { out with may := out.may.map moved, missing := normNat ((List.range k.toNat) ++ shifted) }
    else picks
  | _, _, _ => picks
where
  picks : m Flat := do
    match selected start stop step with
    | none => return if out.anyRead then SOME else TOP
    | some picked =>
      if !out.exact then return if out.anyRead then SOME else TOP
      match out.must with
      | none =>
          match extent.exact with
          | some ex =>
              let n := Min.min ex.toNat picked.len
              let kept := if picked.start ≥ 0 then (List.range n).map picked.get
                else if ex == 0 then [] else (List.range n).map fun j => picked.get (picked.len - n + j)
              return exactly (some (kept.filter fun p => -ex ≤ p && p < ex))
          | none =>
              let some_ ← exists_ C (if picked.len == 0 then [] else [picked.get 0, picked.get (picked.len - 1)])
                extent
              if picked.len > maxListed.toNat then return if some_ then SOME else TOP
              return ⟨some (norm picked.toList), some (norm picked.toList), some_, [], [], true⟩
      | some must =>
          if must.any (· < 0) || (picked.len > 0 && picked.start < 0) then
            return if out.anyRead then SOME else TOP
          let found := norm (must.filterMap fun (q : Int) => if q < (picked.len : Int) then some (picked.get q.toNat) else none)
          return ⟨some found, some found, out.anyRead && !found.isEmpty, [], [], true⟩

/-- `_lagged`: `read` without its positions before `lag`. -/
def lagged (read : Flat) (lag : Nat) (extent : Span) : m Flat := do
  if lag == 0 || read.unread then return read
  match read.must with
  | none => return { read with missing := normNat (read.missing ++ List.range lag) }
  | some must =>
    let kept ← must.filterM fun q => if 0 ≤ q then pure ((lag : Int) ≤ q) else C.atLeast extent.bound (lag - q)
    let may := read.may.map (·.filter fun q => q < 0 || (lag : Int) ≤ q)
    if may == some [] then return NONE
    let keep := read.anyRead && read.may.isSome && (read.may.getD []).all ((lag : Int) ≤ ·)
    let some_ ← if keep then pure true else exists_ C kept extent
    return ⟨some kept, may, some_, [], [], true⟩

/-- `_place`: (part, index there, certainly exists) where a positions concat's anchored index `k` falls. -/
def place (k : Int) (parts : List Span) : m (Option (Nat × Int × Bool)) := do
  let side := if 0 ≤ k then List.range parts.length else (List.range parts.length).reverse
  let rec go : List Nat → Int → m (Option (Nat × Int × Bool))
    | [], _ => pure none
    | j :: js, local_ => do
        let atLeast ← C.atLeast (parts.getD j .none).bound (local_ + 1)
        let inside := atLeast || ((parts.getD j .none).exact.any (local_ < ·))
        if inside || js.isEmpty then
          return some (j, if 0 ≤ k then local_ else -local_ - 1, inside)
        match (parts.getD j .none).exact with
        | none => return none
        | some ex => go js (local_ - ex)
  go side (if 0 ≤ k then k else -k - 1)

/-- `_part_whole`: part `i` of a positions concat read at every position but `missing`. -/
def partWhole (i : Nat) (missing : List Nat) (parts : List Span) : m Flat := do
  if missing.isEmpty then return ALL
  let before := parts.take i
  let exprs := before.filterMap fun | .expr e => some e | _ => none
  let offsets ← if exprs.length == before.length then
      C.values (.add (.const 0 :: exprs)) ((missing.foldl Max.max 0 : Nat) : Int) else pure none
  match offsets with
  | none => return TOP
  | some os => return ⟨none, none, true, [], normNat (missing.flatMap fun (k : Nat) =>
      os.filterMap fun o => if o ≤ (k : Int) then some ((k : Int) - o).toNat else none), true⟩

/-- `_part`: part `i`'s positions of a positions concat read for the output's `out`. -/
def part (i : Nat) (out : Flat) (parts : List Span) : m Flat := do
  match out.must with
  | none => partWhole C i out.missing parts
  | some must =>
    if !out.exact then return TOP
    let rec go : List Int → List Int → Bool → m Flat
      | [], found, some_ =>
          pure (if found.isEmpty then NONE else ⟨some (norm found), some (norm found), some_, [], [], true⟩)
      | k :: ks, found, some_ => do
          match ← place C k parts with
          | none => return TOP
          | some (j, q, inside) => if j == i then go ks (q :: found) (some_ || inside) else go ks found some_
    go must [] false

/-- `_positions`: the input positions `m` reads for the output's `out`. -/
def positions (mp : Map) (out : Flat) (extent outExtent : Span) (parts : List Span) (alone : Bool) : m Flat := do
  if out.unread || mp.detached then return NONE
  match mp.rel with
  | .top => return TOP
  | .all => return if !out.anyRead then TOP else if out.must.isNone then { ALL with missing := out.missing } else SOME
  | .across | .reduce => return if out.anyRead then { ALL with missing := out.missing } else TOP
  | rel =>
    let causal := rel == .identity || rel == .pfx
    if extent == .free || causal && extent.one && !outExtent.one then return if out.anyRead then ALL else TOP
    if causal then
      let matches_ ← if alone then pure true else if extent == .none then pure false
        else if extent == outExtent then pure true else C.atLeast extent.bound 2
      let found : Flat :=
        if matches_ then out else
        let one : List Int := match out.may with
          | none => [] | some ks => if ks.contains 0 || ks.contains (-1) then [] else [0]
        let may := unionPos out.may (some one)
        if out.anyRead then ⟨out.must.map (·.filter fun q => q == 0 || q == -1), may, true, [], out.missing, true⟩
        else ⟨some [], may, false, [], [], true⟩
      if rel == .identity then return found
      return (← caused C found extent)
    let covers := match rel with | .permute | .regroup | .window true => true | _ => false
    if out.must.isNone && out.missing.isEmpty && covers then return ALL
    match rel with
    | .permute | .regroup | .gather | .window _ | .block => return if out.anyRead then SOME else TOP
    | .table supports => return tabled supports out
    | .pick k => return if out.anyRead then exactly (some [k]) else ⟨some [], some [k], false, [], [], true⟩
    | .slice a b c => sliced C a b c out extent
    | .part i => part C i out parts
    | _ => return TOP

/-- `_partner`: the parts half a dim away from `part`. -/
def partner (part : Rat × Rat) : Parts :=
  let (a, b) := part
  [(a, Min.min b (1/2)), (Max.max a (1/2), b)].filterMap fun (lo, hi) =>
    if hi > lo then some (if hi ≤ 1/2 then (lo + 1/2, hi + 1/2) else (lo - 1/2, hi - 1/2)) else none

/-- `_features`: the input's feature parts `mp` reads for the output's `out`. -/
def features (mp : Map) (out : Flat) (xDims yDims : List String) : List (String × Parts) :=
  let outParts (d : String) : Parts := merged ((((featDict out.features).lookup d).getD [(0, 1)]).map fun (a, b) =>
    (Max.max a 0, Min.min b 1))
  let found := mp.features.filterMap fun f =>
    let parts := outParts f.outDim
    if xDims.count f.inDim != 1 || yDims.count f.outDim != 1 then none else
    some (f.inDim, match f.kind with
      | "place" => merged (parts.filterMap fun (a, b) =>
          if Min.min b f.hi > Max.max a f.lo then
            some ((Max.max a f.lo - f.lo) / (f.hi - f.lo), (Min.min b f.hi - f.lo) / (f.hi - f.lo))
          else none)
      | "prefix" => merged (parts.map fun (_, b) => (0, b))
      | "rotate" =>
          let rotated := match out.may with | none => true | some ks => ks.any (· != 0)
          merged (parts ++ if rotated then parts.flatMap partner else [])
      | _ => merged (parts.map fun (a, b) => (f.lo + a * (f.hi - f.lo), f.lo + b * (f.hi - f.lo))))
  let related := mp.features.map (·.inDim)
  let shared := out.features.filter fun (d, _) =>
    mp.passes && xDims.count d == 1 && yDims.count d == 1 && !related.contains d
  found ++ shared

/-- The feature relations a map applies: those naming each of their dims once. -/
def Map.active (mp : Map) (xDims yDims : List String) : List Feature :=
  mp.features.filter fun f => xDims.count f.inDim == 1 && yDims.count f.outDim == 1

def floorQ (q : Rat) : Int := Int.fdiv q.num q.den

def ceilQ (q : Rat) : Int := -Int.fdiv (-q.num) q.den

/-- The cells (of `n` in [0, 1)) the parts meet, end to end. -/
def cover (n : Rat) (ps : Parts) : Parts :=
  merged (ps.map fun (lo, hi) => ((floorQ (n * lo) : Rat) / n, (ceilQ (n * hi) : Rat) / n))

def Regroup.inputs (g : Regroup) : List String := if g.split then [g.joint] else [g.major, g.minor]

def Regroup.outputs (g : Regroup) : List String := if g.split then [g.major, g.minor] else [g.joint]

/-- Each of its dims named once on its side, none on the other. -/
def Regroup.fits (g : Regroup) (xDims yDims : List String) : Bool :=
  let (ins, outs) := if g.split then ([g.joint], [g.major, g.minor]) else ([g.major, g.minor], [g.joint])
  g.cells > 0 && g.major != g.minor && ins.all (fun d => xDims.count d == 1 && yDims.count d == 0) &&
    outs.all fun d => yDims.count d == 1 && xDims.count d == 0

/-- The regroups a map applies: fitting, on input dims no feature relates and no other regroup names, and onto output
    dims no feature or other regroup constrains (else the read points are no product of independent cells). -/
def Map.regrouped (mp : Map) (xDims yDims : List String) : List Regroup :=
  let named := mp.regroups.flatMap (·.inputs)
  let made := mp.regroups.flatMap (·.outputs)
  mp.regroups.filter fun g => g.fits xDims yDims &&
    g.inputs.all (fun d => !mp.features.any (·.inDim == d) && named.count d == 1) &&
    g.outputs.all fun d => !mp.features.any (·.outDim == d) && made.count d == 1

/-- `g`'s input parts for the output's `out`, and whether they are exact (every point of them read through a point of
    `out`'s box): a split reads the cells its major parts meet, each at its minor parts (listed where at most
    `maxListed` cells); a merge reads the major parts of a merged read on cell ends, or one cell's minor parts. -/
def Regroup.pull (g : Regroup) (out : Flat) : List (String × Parts) × Bool :=
  let n : Rat := g.cells
  let parts (d : String) : Parts := merged ((partsOf out.features d).map fun (a, b) => (Max.max a 0, Min.min b 1))
  if g.split then
    let pa := cover n (parts g.major)
    let pb := parts g.minor
    if pb == [(0, 1)] then ([(g.joint, pa)], true) else
    let ks := pa.flatMap fun (lo, hi) =>
      (List.range (ceilQ (n * hi) - floorQ (n * lo)).toNat).map fun (j : Nat) => floorQ (n * lo) + j
    if ks.length > maxListed.toNat then ([(g.joint, pa)], false) else
    ([(g.joint, merged (ks.flatMap fun k => pb.map fun (lo, hi) => (((k : Rat) + lo) / n, ((k : Rat) + hi) / n)))],
      true)
  else
    let pm := parts g.joint
    if pm.all fun (lo, hi) => (floorQ (n * lo) : Rat) == n * lo && (ceilQ (n * hi) : Rat) == n * hi then
      ([(g.major, pm)], true)
    else
      let k := floorQ (n * ((pm.head?.map (·.1)).getD 0))
      if pm.all fun (lo, hi) => floorQ (n * lo) == k && n * hi ≤ (k : Rat) + 1 then
        ([(g.major, [((k : Rat) / n, ((k : Rat) + 1) / n)]),
          (g.minor, merged (pm.map fun (lo, hi) => (n * lo - k, n * hi - k)))], true)
      else ([(g.major, cover n pm)], false)

/-- A scaled regroup's pull (its cell count any positive multiple `c` of `cells`): parts on ends of `1 / cells` are on
    ends of `1 / c` at every `c`, so a split of such major parts with the minor whole, or a merge of such joint parts,
    is exact; anything else reads the covering `1 / cells` cells (with the minor whole) and is inexact. -/
def Regroup.pullScaled (g : Regroup) (out : Flat) : List (String × Parts) × Bool :=
  let n : Rat := g.cells
  let parts (d : String) : Parts := merged ((partsOf out.features d).map fun (a, b) => (Max.max a 0, Min.min b 1))
  let onEnds (ps : Parts) : Bool :=
    ps.all fun (lo, hi) => (floorQ (n * lo) : Rat) == n * lo && (ceilQ (n * hi) : Rat) == n * hi
  if g.split then ([(g.joint, cover n (parts g.major))], parts g.minor == [(0, 1)] && onEnds (parts g.major))
  else if onEnds (parts g.joint) then ([(g.major, parts g.joint)], true)
  else ([(g.major, cover n (parts g.joint))], false)

/-- `g`'s input parts and exactness: `pullScaled` for a scaled regroup, else `pull`. -/
def Regroup.read (g : Regroup) (out : Flat) : List (String × Parts) × Bool :=
  if g.scaled then g.pullScaled out else g.pull out

/-- Input dim `d` is placed: named once and related by an applied feature or regroup, passed at its own coordinate,
    or whole. -/
def Map.placed (mp : Map) (xDims yDims : List String) (d : String) : Bool :=
  xDims.count d == 1 && ((mp.active xDims yDims).any (·.inDim == d) || mp.whole.contains d ||
    (mp.regrouped xDims yDims).any (·.inputs.contains d) ||
    (mp.passes && yDims.count d == 1 && !mp.features.any (·.inDim == d)))

/-- Every input dim whole, none related, regrouped or passed: any one output entry reads every point of the input. -/
def Map.dense (mp : Map) (xDims yDims : List String) : Bool :=
  xDims.all fun d => xDims.count d == 1 && mp.whole.contains d && !mp.features.any (·.inDim == d) &&
    !(mp.regrouped xDims yDims).any (·.inputs.contains d) && !(mp.passes && yDims.count d == 1)

/-- A place the read is not located in: a feature placing the input at part of an output dim, not applied, or applied
    to a SOMEWHERE read whose parts of that dim reach outside it (the read entry may be another input's). -/
def Map.unlocated (mp : Map) (out : Flat) (xDims yDims : List String) : Bool :=
  mp.features.any fun f => f.kind == "place" && !(f.lo == 0 && f.hi == 1) &&
    (!(xDims.count f.inDim == 1 && yDims.count f.outDim == 1) || !out.every &&
      !((partsOf out.features f.outDim).all fun (a, b) => f.lo ≤ Max.max a 0 && Min.min b 1 ≤ f.hi))

/-- EVERY at all positions over the whole feature box. This need not assert that a position exists. -/
def Flat.full (r : Flat) : Bool :=
  r.every && r.must.isNone && r.missing.isEmpty && r.features.all fun dp => merged dp.2 == [(0, 1)]

/-- A covering move pulls a full output back to the full input, keeping the proven existence flag.
    Other moves lose EVERY. For stationary maps EVERY needs density or an EVERY output, each input dim
    placed and each regroup exact. Empty parts and unlocated reads clear the lower claims. -/
def leveled (mp : Map) (out read : Flat) (xDims yDims : List String) : Flat :=
  if read.unread then read else
  if mp.moves && mp.covers && out.full then { ALL with anyRead := read.anyRead } else
  let read := { read with
    features := features mp out xDims yDims ++ (mp.regrouped xDims yDims).flatMap fun (g : Regroup) => (g.read out).1 }
  if read.unread || mp.unlocated out xDims yDims then { read with must := some [], anyRead := false, missing := [] }
  else { read with every := !mp.moves && (mp.dense xDims yDims || out.every && xDims.all (mp.placed xDims yDims) &&
    (mp.regrouped xDims yDims).all fun (g : Regroup) => (g.read out).2) }

/-- `_proven`: `read` claiming some position only where one is proven (a position-free tensor's one position). -/
def proven (read : Flat) (least : Option CExpr) : m Flat := do
  match read.must, read.anyRead with
  | none, true =>
      return if ← C.atLeast (least.getD (.const 1)) (run read.missing 0 + 1 : Nat) then read
        else { read with anyRead := false }
  | _, _ => return read

/-- One flat output read pulled through every input (`_pulled` without blocks). -/
def pullFlat (ins : List Input) (outSpan : Span) (yDims : List String) (out : Flat) : m (List Flat) := do
  if out.repeats then return ins.map fun _ => TOP
  if out.void then return ins.map fun _ => NONE
  let positioned := (ins.filter (·.span != .free)).length
  let parts := ins.map (·.span)
  ins.mapM fun x => do
    let mp := x.map
    let mut reads ← lagged C (← positions C mp out x.span outSpan parts (positioned == 1)) mp.lag x.span
    if mp.unsure && !reads.unread then reads := ⟨some [], reads.may, false, [], [], true⟩
    let rotated := match out.may with | none => true | some ks => ks.any (· != 0)
    if !reads.unread && mp.features.any (·.kind == "rotate") && rotated then
      let l ← lagged C reads 1 x.span
      reads := { reads with must := l.must, anyRead := l.anyRead, missing := l.missing }
    reads ← proven C reads x.floor
    -- an output dim both mapped by a feature and passed coordinate-wise: no product box holds the read
    let crossed := mp.passes && (mp.active x.dims yDims).any fun f =>
      x.dims.count f.outDim == 1 && yDims.count f.outDim == 1 && !mp.features.any (·.inDim == f.outDim)
    if crossed && !reads.unread then reads := { reads with must := some [], anyRead := false, missing := [] }
    -- a moved read is at some related position: none certain, and none at all where the lag may exclude it
    if mp.moves && !reads.unread then
      reads := { reads with must := some [], missing := [], anyRead := reads.anyRead && mp.lag == 0 }
    return leveled mp out reads x.dims yDims

/-- `_pulled`: per input what the op reads of it for the output's `out`, each product block pulled on its own. -/
def pull (ins : List Input) (outSpan : Span) (yDims : List String) (out : Reads) : m (List Reads) := do
  if out.blocks.isEmpty then return (← pullFlat C ins outSpan yDims out.toFlat).map .ofFlat
  let per ← out.blocks.mapM (pullFlat C ins outSpan yDims)
  return (List.range ins.length).map fun i =>
    match per.map (·.getD i NONE) with
    | [] => .ofFlat NONE
    | r :: rs => rs.foldl (fun acc f => join acc (.ofFlat f)) (.ofFlat r)

end

/-- The transfer at floors `fl` (proved sound with every free count at least its floor). -/
def pullAt (ev : Bool) (fl : Floors) (ins : List Input) (outSpan : Span) (yDims : List String) (out : Reads) :
    List Reads :=
  Id.run (pull (floorCmp ev fl) ins outSpan yDims out)

/-- The floors recorded thresholds propose: each leaf's largest threshold naming it, 1 elsewhere. -/
def floorsOf (ts : List Threshold) : Floors :=
  fun i => ts.foldl (fun m t => if t.1.contains i then Nat.max m t.2 else m) 1

/-- The transfer for every large enough count: the thresholds the eventual answers hold from (untrusted, recorded by
    `eventualCmp`), and the transfer run at the floors they propose. -/
def pullEventually (ins : List Input) (outSpan : Span) (yDims : List String) (out : Reads) :
    List Reads × List Threshold :=
  let thresholds := ((pull eventualCmp ins outSpan yDims out).run []).2
  (pullAt true (floorsOf thresholds) ins outSpan yDims out, thresholds)

/-- `_proven` of a loss input's seed, at floors `fl`. -/
def seedAt (fl : Floors) (least : Option CExpr) : Flat := Id.run (proven (floorCmp false fl) ALL least)

def seedEventually (least : Option CExpr) : Flat × List Threshold :=
  let thresholds := ((proven eventualCmp ALL least).run []).2
  (seedAt (floorsOf thresholds) least, thresholds)

/-- Whether `e` is at least `c` with every free count at least `F` (`_broadcast`'s comparisons). -/
def atLeastAt (F : Nat) (e : CExpr) (c : Int) : Bool := Id.run ((floorCmp false fun _ => F).atLeast e c)

/-- On a row at or past the lag, a query-count leaf is at least lag + 1. This also covers a key
    extent of queries // ratio, which can be zero on a shorter sequence. -/
def rowFloors (queries : Span) (lag : Nat) : Floors :=
  match queries with
  | .expr (.leaf i) => fun j => if i = j then lag + 1 else 1
  | _ => fun _ => 1

/-- A proved upper bound, including a slice with a fixed stop. -/
def short (e : CExpr) (need : Nat) : Bool :=
  e.inClass && e.limit.le ((need : Int) - 1)

/-- Earlier blocks or an own-position window. The caps are the key, top-k and window counts
    in groups (a missing cap is the key count). Returns the first row with c visible members,
    or no placement. The second answer rules out such a row altogether. -/
def maskLag (queries : Span) (keys count width : CExpr) (ratio : Option Int) (b c : Nat) :
    Option Nat × Bool :=
  let need := (c - 1) / b + 1
  let lag := match ratio with
    | some r => need * r.toNat
    | none => need - 1
  let enough := fun e => (floorCmp false (rowFloors queries lag)).atLeast e need
  if b > 0 && c > 0 && ratio.all (0 < ·) then
    (if enough keys && enough count && enough width then some lag else none,
     short keys need || short count need || short width need ||
       match queries with
       | .expr e => short e (lag + 1)
       | _ => false)
  else (none, false)

/-- Whether every point of `p`'s parts lies in `c`'s, dim by dim. -/
def within (p c : Flat) : Bool :=
  ((featDict p.features).map (·.1) ++ (featDict c.features).map (·.1)).eraseDups.all fun d =>
    (partsOf p.features d).all fun (lo, hi) => (partsOf c.features d).any fun (a, b) => a ≤ lo && hi ≤ b

/-- `index_maps.reads`'s record of a tensor: what is possible from the run at every length (`p`), what is certain from
    a non-unread eventual run (`c`) with distinct feature keys whose parts hold `p`'s (both unblocked); else `p`. -/
def combine (p c : Reads) : Reads :=
  if p.blocks.isEmpty && c.blocks.isEmpty && !c.unread &&
      decide (c.features.map (·.1)).Nodup && within p.toFlat c.toFlat then
    .ofFlat ⟨c.must, p.may, c.anyRead, p.features, c.missing, c.every⟩
  else p

end TensorEngine.Core.Reads
