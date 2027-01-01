/- The model of the verified core's read analysis (`Core/Reads.lean`, `tensor_engine/index_maps.py`'s transfer) and what a
   record says of it. Soundness: `Proofs/Core/ReadsLevels.lean`.

   A shape gives each free count a value (`Shape.ρ`) and each count expression the extent it stands for (`Shape.E`),
   agreeing with `ρ` wherever the expression has a value; a tensor's extent is its span's (`Shape.Has`; a position-free
   tensor has one position). An `Entry` is a position and a point of each dim's fraction [0, 1); keys and other untracked
   axes are not modelled. `Rel.Pos` is the family of position relations a map's `rel` allows, `Map.Feat` its feature
   links, `Map.Regrouped` its row-major regroups of feature dims, `Extents` what Python tells the transfer (spans,
   floors, well-formed maps). The meaning of a record is `View` / `Flat.Holds` / `Reads.Holds`; what a declared map
   says of an op's actual support is `Declared`, a masked read's visibility `Shows` (`ReadsLevels.lean` states the
   theorems). Not covered: the graph walk, `extents`, `_floors` and the primitives' `index_map`s (their results enter
   as `Extents` / `Declared`), and the text protocol. -/
import Mathlib.Algebra.Order.Ring.Nat
import Mathlib.Algebra.Ring.Int.Defs
import Mathlib.Data.Nat.SuccPred
import TensorEngine.Core.Reads

namespace TensorEngine.Core.Reads

set_option linter.dupNamespace false

/-! ### Counts -/

/-- `count_value` where every part has a value: a part reading no free leaf has its fixed value (`exact`); none at
    an `other` kind or a max / min (lower bounds, never extents) that reads one. -/
def CExpr.eval (ρ : String → Int) (e : CExpr) : Option Int :=
  if !e.free then e.exact else
  match e with
  | .leaf i => some (ρ i)
  | .add as => (as.mapM (CExpr.eval ρ)).map List.sum
  | .mul as => (as.mapM (CExpr.eval ρ)).map (·.foldl (· * ·) 1)
  | .floordiv a b => match a.eval ρ, b.eval ρ with
      | some x, some y => some (Int.fdiv x y) | _, _ => none
  | .slice s a b c => (s.eval ρ).map (sliceLen · a b c)
  | _ => none

/-- A shape: each free count's value, and the extent each count expression stands for, which is its value wherever
    it has one (an expression without one still stands for one extent: equal expressions, equal extents). -/
structure Shape where
  ρ : String → Int
  E : CExpr → Int
  agrees : ∀ e v, e.eval ρ = some v → E e = v

/-- A tensor of span `s` has extent `n`: a position-free tensor one position. -/
def Shape.Has (sh : Shape) : Span → Nat → Prop
  | .free, n => n = 1
  | .none, _ => True
  | .expr e, n => (n : Int) = sh.E e

/-- Every free count at least its floor. -/
def AtLeast (fl : Floors) (ρ : String → Int) : Prop := ∀ i, (fl i : Int) ≤ ρ i

/-! ### Read sets -/

abbrev Entry := Nat × (String → Rat)

/-- The position anchored index `k` names at extent `n` (k < 0 from the end; none past the extent). -/
def anchor (n : Nat) (k : Int) : Option Nat :=
  if 0 ≤ k then (if k < n then some k.toNat else none)
  else (if 0 ≤ (n : Int) + k then some ((n : Int) + k).toNat else none)

def inParts (parts : Parts) (v : Rat) : Prop := ∃ p ∈ parts, p.1 ≤ v ∧ v < p.2

def Flat.Possible (r : Flat) (n q : Nat) : Prop := q < n ∧ ∀ ks, r.may = some ks → ∃ k ∈ ks, anchor n k = some q

def Flat.Certain (r : Flat) (n q : Nat) : Prop :=
  q < n ∧ match r.must with
    | none => q ∉ r.missing
    | some ks => ∃ k ∈ ks, anchor n k = some q

/-- A point of the dims `dims` and the listed ones (each a fraction in [0, 1)) in every listed part. -/
def Flat.InBox (r : Flat) (dims : List String) (y : String → Rat) : Prop :=
  (∀ d ∈ dims, 0 ≤ y d ∧ y d < 1) ∧ ∀ dp ∈ r.features, inParts dp.2 (y dp.1) ∧ 0 ≤ y dp.1 ∧ y dp.1 < 1

/-! ### What a map says of the dependence -/

/-- Every output position reads input position 0 (a broadcast one, or a position-free tensor's). -/
def Broadcast (nIn nOut : Nat) (R : Nat → Nat → Prop) : Prop := nIn = 1 ∧ ∀ p < nOut, ∀ q, R p q ↔ q = 0

/-- Each output position reads exactly one input position. -/
def Functional (nOut : Nat) (R : Nat → Nat → Prop) : Prop := ∀ p < nOut, ∃ q, R p q ∧ ∀ q', R p q' → q' = q

/-- Every input position is read by some output position. -/
def Onto (nIn nOut : Nat) (R : Nat → Nat → Prop) : Prop := ∀ q < nIn, ∃ p < nOut, R p q

/-- The family of position relations `R` (output position, input position) each relation allows, for an input of
    extent `nIn` among inputs of extents `ns`, an output of extent `nOut`. `all` (a query reading every key) assumes
    a key exists; `pick` assumes its index exists (an index
    past the extent raises); `part` takes the output as the parts' concat (an op with a position-free input among its
    parts satisfies no `part` family). -/
def Rel.Pos (rel : Rel) (ns : List Nat) (nIn nOut : Nat) (R : Nat → Nat → Prop) : Prop :=
  match rel with
  | .identity => (nIn = nOut ∧ ∀ p < nOut, ∀ q, R p q ↔ q = p) ∨ Broadcast nIn nOut R
  | .pfx => (nIn = nOut ∧ ∀ p < nOut, ∀ q, R p q ↔ q ≤ p) ∨ Broadcast nIn nOut R
  | .across | .reduce => ∀ p < nOut, ∀ q < nIn, R p q
  | .all => 0 < nIn ∧ ∀ p < nOut, ∀ q < nIn, R p q
  | .permute => nIn = nOut ∧ Functional nOut R ∧ Onto nIn nOut R
  | .regroup => Functional nOut R ∧ Onto nIn nOut R
  | .gather => Functional nOut R
  | .window covers => (∀ p < nOut, ∃ q, R p q) ∧ (covers → Onto nIn nOut R)
  | .block => ∀ p < nOut, ∃ q, R p q
  | .table supports => nOut = supports.length ∧ ∀ p < nOut, ∀ q, R p q ↔ (q : Int) ∈ supports.getD p []
  | .pick k => nOut = 1 ∧ ∃ q₀, anchor nIn k = some q₀ ∧ ∀ q, R 0 q ↔ q = q₀
  | .slice a b c =>
      match a.lit?, b.lit?, c.lit? with
      | some a, some b, some c =>
          (nOut : Int) = sliceLen nIn a b c ∧
            ∀ p < nOut, ∀ q, R p q ↔ (q : Int) = (indices nIn a b c).1 + p * (indices nIn a b c).2.2
      | _, _, _ => Functional nOut R
  | .part i => (ns[i]? = some nIn) ∧ nOut = ns.sum ∧
      ∀ p < nOut, ∀ q, R p q ↔ q < nIn ∧ p = ((ns.take i).sum + q)
  | .top => True

/-- The partner point half a dim away (RoPE's pairs). -/
def partnerPt (v : Rat) : Rat := if v < 1/2 then v + 1/2 else v - 1/2

/-- What feature relation `f` lets output point `x` (at position `p`) read of input point `y`. -/
def Feature.Links (f : Feature) (p : Nat) (x y : String → Rat) : Prop :=
  if f.kind = "place" then x f.outDim = f.lo + y f.inDim * (f.hi - f.lo)
  else if f.kind = "prefix" then y f.inDim ≤ x f.outDim
  else if f.kind = "rotate" then y f.inDim = x f.outDim ∨ (p ≠ 0 ∧ y f.inDim = partnerPt (x f.outDim))
  else y f.inDim = f.lo + x f.outDim * (f.hi - f.lo)

/-- A dim both tensors name once, which an elementwise map reads coordinate by coordinate. -/
def Map.Shared (mp : Map) (xDims yDims : List String) (d : String) : Prop :=
  mp.passes ∧ xDims.count d = 1 ∧ yDims.count d = 1 ∧ d ∉ mp.features.map (·.inDim)

/-- Output point `x` at position `p` reads input point `y` through the map's features (any point of a dim they do
    not relate). -/
def Map.Feat (mp : Map) (xDims yDims : List String) (p : Nat) (x y : String → Rat) : Prop :=
  (∀ f ∈ mp.active xDims yDims, f.Links p x y) ∧ (∀ d, mp.Shared xDims yDims d → y d = x d)

/-- A map as `index_map`s state them: each feature's bounds `0 ≤ lo < hi ≤ 1`, its features on distinct input and
    distinct output dims, a rotation only on the identity relation. -/
def Map.WF (mp : Map) : Prop :=
  (∀ f ∈ mp.features, 0 ≤ f.lo ∧ f.lo < f.hi ∧ f.hi ≤ 1) ∧ (mp.features.map (·.inDim)).Nodup ∧
    (mp.features.map (·.outDim)).Nodup ∧ (∀ f ∈ mp.features, f.kind = "rotate" → mp.rel = .identity)

/-- A floor `_floors` gives input `x`: at most its extent at the shape; none only for a position-free one. -/
def Floored (sh : Shape) (x : Input) (n : Nat) : Prop :=
  match x.floor with
  | some l => (lower l).valueWith sh.ρ ≤ n
  | none => x.span = .free

/-- A span is an extent, never a max / min of bounds: what the decoder checks of each span and extent. -/
def Span.Plain (s : Span) : Prop := s.plain = true

/-- What the transfer is told agrees with the shape (`extents`, `_floors`, the primitives' `index_map`s): each input's
    and the output's span, each floor, each map well formed, an identity or prefix input that is the only
    positioned one has the output's positions where the output's span is not derived, and only an identity or prefix
    map has a lag (its input positions from the lag on are read by output positions from it on). -/
structure Extents (sh : Shape) (ins : List Input) (outSpan : Span) (ns : List Nat) (nOut : Nat) : Prop where
  length : ns.length = ins.length
  span : ∀ j (h : j < ins.length), sh.Has ins[j].span (ns[j]'(by omega)) ∧ ins[j].span.Plain
  out : sh.Has outSpan nOut ∧ outSpan.Plain
  floor : ∀ j (h : j < ins.length), Floored sh ins[j] (ns[j]'(by omega))
  wf : ∀ j (h : j < ins.length), ins[j].map.WF
  alone : (ins.filter (·.span != .free)).length = 1 → outSpan = .none → ∀ j (h : j < ins.length),
    ins[j].span ≠ .free → (ins[j].map.rel = .identity ∨ ins[j].map.rel = .pfx) → ns[j]'(by omega) = nOut
  lagged : ∀ j (h : j < ins.length), ins[j].map.lag ≠ 0 → ins[j].map.rel = .identity ∨ ins[j].map.rel = .pfx

/-! ### What a record says of the entries an op reads -/

/-- A tensor of dims `dims` and extent `n` as entries `α`: each covers points at its one position, in range, some
    point, and every point in range is covered. -/
structure View (α : Type) (dims : List String) (n : Nat) where
  V : α → Entry → Prop
  pos : α → Nat
  at_pos : ∀ a e, V a e → e.1 = pos a
  in_range : ∀ a e, V a e → e.1 < n ∧ ∀ d ∈ dims, 0 ≤ e.2 d ∧ e.2 d < 1
  some_point : ∀ a, ∃ e, V a e
  total : ∀ e : Entry, e.1 < n → (∀ d ∈ dims, 0 ≤ e.2 d ∧ e.2 d < 1) → ∃ a, V a e

/-- Some entry of `A` covers point `y` (on `dims`) at position `q`. -/
def View.ReadAt {α : Type} {dims : List String} {n : Nat} (v : View α dims n) (A : Set α) (q : Nat)
    (y : String → Rat) : Prop :=
  ∃ a ∈ A, ∃ y', (∀ d ∈ dims, y' d = y d) ∧ v.V a (q, y')

/-- `r` describes the read entries `A`: each meets the box at a possible position; EVERY or SOMEWHERE below it. -/
def Flat.Holds (r : Flat) {α : Type} {dims : List String} {n : Nat} (v : View α dims n) (A : Set α) : Prop :=
  (∀ a ∈ A, ∃ e, v.V a e ∧ r.Possible n e.1 ∧ r.InBox dims e.2) ∧
  if r.every then
    (∀ q, r.Certain n q → ∀ y, r.InBox dims y → v.ReadAt A q y) ∧
    (r.anyRead → r.unread = false → ∀ y, r.InBox dims y → ∃ q, v.ReadAt A q y)
  else
    (∀ q, r.Certain n q → ∃ a ∈ A, v.pos a = q) ∧ (r.anyRead → r.unread = false → A.Nonempty)

/-- Every read entry meets the box at a possible position (the first half of `Holds`). -/
def Flat.Meets (r : Flat) {α : Type} {dims : List String} {n : Nat} (v : View α dims n) (A : Set α) : Prop :=
  ∀ a ∈ A, ∃ e, v.V a e ∧ r.Possible n e.1 ∧ r.InBox dims e.2

/-- SOMEWHERE (the second half of `Holds` where not `every`). -/
def Flat.Somewhere (r : Flat) {α : Type} {dims : List String} {n : Nat} (v : View α dims n) (A : Set α) : Prop :=
  (∀ q, r.Certain n q → ∃ a ∈ A, v.pos a = q) ∧ (r.anyRead → r.unread = false → A.Nonempty)

/-- `r` describes `A`: unblocked, its flat; blocked, the union of its blocks', its own fields their projections. -/
def Reads.Holds (r : Reads) {α : Type} {dims : List String} {n : Nat} (v : View α dims n) (A : Set α) : Prop :=
  if r.blocks = [] then r.toFlat.Holds v A else
    ({ r.toFlat with every := false } : Flat).Holds v A ∧
    ∃ As : List (Set α), A = {a | ∃ B ∈ As, a ∈ B} ∧ List.Forall₂ (fun b B => b.Holds v B) r.blocks As

/-- Output point `x` reads input point `y` through regroup `g`: the merged point's cell (of `g.cells`) is the major
    point's, and the minor point is where in that cell the merged one lies. -/
def Regroup.Links (g : Regroup) (x y : String → Rat) : Prop :=
  let n : Rat := g.cells
  let (m, a, b) := if g.split then (y g.joint, x g.major, x g.minor) else (x g.joint, y g.major, y g.minor)
  floorQ (n * m) = floorQ (n * a) ∧ b = n * m - floorQ (n * m)

/-- Output point `x` reads input point `y` through every regroup the map applies, regroup `g` at `c g` cells. -/
def Map.Regrouped (mp : Map) (xDims yDims : List String) (c : Regroup → Nat) (x y : String → Rat) : Prop :=
  ∀ g ∈ mp.regrouped xDims yDims, ({ g with cells := c g } : Regroup).Links x y

/-- Each visible input point has an output point in the range of `Shows` where every shown entry
    reads the input point. Only the named dimensions of a point are visible on either side. -/
def PointCovers {β α : Type} (xd yd : List String) (nIn nOut lag : Nat)
    (vo : β → Entry → Prop) (vi : α → Entry → Prop) (shown : β → Prop) (D : β → α → Prop) : Prop :=
  ∀ p < nIn, ∀ y : String → Rat, (∀ d ∈ xd, 0 ≤ y d ∧ y d < 1) →
    ∃ q < nOut, lag ≤ q ∧ ∃ x : String → Rat, (∀ d ∈ yd, 0 ≤ x d ∧ x d < 1) ∧
      ∀ o, shown o → ∀ x' : String → Rat, (∀ d ∈ yd, x' d = x d) → vo o (q, x') →
        ∃ i, D o i ∧ ∃ y' : String → Rat, (∀ d ∈ xd, y' d = y d) ∧ vi i (p, y')

/-- What input `j`'s declared map says of the op's actual support `D`, through the output's points `vo` and the
    input's `vi`, its shown output entries `shown`: true of the executed op wherever the declaration is. -/
def Declared (ins : List Input) (ns : List Nat) (nOut : Nat) (yDims : List String) (j : Nat) {β α : Type}
    (vo : β → Entry → Prop) (vi : α → Entry → Prop) (shown : β → Prop) (D : β → α → Prop) : Prop :=
  ∀ (x : Input), ins[j]? = some x → ∀ nIn, ns[j]? = some nIn →
  if x.map.detached then ∀ o i, ¬ D o i else
  (∀ o i, D o i → shown o) ∧
  (x.map.covers = true → PointCovers x.dims yDims nIn nOut x.map.lag vo vi shown D) ∧
  -- each regroup's cell count at this shape: its `cells`, or a positive multiple of them where `scaled`
  ∃ c : Regroup → Nat,
    (∀ g ∈ x.map.regrouped x.dims yDims, 0 < c g ∧ g.cells ∣ c g ∧ (g.scaled = false → c g = g.cells)) ∧
  ∃ R : Nat → Nat → Prop,
    (∀ p q, R p q → p < nOut ∧ q < nIn) ∧
    (if (x.span == .free && x.map.rel != .top) = true then Broadcast nIn nOut R else x.map.rel.Pos ns nIn nOut R) ∧
    (∀ o i, D o i → ∀ eo, vo o eo → ∃ ei, vi i ei ∧ R eo.1 ei.1 ∧ x.map.lag ≤ ei.1 ∧
      x.map.Feat x.dims yDims eo.1 eo.2 ei.2 ∧ x.map.Regrouped x.dims yDims c eo.2 ei.2) ∧
    (x.map.rel ≠ .top → x.map.unsure = false → ∀ o, shown o → ∀ eo, vo o eo →
      if x.map.moves then (∃ q y, R eo.1 q ∧ x.map.lag ≤ q ∧ (∀ d ∈ x.dims, 0 ≤ y d ∧ y d < 1) ∧
        x.map.Feat x.dims yDims eo.1 eo.2 y ∧ x.map.Regrouped x.dims yDims c eo.2 y) → ∃ i, D o i else
      ∀ q, R eo.1 q → x.map.lag ≤ q → ∀ y, (∀ d ∈ x.dims, 0 ≤ y d ∧ y d < 1) →
        x.map.Feat x.dims yDims eo.1 eo.2 y → x.map.Regrouped x.dims yDims c eo.2 y →
          ∃ i, D o i ∧ ∃ y', vi i (q, y') ∧ ∀ d ∈ x.dims, x.map.placed x.dims yDims d = true → y' d = y d)

/-- Every read output entry at a position from `lag` on shares each of its points with a shown read entry. -/
def Shows {β : Type} {yDims : List String} {nOut : Nat} (vo : View β yDims nOut) (A : Set β) (shown : β → Prop)
    (lag : Nat) : Prop :=
  ∀ o ∈ A, lag ≤ vo.pos o → ∀ e, vo.V o e → ∃ o' ∈ A, shown o' ∧ vo.V o' e

/-- `Shows` per product: unblocked, of `A`; blocked, of a decomposition of `A` into reads its blocks describe. -/
def ShowsBy {β : Type} {yDims : List String} {nOut : Nat} (out : Reads) (vo : View β yDims nOut) (A : Set β)
    (shown : β → Prop) (lag : Nat) : Prop :=
  if out.blocks = [] then Shows vo A shown lag else
    ∃ As : List (Set β), A = {a | ∃ B ∈ As, a ∈ B} ∧
      List.Forall₂ (fun b B => b.Holds vo B ∧ Shows vo B shown lag) out.blocks As

/-- The input entries an op reads for the output entries `A`. -/
def readBy {β α : Type} (D : β → α → Prop) (A : Set β) : Set α := {i | ∃ o ∈ A, D o i}

end TensorEngine.Core.Reads
