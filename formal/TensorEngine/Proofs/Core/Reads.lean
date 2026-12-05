/- Soundness of the verified core's read analysis (`Core/Reads.lean`, `tensor_engine/index_maps.py`'s transfer).

   The model. A shape gives each free count a value (`Shape.ρ`) and each count expression the extent it stands for
   (`Shape.E`), agreeing with `ρ` wherever the expression has a value; a tensor's extent is its span's (`Shape.Has`;
   a position-free tensor has one position). An entry of a tensor is a position and a point of each of its dims'
   fraction [0, 1) (`Entry`); keys and other untracked axes are not modelled, so no claim names them. An op reads input
   entry `e` for output entry `o` when `D o e` (`Dep`). `Allowed` states what an input's `Map` says of `D`: its
   positions through the relation's family (`Rel.Pos`: identity reads its own position or broadcasts one, a gather
   exactly one unknown position, ...), none before `lag`, its feature points through `Map.Feat`; unless the map is
   `unsure` or `top`, each pair the relation and features relate is read, a dim the features do not relate whole.

   A read set's meaning (`Reads.Covers`): every entry read is possible (`Upper`: a possible position, a point in the
   box of listed parts); every certain position is read at every point of the box (`Lower`: the read is a product)
   and `anyRead`, unless proven unread, means every point of the box is read at some position. A blocked read is the
   union of its blocks, each a product; its own fields are then projections (`LowerSome`). No read with `anyRead`
   describes a tensor of no positions.

   The theorems: `pullAt_sound` (at floors `fl`, sound at every shape whose free counts are at least their floors:
   possible ⊇ actual, certain ⊆ actual), `pullEventually_sound` (the eventual transfer, at the floors its thresholds
   propose), `join_sound`, `combine_sound`, `seedAt_sound` / `seedEventually_sound`, `atLeastAt_sound`, and the count
   arithmetic beneath them. They are per call. The graph walk composing them stays in Python (`index_maps.reads`):
   each edge's read is a transfer of its consumer's joined reads, seeded at the loss inputs, so by induction over the
   ops every record is sound at every shape at least every call's floors: floor 1 for `may`, the per-leaf maximum of
   the eventual thresholds (all at least L0 = `certified_from`) for the certain fields, combined by `combine`. Not
   covered: that walk, `extents` and `_floors` (their results enter as `Extents`), the primitives' `index_map`
   (`Allowed`, checked against execution by `soundness.py`), and the text protocol. That the run at the proposed
   floors equals Python's eventual run (precision, not soundness) is checked by `tools/core_reads_differential.py`. -/
import Mathlib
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
  | .add as => (as.attach.mapM fun ⟨a, _⟩ => a.eval ρ).map List.sum
  | .mul as => (as.attach.mapM fun ⟨a, _⟩ => a.eval ρ).map (·.foldl (· * ·) 1)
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

/-- A point of the dims `dims` (each fraction in [0, 1)) in every listed part. -/
def Flat.InBox (r : Flat) (dims : List String) (y : String → Rat) : Prop :=
  (∀ d ∈ dims, 0 ≤ y d ∧ y d < 1) ∧ ∀ dp ∈ r.features, inParts dp.2 (y dp.1)

/-- The entry at position `q` and point `y` (on the tensor's dims) is read. -/
def ReadAt (dims : List String) (E : Set Entry) (q : Nat) (y : String → Rat) : Prop :=
  ∃ y', (∀ d ∈ dims, y' d = y d) ∧ (q, y') ∈ E

/-- Every entry read is possible: a possible position, a point in the box. -/
def Flat.Upper (r : Flat) (dims : List String) (n : Nat) (E : Set Entry) : Prop :=
  ∀ e ∈ E, r.Possible n e.1 ∧ r.InBox dims e.2

/-- Every certain position is read at every point of the box (listed parts, the rest of each dim whole); `anyRead`:
    unless proven unread, every point of the box is read at some position. -/
def Flat.Lower (r : Flat) (dims : List String) (n : Nat) (E : Set Entry) : Prop :=
  (∀ q, r.Certain n q → ∀ y, r.InBox dims y → ReadAt dims E q y) ∧
  (r.anyRead → r.unread = false → ∀ y, r.InBox dims y → ∃ q, ReadAt dims E q y)

/-- Every certain position is read at some point; `anyRead`: some entry is, unless proven unread (a blocked read's
    own fields, projections of its blocks). -/
def Flat.LowerSome (r : Flat) (n : Nat) (E : Set Entry) : Prop :=
  (∀ q, r.Certain n q → ∃ y, (q, y) ∈ E) ∧ (r.anyRead → r.unread = false → E.Nonempty)

def Flat.Covers (r : Flat) (dims : List String) (n : Nat) (E : Set Entry) : Prop := r.Upper dims n E ∧ r.Lower dims n E

/-- `r` describes the read `E` of a tensor of dims `dims` and extent `n`: unblocked, a product; blocked, the union of
    its blocks' products, its own fields their projections. -/
def Reads.Covers (r : Reads) (dims : List String) (n : Nat) (E : Set Entry) : Prop :=
  if r.blocks = [] then r.toFlat.Covers dims n E else
    r.toFlat.Upper dims n E ∧ r.toFlat.LowerSome n E ∧
    ∃ Es : List (Set Entry), E = {e | ∃ B ∈ Es, e ∈ B} ∧ List.Forall₂ (fun b B => b.Covers dims n B) r.blocks Es

/-! ### What a map says of the dependence -/

/-- Output entry `o` reads input entry `e`. -/
abbrev Dep := Entry → Entry → Prop

/-- The input entries read for the output entries `E`. -/
def pullSet (D : Dep) (E : Set Entry) : Set Entry := {e | ∃ o ∈ E, D o e}

/-- Every output position reads input position 0 (a broadcast one, or a position-free tensor's). -/
def Broadcast (nIn nOut : Nat) (R : Nat → Nat → Prop) : Prop := nIn = 1 ∧ ∀ p < nOut, ∀ q, R p q ↔ q = 0

/-- Each output position reads exactly one input position. -/
def Functional (nOut : Nat) (R : Nat → Nat → Prop) : Prop := ∀ p < nOut, ∃ q, R p q ∧ ∀ q', R p q' → q' = q

/-- Every input position is read by some output position. -/
def Onto (nIn nOut : Nat) (R : Nat → Nat → Prop) : Prop := ∀ q < nIn, ∃ p < nOut, R p q

/-- The family of position relations `R` (output position, input position) each relation allows, for an input of
    extent `nIn` among inputs of extents `ns`, an output of extent `nOut`. `pick` assumes its index exists (an index
    past the extent raises); `part` takes the output as the parts' concat (an op with a position-free input among its
    parts satisfies no `part` family). -/
def Rel.Pos (rel : Rel) (ns : List Nat) (nIn nOut : Nat) (R : Nat → Nat → Prop) : Prop :=
  match rel with
  | .identity => (nIn = nOut ∧ ∀ p < nOut, ∀ q, R p q ↔ q = p) ∨ Broadcast nIn nOut R
  | .pfx => (nIn = nOut ∧ ∀ p < nOut, R p p ∧ ∀ q, R p q → q ≤ p) ∨ Broadcast nIn nOut R
  | .across | .reduce | .all => ∀ p < nOut, ∀ q < nIn, R p q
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

/-- The relations a map's features apply: those naming each of their dims once. -/
def Map.active (mp : Map) (xDims yDims : List String) : List Feature :=
  mp.features.filter fun f => xDims.count f.inDim == 1 && yDims.count f.outDim == 1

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

/-- What input `j`'s map says of its dependence `D`: none if detached; else, for some relation `R` of its family
    (every output position reading position 0 where the input is position-free), every read pair is related, at or
    after `lag`, at a point of the input's dims related through the features; and, unless `unsure` or `top`, each
    related pair at or after `lag` is read at every such point (a dim the features do not relate is read whole). -/
def Allowed (ins : List Input) (ns : List Nat) (nOut : Nat) (yDims : List String) (j : Nat) (D : Dep) : Prop :=
  ∀ (x : Input), ins[j]? = some x → ∀ nIn, ns[j]? = some nIn →
  if x.map.detached then ∀ o e, ¬ D o e else
  ∃ R : Nat → Nat → Prop,
    (∀ p q, R p q → p < nOut ∧ q < nIn) ∧
    (if (x.span == .free && x.map.rel != .top) = true then Broadcast nIn nOut R else x.map.rel.Pos ns nIn nOut R) ∧
    (∀ p xo q y, D (p, xo) (q, y) →
      R p q ∧ x.map.lag ≤ q ∧ (∀ d ∈ x.dims, 0 ≤ y d ∧ y d < 1) ∧ x.map.Feat x.dims yDims p xo y) ∧
    (x.map.rel ≠ .top → x.map.unsure = false → ∀ p xo q, R p q → x.map.lag ≤ q → ∀ y,
      (∀ d ∈ x.dims, 0 ≤ y d ∧ y d < 1) → x.map.Feat x.dims yDims p xo y →
      ∃ y', (∀ d ∈ x.dims, y' d = y d) ∧ D (p, xo) (q, y'))

/-- A floor `_floors` gives input `x`: at most its extent at the shape; none only for a position-free one. -/
def Floored (sh : Shape) (x : Input) (n : Nat) : Prop :=
  match x.floor with
  | some l => (lower l).valueWith sh.ρ ≤ n
  | none => x.span = .free

/-- A span is an extent, never a max / min of bounds. -/
def Span.Plain : Span → Prop
  | .expr (.max _) | .expr (.min _) => False
  | _ => True

/-- What the transfer is told agrees with the shape (`extents`, `_floors`, the primitives' `index_map`s): each input's
    and the output's span, each floor, each map well formed, and an identity or prefix input that is the only
    positioned one has the output's positions. -/
structure Extents (sh : Shape) (ins : List Input) (outSpan : Span) (ns : List Nat) (nOut : Nat) : Prop where
  length : ns.length = ins.length
  span : ∀ j (h : j < ins.length), sh.Has ins[j].span (ns[j]'(by omega)) ∧ ins[j].span.Plain
  out : sh.Has outSpan nOut ∧ outSpan.Plain
  floor : ∀ j (h : j < ins.length), Floored sh ins[j] (ns[j]'(by omega))
  wf : ∀ j (h : j < ins.length), ins[j].map.WF
  alone : (ins.filter (·.span != .free)).length = 1 → ∀ j (h : j < ins.length), ins[j].span ≠ .free →
    (ins[j].map.rel = .identity ∨ ins[j].map.rel = .pfx) → ns[j]'(by omega) = nOut

/-! ### The count arithmetic -/

theorem eval_of_inClass {e : CExpr} (h : e.inClass = true) (ρ : String → Int) : e.eval ρ = some (e.valueWith ρ) := by
  sorry

/-- An expression of the class is nondecreasing in every free count. -/
theorem valueWith_mono {e : CExpr} (h : e.inClass = true) {ρ ρ' : String → Int} (hle : ∀ i, ρ i ≤ ρ' i) :
    e.valueWith ρ ≤ e.valueWith ρ' := by
  sorry

/-- `lower` of any expression is nondecreasing in every free count. -/
theorem lower_mono (e : CExpr) {ρ ρ' : String → Int} (hle : ∀ i, ρ i ≤ ρ' i) :
    (lower e).valueWith ρ ≤ (lower e).valueWith ρ' := by
  sorry

/-- `lower` of a span is at most the extent it stands for. -/
theorem lower_le_extent {sh : Shape} {e : CExpr} (he : (Span.expr e).Plain) {n : Nat} (h : sh.Has (.expr e) n) :
    (lower e).valueWith sh.ρ ≤ n := by
  sorry

/-- An expression of the class never exceeds its limit. -/
theorem valueWith_le_limit {e : CExpr} (h : e.inClass = true) {L : Int} (hL : e.limit = .fin L)
    (ρ : String → Int) : e.valueWith ρ ≤ L := by
  sorry

/-- `atLeast` at floors `fl` holds at every shape whose free counts are at least their floors. -/
theorem floorCmp_atLeast {ev : Bool} {fl : Floors} {e : CExpr} {c : Int} (h : (floorCmp ev fl).atLeast e c = true)
    {ρ : String → Int} (hF : AtLeast fl ρ) : c ≤ (lower e).valueWith ρ := by
  sorry

/-- `values` at floors `fl` lists every value at most `b` the expression takes there. -/
theorem floorCmp_values {ev : Bool} {fl : Floors} {e : CExpr} {b : Int} {vs : List Int}
    (h : (floorCmp ev fl).values e b = some vs) {ρ : String → Int} (hF : AtLeast fl ρ) (hb : e.valueWith ρ ≤ b) :
    e.valueWith ρ ∈ vs := by
  sorry

theorem atLeastAt_sound {F : Nat} {e : CExpr} {c : Int} (h : atLeastAt F e c = true) {sh : Shape}
    (hF : AtLeast (fun _ => F) sh.ρ) (he : (Span.expr e).Plain) {n : Nat} (hn : sh.Has (.expr e) n) : c ≤ n := by
  sorry

/-! ### The transfer -/

/-- Two readers' reads of one tensor: the join describes their union. -/
theorem join_sound {a b : Reads} {dims : List String} {n : Nat} {Ea Eb : Set Entry} (ha : a.Covers dims n Ea)
    (hb : b.Covers dims n Eb) : (join a b).Covers dims n (Ea ∪ Eb) := by
  sorry

/-- `index_maps.reads`'s record: the run at every length and the eventual run, both describing the read at a shape
    both hold at, combine into a record describing it. -/
theorem combine_sound {p c : Reads} {dims : List String} {n : Nat} {E : Set Entry} (hp : p.Covers dims n E)
    (hc : c.Covers dims n E) : (combine p c).Covers dims n E := by
  sorry

/-- A loss input, every entry of which the loss reads. -/
theorem seedAt_sound {fl : Floors} {least : Option CExpr} {sh : Shape} (hF : AtLeast fl sh.ρ) {dims : List String}
    {n : Nat} (hl : match least with | some l => (lower l).valueWith sh.ρ ≤ n | none => n = 1) :
    (Reads.ofFlat (seedAt fl least)).Covers dims n {e | e.1 < n ∧ ∀ d ∈ dims, 0 ≤ e.2 d ∧ e.2 d < 1} := by
  sorry

theorem pullAt_length (ev : Bool) (fl : Floors) (ins : List Input) (outSpan : Span) (yDims : List String)
    (out : Reads) : (pullAt ev fl ins outSpan yDims out).length = ins.length := by
  sorry

/-- The transfer at floors `fl`, at every shape whose free counts are at least their floors: what it says each input
    is read at describes what the op reads of it, for any output read `out` describes (possible ⊇ actual, certain ⊆
    actual). At floor 1 this is every length; `pullEventually` runs it at the floors its thresholds propose. -/
theorem pullAt_sound {ev : Bool} {fl : Floors} {ins : List Input} {outSpan : Span} {yDims : List String}
    {out : Reads} {sh : Shape} (hF : AtLeast fl sh.ρ) {ns : List Nat} {nOut : Nat}
    (hx : Extents sh ins outSpan ns nOut) {Ds : List Dep} (hDs : Ds.length = ins.length)
    (hD : ∀ j (h : j < ins.length), Allowed ins ns nOut yDims j Ds[j]) {Eout : Set Entry}
    (hE : out.Covers yDims nOut Eout) (j : Nat) (h : j < ins.length) :
    ((pullAt ev fl ins outSpan yDims out)[j]'(by rw [pullAt_length]; exact h)).Covers ins[j].dims
      (ns[j]'(by rw [hx.length]; exact h)) (pullSet (Ds[j]'(by omega)) Eout) := by
  sorry

/-- The eventual transfer is sound at every shape whose free counts are at least the floors its recorded thresholds
    propose (each leaf its largest threshold naming it: what `uncertified_builds` checks a traced build against; all
    of them from `certified_from`'s L0, their maximum over the graph). -/
theorem pullEventually_sound {ins : List Input} {outSpan : Span} {yDims : List String} {out : Reads} {sh : Shape}
    (hF : AtLeast (floorsOf (pullEventually ins outSpan yDims out).2) sh.ρ) {ns : List Nat} {nOut : Nat}
    (hx : Extents sh ins outSpan ns nOut) {Ds : List Dep} (hDs : Ds.length = ins.length)
    (hD : ∀ j (h : j < ins.length), Allowed ins ns nOut yDims j Ds[j]) {Eout : Set Entry}
    (hE : out.Covers yDims nOut Eout) (j : Nat) (h : j < ins.length) :
    ∃ r, (pullEventually ins outSpan yDims out).1[j]? = some r ∧
      r.Covers ins[j].dims (ns[j]'(by rw [hx.length]; exact h)) (pullSet (Ds[j]'(by omega)) Eout) := by
  sorry

theorem seedEventually_sound {least : Option CExpr} {sh : Shape} (hF : AtLeast (floorsOf (seedEventually least).2) sh.ρ)
    {dims : List String} {n : Nat} (hl : match least with | some l => (lower l).valueWith sh.ρ ≤ n | none => n = 1) :
    (Reads.ofFlat (seedEventually least).1).Covers dims n {e | e.1 < n ∧ ∀ d ∈ dims, 0 ≤ e.2 d ∧ e.2 d < 1} := by
  sorry

end TensorEngine.Core.Reads
