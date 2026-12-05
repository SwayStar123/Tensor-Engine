/- Soundness of the verified core's read analysis (`Core/Reads.lean`, `tensor_engine/index_maps.py`'s transfer).

   The model. A shape gives each free count a value (`Shape.ρ`) and each count expression the extent it stands for
   (`Shape.E`), agreeing with `ρ` wherever the expression has a value; a tensor's extent is its span's (`Shape.Has`).
   An entry of a tensor is a position and a point of each feature dim's fraction [0, 1) (`Entry`); other axes (keys)
   and unlisted dims are not tracked, so a claim never names them. An op reads input entry `e` for output entry `o`
   when `D o e` (`Dep`); `Allowed` states what an input's `Map` says of `D`: its positions through the relation's
   family (`Rel.Pos`: e.g. identity reads its own position or broadcasts one, a gather exactly one unknown position),
   none before `lag`, its features through `Feat`; each pair the relation and features name is read unless the map is
   `unsure` or `top`. The input's actual read for an output read `E` is `pullSet D E`.

   A read set's meaning (`Reads.Covers`): every entry read is possible (`Upper`: in `may`, in each listed dim's
   parts); every certain position is read at every point of the listed parts (`Lower`: the read is their product),
   and `anyRead` a not proven-unread read is nonempty. A blocked read is the union of its blocks, each a product; its
   own fields are then projections (`LowerSome`: a certain position at some point).

   The theorems: `pullAt_sound` (the transfer at floor F is sound at every shape whose free counts are at least F:
   possible ⊇ actual and certain ⊆ actual), `pullEventually_sound` (the same from the cutoff the eventual run
   proposes), `join_sound`, `seedAt_sound`, `atLeastAt_sound`, and the count arithmetic beneath them. Not covered:
   the graph walk, `extents` and `_floors` (Python: their results enter as the hypotheses `hspan`, `hout`, `hfloor`,
   `halone`), the primitives' `index_map` (the `Allowed` hypothesis; checked against execution by
   `soundness.py`), and the text protocol. -/
import Mathlib
import TensorEngine.Core.Reads

namespace TensorEngine.Core.Reads

/-! ### Counts -/

/-- `count_value` where every part has a value: none at an `other` kind without a fixed one (`max` / `min` are lower
    bounds, never extents). -/
def CExpr.eval (ρ : String → Int) : CExpr → Option Int
  | .const n => some n
  | .dim _ n => some n
  | .leaf i => some (ρ i)
  | .add as => (as.mapM (CExpr.eval ρ)).map List.sum
  | .mul as => (as.mapM (CExpr.eval ρ)).map (·.foldl (· * ·) 1)
  | .floordiv a b => match CExpr.eval ρ a, CExpr.eval ρ b with
      | some x, some y => some (Int.fdiv x y) | _, _ => none
  | .slice e a b c => (CExpr.eval ρ e).map (sliceLen · a b c)
  | .max _ | .min _ => none
  | .other _ v _ => v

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

/-- Every free count at least `F`. -/
def AtLeast (F : Nat) (ρ : String → Int) : Prop := ∀ i, (F : Int) ≤ ρ i

/-! ### Read sets -/

abbrev Entry := Nat × (String → Rat)

/-- The position anchored index `k` names at extent `n` (k < 0 from the end; none past the extent). -/
def anchor (n : Nat) (k : Int) : Option Nat :=
  if 0 ≤ k then (if k < n then some k.toNat else none) else (if 0 ≤ (n : Int) + k then some ((n : Int) + k).toNat else none)

def inParts (parts : Parts) (v : Rat) : Prop := ∃ p ∈ parts, p.1 ≤ v ∧ v < p.2

def Flat.Possible (r : Flat) (n q : Nat) : Prop := q < n ∧ ∀ ks, r.may = some ks → ∃ k ∈ ks, anchor n k = some q

def Flat.Certain (r : Flat) (n q : Nat) : Prop :=
  q < n ∧ match r.must with
    | none => q ∉ r.missing
    | some ks => ∃ k ∈ ks, anchor n k = some q

def Flat.InFeatures (r : Flat) (y : String → Rat) : Prop := ∀ dp ∈ r.features, inParts dp.2 (y dp.1)

/-- Every entry read is possible. -/
def Flat.Upper (r : Flat) (n : Nat) (E : Set Entry) : Prop := ∀ e ∈ E, r.Possible n e.1 ∧ r.InFeatures e.2

/-- Every certain position is read at every point of the listed parts; `anyRead`: some entry is, unless proven
    unread. -/
def Flat.Lower (r : Flat) (n : Nat) (E : Set Entry) : Prop :=
  (∀ q, r.Certain n q → ∀ y, r.InFeatures y → ∃ y', (∀ dp ∈ r.features, y' dp.1 = y dp.1) ∧ (q, y') ∈ E) ∧
  (r.anyRead → !r.unread → E.Nonempty)

/-- Every certain position is read at some point (a blocked read's own fields). -/
def Flat.LowerSome (r : Flat) (n : Nat) (E : Set Entry) : Prop :=
  (∀ q, r.Certain n q → ∃ y, (q, y) ∈ E) ∧ (r.anyRead → !r.unread → E.Nonempty)

def Flat.Covers (r : Flat) (n : Nat) (E : Set Entry) : Prop := r.Upper n E ∧ r.Lower n E

/-- `r` describes the read `E` of a tensor of extent `n`. -/
def Reads.Covers (r : Reads) (n : Nat) (E : Set Entry) : Prop :=
  if r.blocks = [] then r.toFlat.Covers n E else
    r.toFlat.Upper n E ∧ r.toFlat.LowerSome n E ∧
    ∃ Es : List (Set Entry), Es.length = r.blocks.length ∧ E = {e | ∃ B ∈ Es, e ∈ B} ∧
      ∀ i (h : i < r.blocks.length), (r.blocks[i]).Covers n (Es[i]'(by omega))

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

/-- The family of position relations `R` (output position, input position) each relation allows, for input `j` of
    extent `nIn` among inputs of extents `ns`, output of extent `nOut`. -/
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
          let (start, _, step) := indices nIn a b c
          (nOut : Int) = sliceLen nIn a b c ∧ ∀ p < nOut, ∀ q, R p q ↔ (q : Int) = start + p * step
      | _, _, _ => Functional nOut R
  | .part i => (ns[i]? = some nIn) ∧ nOut = ns.sum ∧
      ∀ p < nOut, ∀ q, R p q ↔ q < nIn ∧ p = ((ns.take i).sum + q)
  | .top => True

/-- The partner point half a dim away (RoPE's pairs). -/
def partnerPt (v : Rat) : Rat := if v < 1/2 then v + 1/2 else v - 1/2

/-- What feature relation `f` lets output point `x` (at position `p`) read of input point `y`. -/
def Feature.Reads (f : Feature) (p : Nat) (x y : String → Rat) : Prop :=
  if f.kind = "place" then 0 ≤ y f.inDim ∧ y f.inDim < 1 ∧ x f.outDim = f.lo + y f.inDim * (f.hi - f.lo)
  else if f.kind = "prefix" then 0 ≤ y f.inDim ∧ y f.inDim ≤ x f.outDim
  else if f.kind = "rotate" then y f.inDim = x f.outDim ∨ (p ≠ 0 ∧ y f.inDim = partnerPt (x f.outDim))
  else y f.inDim = f.lo + x f.outDim * (f.hi - f.lo)

/-- The relations a map's features apply: those naming each of their dims once. -/
def Map.active (mp : Map) (xDims yDims : List String) : List Feature :=
  mp.features.filter fun f => xDims.count f.inDim == 1 && yDims.count f.outDim == 1

/-- A dim both tensors name once, which an elementwise map reads coordinate by coordinate. -/
def Map.Shared (mp : Map) (xDims yDims : List String) (d : String) : Prop :=
  mp.passes ∧ xDims.count d = 1 ∧ yDims.count d = 1 ∧ d ∉ mp.features.map (·.inDim)

/-- Output point `x` at position `p` reads input point `y` through the map's features. -/
def Map.Feat (mp : Map) (xDims yDims : List String) (p : Nat) (x y : String → Rat) : Prop :=
  (∀ f ∈ mp.active xDims yDims, f.Reads p x y) ∧ (∀ d, mp.Shared xDims yDims d → y d = x d)

/-- The input dims the features constrain. -/
def Map.Constrained (mp : Map) (xDims yDims : List String) (d : String) : Prop :=
  (∃ f ∈ mp.active xDims yDims, f.inDim = d) ∨ mp.Shared xDims yDims d

/-- What input `j`'s map says of its dependence `D` (input extents `ns`, output extent `nOut`, output dims): none if
    detached; else, for some relation `R` of its family (every output position reading position 0 where the input is
    position-free), every read pair is related, at or after `lag`, through the features; and, unless `unsure` or
    `top`, each related pair at or after `lag` is read at every feature point the features relate. -/
def Allowed (ins : List Input) (ns : List Nat) (nOut : Nat) (yDims : List String) (j : Nat) (D : Dep) : Prop :=
  ∀ (x : Input), ins[j]? = some x → ∀ nIn, ns[j]? = some nIn →
  if x.map.detached then ∀ o e, ¬ D o e else
  ∃ R : Nat → Nat → Prop,
    (∀ p q, R p q → p < nOut ∧ q < nIn) ∧
    (if x.span = .free ∧ x.map.rel ≠ .top then Broadcast nIn nOut R else x.map.rel.Pos ns nIn nOut R) ∧
    (∀ p xo q y, D (p, xo) (q, y) → R p q ∧ x.map.lag ≤ q ∧ x.map.Feat x.dims yDims p xo y) ∧
    (x.map.rel ≠ .top → x.map.unsure = false → ∀ p xo q, R p q → x.map.lag ≤ q → ∀ y,
      x.map.Feat x.dims yDims p xo y →
      ∃ y', (∀ d, x.map.Constrained x.dims yDims d → y' d = y d) ∧ D (p, xo) (q, y'))

/-- A floor `_floors` gives input `x`: at most its extent at the shape; none only for a position-free one. -/
def Floored (sh : Shape) (x : Input) (n : Nat) : Prop :=
  match x.floor with
  | some l => (lower l).valueWith sh.ρ ≤ n
  | none => x.span = .free

/-- The extents the transfer is told agree with the shape: each input's and the output's span, each floor, and the
    output's positions are its only positioned input's. -/
structure Extents (sh : Shape) (ins : List Input) (outSpan : Span) (ns : List Nat) (nOut : Nat) : Prop where
  length : ns.length = ins.length
  span : ∀ j (h : j < ins.length), sh.Has ins[j].span (ns[j]'(by omega))
  out : sh.Has outSpan nOut
  floor : ∀ j (h : j < ins.length), Floored sh ins[j] (ns[j]'(by omega))
  alone : (ins.filter (·.span != .free)).length = 1 →
    ∀ j (h : j < ins.length), ins[j].span ≠ .free → ns[j]'(by omega) = nOut

/-- The cutoff an eventual run proposes: the largest recorded floor (1 at least). -/
def cutoff (ts : List Threshold) : Nat := ts.foldl (fun m t => Nat.max m t.2) 1

/-! ### The count arithmetic -/

theorem eval_of_inClass {e : CExpr} (h : e.inClass = true) (ρ : String → Int) : e.eval ρ = some (e.valueWith ρ) := by
  sorry

/-- An expression of the class is nondecreasing in every free count. -/
theorem valueWith_mono {e : CExpr} (h : e.inClass = true) {ρ ρ' : String → Int} (hle : ∀ i, ρ i ≤ ρ' i) :
    e.valueWith ρ ≤ e.valueWith ρ' := by
  sorry

/-- `lower` of any expression is nondecreasing, and below the extent a span stands for. -/
theorem lower_mono (e : CExpr) {ρ ρ' : String → Int} (hle : ∀ i, ρ i ≤ ρ' i) :
    (lower e).valueWith ρ ≤ (lower e).valueWith ρ' := by
  sorry

theorem lower_le_extent {sh : Shape} {e : CExpr} {n : Nat} (h : sh.Has (.expr e) n) :
    (lower e).valueWith sh.ρ ≤ n := by
  sorry

/-- An expression of the class never exceeds its limit. -/
theorem valueWith_le_limit {e : CExpr} (h : e.inClass = true) {L : Int} (hL : e.limit = .fin L)
    (ρ : String → Int) : e.valueWith ρ ≤ L := by
  sorry

/-- `atLeast` at floor `F` holds at every shape whose free counts are at least `F`. -/
theorem floorCmp_atLeast {ev : Bool} {F : Nat} {e : CExpr} {c : Int} (h : (floorCmp ev F).atLeast e c = true)
    {ρ : String → Int} (hF : AtLeast F ρ) : c ≤ (lower e).valueWith ρ := by
  sorry

/-- `values` at floor `F` lists every value at most `b` the expression takes there. -/
theorem floorCmp_values {ev : Bool} {F : Nat} {e : CExpr} {b : Int} {vs : List Int}
    (h : (floorCmp ev F).values e b = some vs) {ρ : String → Int} (hF : AtLeast F ρ) (hb : e.valueWith ρ ≤ b) :
    e.valueWith ρ ∈ vs := by
  sorry

theorem atLeastAt_sound {F : Nat} {e : CExpr} {c : Int} (h : atLeastAt F e c = true) {sh : Shape}
    (hF : AtLeast F sh.ρ) {n : Nat} (hn : sh.Has (.expr e) n) : c ≤ n := by
  sorry

/-! ### The transfer -/

/-- Two readers' reads of one tensor: the join describes their union. -/
theorem join_sound {a b : Reads} {n : Nat} {Ea Eb : Set Entry} (ha : a.Covers n Ea) (hb : b.Covers n Eb) :
    (join a b).Covers n (Ea ∪ Eb) := by
  sorry

/-- A loss input, every entry of which the loss reads. -/
theorem seedAt_sound {F : Nat} {least : Option CExpr} {sh : Shape} (hF : AtLeast F sh.ρ) {n : Nat}
    (hl : match least with | some l => (lower l).valueWith sh.ρ ≤ n | none => n = 1) :
    (Reads.ofFlat (seedAt F least)).Covers n {e | e.1 < n} := by
  sorry

theorem pullAt_length (ev : Bool) (F : Nat) (ins : List Input) (outSpan : Span) (yDims : List String) (out : Reads) :
    (pullAt ev F ins outSpan yDims out).length = ins.length := by
  sorry

/-- The transfer at floor `F`, at every shape whose free counts are at least `F`: what it says each input is read at
    describes what the op reads of it for any output read `out` describes. -/
theorem pullAt_sound {ev : Bool} {F : Nat} {ins : List Input} {outSpan : Span} {yDims : List String} {out : Reads}
    {sh : Shape} (hF : AtLeast F sh.ρ) {ns : List Nat} {nOut : Nat} (hx : Extents sh ins outSpan ns nOut)
    {Ds : List Dep} (hDs : Ds.length = ins.length) (hD : ∀ j (h : j < ins.length), Allowed ins ns nOut yDims j Ds[j])
    {Eout : Set Entry} (hE : out.Covers nOut Eout) (j : Nat) (h : j < ins.length) :
    ((pullAt ev F ins outSpan yDims out)[j]'(by rw [pullAt_length]; exact h)).Covers (ns[j]'(by rw [hx.length]; exact h))
      (pullSet (Ds[j]'(by omega)) Eout) := by
  sorry

/-- The cutoff is correct: the eventual transfer holds at every shape whose free counts are at least its cutoff. -/
theorem pullEventually_sound {ins : List Input} {outSpan : Span} {yDims : List String} {out : Reads} {sh : Shape}
    (hF : AtLeast (cutoff (pullEventually ins outSpan yDims out).2) sh.ρ) {ns : List Nat} {nOut : Nat}
    (hx : Extents sh ins outSpan ns nOut) {Ds : List Dep} (hDs : Ds.length = ins.length)
    (hD : ∀ j (h : j < ins.length), Allowed ins ns nOut yDims j Ds[j]) {Eout : Set Entry} (hE : out.Covers nOut Eout)
    (j : Nat) (h : j < ins.length) :
    ∃ r, (pullEventually ins outSpan yDims out).1[j]? = some r ∧
      r.Covers (ns[j]'(by rw [hx.length]; exact h)) (pullSet (Ds[j]'(by omega)) Eout) := by
  sorry

theorem seedEventually_sound {least : Option CExpr} {sh : Shape} (hF : AtLeast (cutoff (seedEventually least).2) sh.ρ)
    {n : Nat} (hl : match least with | some l => (lower l).valueWith sh.ρ ≤ n | none => n = 1) :
    (Reads.ofFlat (seedEventually least).1).Covers n {e | e.1 < n} := by
  sorry

end TensorEngine.Core.Reads
