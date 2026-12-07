/- Soundness of the verified core's draw decisions (`Core/Draws.lean`, `tensor_engine/draws.py`).

   The model. A source's entries are an abstract type `E`; a `Placement` says which entry frame `F` reads at row `r`
   (a gathered frame's untracked row) and frame point `y` (a point of `[0, 1)` per frame dim, `InUnit`), and where an
   entry sits in each layout, in fractions of the source's entries row-major (`pos`). It states what the lineage's
   coordinate algebra rests on: one frame's distinct points are distinct entries (`inj`), a frame's points lie in
   its block of its layout (`block`), a non-gathered frame lays its leading axis out row-major (`lead`). Nothing
   relates the positions of different layouts. A tensor's entry is a point of `[0, 1)` per feature axis, a grid
   point `i / n` along an axis of known extent `n` (`OnGrid`); positions are not modelled (the rows `ρ` are any).

   What a piece reads directly at tensor point `x` (`Piece.Reads`): nothing outside its region or through a
   fixed-size norm (`normed`); an own piece that is not centred, along each frame axis the point its line maps `x`'s
   coordinate to, or the base entry that point lies in along a repeat (`readsAxis`); any other piece any point of its
   entries' box (`readEntries`). A draw is a source and an entry (`Draw`). Not modelled: reads through a fixed-size
   group's statistic (a scaled piece's norm, a normed piece's), which the engine reads as uncorrelated; a normed
   read is uncorrelated about a zero mean only (`distinct` asks `zeroMean` for it).

   The theorems, per call: `distinct_sound` (entries differing along the axes read disjoint draws), `copies_sound`
   (along each axis every piece reads the same draws at every coordinate, or a fixed-size axis by a repeat),
   `disjoint_sound` (every draw two tensors share is read through distinct uses of a matrix), `fresh_sound` (no input
   reads the op's parameter). `indepFun_of_disjoint`: functions of disjoint sets of independent draws are
   independent; that distinct draws are independent and that entries are measurable functions of the draws their
   lineage lists is the premise the engine states, distinct uses (width-limit Gaussian products with uncorrelated
   inputs) being taken as distinct draws. Not covered: `init_provenance`'s lineage, `zero_mean`, and the protocol. -/
import Mathlib
import TensorEngine.Core.Draws

namespace TensorEngine.Core.Draws

open ProbabilityTheory MeasureTheory

/-! ### The model -/

def InIv (v : Rat) (i : Iv) : Prop := i.1 ≤ v ∧ v < i.2

def InUnit (y : List Rat) : Prop := ∀ v ∈ y, InIv v whole

/-- Which entry each frame reads, and where entries sit in each layout. -/
structure Placement (E : Type) where
  place : Frame → Nat → List Rat → E
  pos : List String → E → Rat
  inj : ∀ F r r' y y', place F r y = place F r' y' → y = y'
  block : ∀ F r y, InUnit y → InIv (pos F.lay (place F r y)) F.block
  lead : ∀ F r y0 ys, F.gathered = [] → InUnit (y0 :: ys) →
    pos F.lay (place F r (y0 :: ys)) = F.block.1 + y0 * (F.block.2 - F.block.1)

/-- A tensor point: in `[0, 1)` along every axis, a grid point along one of known extent. -/
def OnGrid (ns : List (Option Nat)) (x : List Rat) : Prop :=
  InUnit x ∧ ∀ j n, ns.getD j none = some n → ∃ i : Nat, i < n ∧ x.getD j 0 = i / n

def Piece.InRegion (p : Piece) (x : List Rat) : Prop :=
  ∀ k < p.region.length, InIv (x.getD k 0) (p.region.getD k whole)

/-- The base entry of `n` (none: the whole axis) point `u` lies in. -/
def cellOf (n : Option Nat) (u : Rat) : Iv :=
  match n with
  | none => whole
  | some n => ((u * n).floor / n, ((u * n).floor + 1) / n)

/-- An own piece reads `v` along frame axis `f` at tensor point `x`. -/
def Piece.readsAxis (p : Piece) (x : List Rat) (f : Nat) (v : Rat) : Prop :=
  let k := p.axes.getD f 0
  let u := (p.line k f).1 * x.getD k 0 + (p.line k f).2
  if k ∈ p.repeats then InIv v (cellOf (p.frame.dims.getD f default).base u) else v = u

/-- The entry `p` reads directly at row `r` and tensor point `x`. -/
def Piece.Reads {E : Type} (P : Placement E) (p : Piece) (r : Nat) (x : List Rat) (e : E) : Prop :=
  p.InRegion x ∧ p.coupled ≠ .normed ∧ ∃ y, y.length = p.image.length ∧ InUnit y ∧ e = P.place p.frame r y ∧
    if p.own ∧ p.coupled ≠ .centred then ∀ f < y.length, p.readsAxis x f (y.getD f 0)
    else ∀ f < y.length, InIv (y.getD f 0) (p.readEntries.getD f whole)

/-- A draw: a source and one of its entries. -/
abbrev Draw (E : Type) := String × E

/-- The draws a lineage's tensor reads directly at tensor point `x`, each piece at its row `ρ p`. -/
def Lineage.Reads {E : Type} (P : Placement E) (L : Lineage) (ρ : Piece → Nat) (x : List Rat) : Set (Draw E) :=
  {d | ∃ ps p, (d.1, ps) ∈ L ∧ p ∈ ps ∧ p.Reads P (ρ p) x d.2}

/-! ### Soundness -/

/-- Certified distinct along `axes`: nothing undetermined or pretrained is read, a read through a fixed-size norm
    only with `zeroMean`, and two grid points that differ along an axis of `axes` (of extent not 1) and agree off
    `axes` and `free` read disjoint draws, at any rows. -/
theorem distinct_sound {L : Lineage} {ns : List (Option Nat)} {axes free : List Nat} {zeroMean : Bool}
    {pretrained undetermined : List String}
    (h : distinct L ns axes free zeroMean pretrained undetermined = true)
    {k : Nat} (hk : k ∈ axes) (hk1 : ns.getD k none ≠ some 1) :
    undetermined = [] ∧ (∀ s ps, (s, ps) ∈ L → s ∉ pretrained)
      ∧ (zeroMean = true ∨ ∀ s ps p, (s, ps) ∈ L → p ∈ ps → p.coupled ≠ .normed)
      ∧ ∀ {E : Type} (P : Placement E) (ρ ρ' : Piece → Nat) (x x' : List Rat),
        x.length = ns.length → x'.length = ns.length → OnGrid ns x → OnGrid ns x' →
        (∀ j, j ∉ axes → j ∉ free → x.getD j 0 = x'.getD j 0) → x.getD k 0 ≠ x'.getD k 0 →
        Disjoint (L.Reads P ρ x) (L.Reads P ρ' x') := by
  sorry

/-- Certified copies along `axes`: a nonempty lineage, nothing undetermined, and along each axis every piece is own
    and reads the same entries at every coordinate of it, or reads a fixed-size frame axis by a repeat (a fixed
    number of entries, each at many coordinates). -/
theorem copies_sound {L : Lineage} {axes : List Nat} {undetermined : List String}
    (h : copies L axes undetermined = true) :
    L ≠ [] ∧ undetermined = [] ∧ ∀ k ∈ axes, ∀ s ps p, (s, ps) ∈ L → p ∈ ps → p.own = true ∧
      ((∀ {E : Type} (P : Placement E) r (x : List Rat) v, InUnit x → InIv v whole →
          p.Reads P r (x.set k v) = p.Reads P r x)
        ∨ (k ∈ p.repeats ∧ ∃ f, p.frameAxis k = some f ∧ (p.frame.dims.getD f default).fixed = true)) := by
  sorry

/-- Certified disjoint: nothing undetermined, and every draw `a` and `b` both read, at any points and rows, is read
    by a piece of each that are distinct uses of one matrix. -/
theorem disjoint_sound {La Lb : Lineage} {undetermined : List String} (h : disjoint La Lb undetermined = true) :
    undetermined = [] ∧ ∀ {E : Type} (P : Placement E) (ρ ρ' : Piece → Nat) (x x' : List Rat) (d : Draw E),
      d ∈ La.Reads P ρ x → d ∈ Lb.Reads P ρ' x' →
      ∃ ps qs p q, (d.1, ps) ∈ La ∧ (d.1, qs) ∈ Lb ∧ p ∈ ps ∧ q ∈ qs ∧ distinctUses p q = true := by
  sorry

/-- Certified fresh: nothing undetermined, and no input (given by the sources its lineage reads) reads `param`. -/
theorem fresh_sound {param : String} {inputs : List Lineage} {undetermined : List String}
    (h : fresh param (inputs.map fun L => L.map Prod.fst) undetermined = true) :
    undetermined = [] ∧ ∀ L ∈ inputs, ∀ {E : Type} (P : Placement E) ρ x (d : Draw E), d ∈ L.Reads P ρ x →
      d.1 ≠ param := by
  sorry

/-- Functions of disjoint sets of independent draws are independent. -/
theorem indepFun_of_disjoint {Ω ι γ δ : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {β : ι → Type*} [∀ i, MeasurableSpace (β i)] [MeasurableSpace γ] [MeasurableSpace δ]
    {X : (i : ι) → Ω → β i} (hX : iIndepFun X μ) (hm : ∀ i, Measurable (X i)) {S T : Finset ι}
    (hST : Disjoint S T) {f : ((i : S) → β i) → γ} {g : ((i : T) → β i) → δ} (hf : Measurable f)
    (hg : Measurable g) :
    IndepFun (fun ω => f fun i => X i ω) (fun ω => g fun i => X i ω) μ := by
  sorry

end TensorEngine.Core.Draws
