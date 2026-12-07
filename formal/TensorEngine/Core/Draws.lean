/- The verified core's init-draw decisions, on lineages as `tensor_engine/lineage.py` records them
   (`tensor_engine/draws.py` encodes them): whether a tensor's entries at coordinates differing along some axes read
   distinct draws (`distinct`), whether they are copies along them (`copies`), whether two tensors read no common draw
   (`disjoint`), whether an op's inputs read its parameter (`fresh`). Lean core only; soundness:
   `Proofs/Core/Draws.lean`.

   A port of `lineage.py`'s coordinate tests, sound where it was not: blocks of frames of different layouts are not
   compared (`readOverlap`), two centred pieces never read as one (`oneRead`), copies need an uncoupled piece over the
   whole axis (`copiesAlong`), disjoint compares reads through a fixed-size norm too, and a degenerate piece or a
   repeated source (`Lineage.wf`) is refused. Pretrained and undetermined sources are
   opaque: no decision certifies through them. -/

namespace TensorEngine.Core.Draws

/-- An interval [lo, hi) of an axis, in fractions of its extent. -/
abbrev Iv := Rat × Rat

def whole : Iv := (0, 1)

/-- A frame axis: its dim's id, base size (none: unknown) and whether its size is fixed. -/
structure FDim where
  id : String
  base : Option Nat
  fixed : Bool
  deriving DecidableEq, Repr, Inhabited

/-- `lineage.Frame`: a block of a source's entries laid out as `dims` (rows of them along `gathered` axes, read at
    untracked rows); `layout` is the dims it was first read in (empty: `dims`). -/
structure Frame where
  dims : List FDim
  block : Iv
  gathered : List String
  layout : List String
  deriving DecidableEq, Repr, Inhabited

def Frame.lay (F : Frame) : List String := if F.layout.isEmpty then F.dims.map (·.id) else F.layout

/-- `lineage.Coupling`. -/
inductive Coupling where
  | none | scaled | normed | centred
  deriving DecidableEq, Repr, Inhabited

/-- `lineage.Piece`; `via` lists a matrix use's input parity (source, odd: true / mixed: false), `axes` the tensor
    axis each frame axis is read along. -/
structure Piece where
  frame : Frame
  region : List Iv
  image : List Iv
  own : Bool
  via : Option (List (String × Bool))
  coupled : Coupling
  axes : List Nat
  repeats : List Nat
  deriving DecidableEq, Repr, Inhabited

/-- Each source's pieces. -/
abbrev Lineage := List (String × List Piece)

def Iv.ok (i : Iv) : Bool := decide (i.1 < i.2)

/-- What the decisions rest on: nonempty intervals, one image interval and one axis per frame dim, a known base size
    positive; an own piece's axes distinct tensor axes, its repeats among them. -/
def Piece.wf (p : Piece) : Bool :=
  p.region.all Iv.ok && p.image.all Iv.ok && p.frame.block.ok && p.image.length == p.frame.dims.length
    && p.axes.length == p.image.length && p.frame.dims.all (fun d => d.base != some 0)
    && (!p.own || (p.axes.Nodup && p.axes.all (· < p.region.length) && p.repeats.all (p.axes.contains ·)))

/-- Each source listed once, every piece well formed. -/
def Lineage.wf (L : Lineage) : Bool := (L.map (·.1)).Nodup && L.all fun (_, ps) => ps.all Piece.wf

def overlaps (a b : Iv) : Bool := decide (max a.1 b.1 < min a.2 b.2)

/-- `_frame_axis`: the frame axis read along tensor axis `k` (none: a copy axis). -/
def Piece.frameAxis (p : Piece) (k : Nat) : Option Nat := p.axes.idxOf? k

/-- `_line`: the map along tensor axis `k` (read along frame axis `f`) as (slope, offset). -/
def Piece.line (p : Piece) (k f : Nat) : Rat × Rat :=
  let r := p.region.getD k whole
  let i := p.image.getD f whole
  let s := (i.2 - i.1) / (r.2 - r.1)
  (s, i.1 - r.1 * s)

/-- The entries of `n` (none: the whole axis) an interval lies in. -/
def cells (n : Option Nat) (i : Iv) : Iv :=
  match n with
  | none => whole
  | some n => ((i.1 * n).floor / n, (i.2 * n).ceil / n)

/-- `read_entries`: the image, widened along a repeat to the base entries it lies in. -/
def Piece.readEntries (p : Piece) : List Iv :=
  let rep := p.repeats.filterMap p.frameAxis
  (List.range p.image.length).map fun f =>
    if rep.contains f then cells (p.frame.dims.getD f default).base (p.image.getD f whole) else p.image.getD f whole

/-- `read_span`: the layout entries a piece may read, narrowed along a non-gathered frame's leading axis. -/
def Piece.readSpan (p : Piece) : Iv :=
  let b := p.frame.block
  match p.frame.gathered, p.readEntries with
  | [], i :: _ => (b.1 + i.1 * (b.2 - b.1), b.1 + i.2 * (b.2 - b.1))
  | _, _ => b

/-- `read_overlap`: overlapping blocks (of one layout; of different layouts not compared), read in different frames
    or at overlapping entries of one. -/
def readOverlap (p q : Piece) : Bool :=
  (p.frame.lay != q.frame.lay || overlaps p.frame.block q.frame.block)
    && (p.frame != q.frame || (List.zipWith overlaps p.readEntries q.readEntries).all id)

/-- `shares`: two pieces of one source may read a common entry. -/
def shares (p q : Piece) : Bool :=
  p.frame.lay != q.frame.lay || (overlaps p.readSpan q.readSpan && readOverlap p q)

/-- A source odd in exactly one parity and mixed in neither (`provenance.odd_product`). -/
def oddProduct (a b : List (String × Bool)) : Bool :=
  (a ++ b).any fun (s, _) =>
    a.contains (s, true) != b.contains (s, true) && !a.contains (s, false) && !b.contains (s, false)

/-- `distinct_uses`: two uses of one matrix on inputs of an odd product. -/
def distinctUses (p q : Piece) : Bool :=
  match p.via, q.via with
  | some a, some b => oddProduct a b
  | _, _ => false

/-- The piece spans more than one coordinate of axis `k` (of `n` entries; none: unknown). -/
def Piece.spans (p : Piece) (k : Nat) : Option Nat → Bool
  | none => true
  | some n => let r := p.region.getD k whole; decide (1 < (r.2 - r.1) * n)

/-- `repeated_along`'s `one_read`: two pieces reading distinct entries at coordinates differing along `k`. -/
def oneRead (p q : Piece) (k : Nat) : Bool :=
  if !p.own && !q.own then p.region == q.region && p.coupled == q.coupled else
  match p.frameAxis k with
  | none => false
  | some f => p.own && q.own && p.frame == q.frame && p.via == q.via && q.frameAxis k == some f
      && !p.repeats.contains k && !q.repeats.contains k && p.line k f == q.line k f
      && p.coupled != .centred && q.coupled != .centred

/-- `repeated_along`'s `shared`: one piece reading one entry at two coordinates differing along `k`. -/
def sharedPiece (p : Piece) (k : Nat) (n : Option Nat) : Bool :=
  let copy := p.own && (p.frameAxis k == none || p.repeats.contains k)
  ((!p.own && p.coupled != .normed) || p.coupled == .centred || copy) && p.spans k n

/-- `repeated_along`'s `overlap`: two pieces meeting off `k` and `free` that may read a common entry. -/
def pairOverlap (p q : Piece) (k : Nat) (free : List Nat) : Bool :=
  (List.range (min p.region.length q.region.length)).all
      (fun j => j == k || free.contains j || overlaps (p.region.getD j whole) (q.region.getD j whole))
    && !oneRead p q k && readOverlap p q

/-- `repeated_along`: some source read at one entry by two coordinates differing along `k` (of `n` entries),
    whatever they are along `free`. -/
def repeatedAlong (L : Lineage) (k : Nat) (n : Option Nat) (free : List Nat) : Bool :=
  n != some 1 && L.any fun (_, ps) =>
    ps.any (sharedPiece · k n) || ps.any fun p => ps.any fun q => p != q && pairOverlap p q k free

def hasNormed (L : Lineage) : Bool := L.any fun (_, ps) => ps.any (·.coupled == .normed)

/-- `Context.distinct`: entries at coordinates differing along `axes` (whatever they are along `free`; `ns` the
    tensor's extents) read distinct draws, outside reads through a fixed-size norm, which need `zeroMean`. -/
def distinct (L : Lineage) (ns : List (Option Nat)) (axes free : List Nat) (zeroMean : Bool)
    (pretrained undetermined : List String) : Bool :=
  let A := axes.filter fun k => ns.getD k none != some 1
  A.isEmpty || (undetermined.isEmpty && L.wf && L.all (fun (_, ps) => ps.all (·.region.length == ns.length))
    && !L.any (fun (s, _) => pretrained.contains s) && (zeroMean || !hasNormed L)
    && A.all fun k => !repeatedAlong L k (ns.getD k none) (A.filter (· != k) ++ free))

/-- `copied_along`, along a whole region and coupled to no group statistic: an own piece reading one entry at every coordinate of `k`, or a fixed
    number of them by a repeat. -/
def copiesAlong (p : Piece) (k : Nat) : Bool :=
  p.own && p.coupled == .none && p.region.getD k whole == whole && match p.frameAxis k with
    | none => true
    | some f => p.repeats.contains k && (p.frame.dims.getD f default).fixed

/-- `Context.copies`: every source read only as copies along each of `axes`. -/
def copies (L : Lineage) (axes : List Nat) (undetermined : List String) : Bool :=
  !L.isEmpty && undetermined.isEmpty && L.wf && axes.all fun k => L.all fun (_, ps) => ps.all (copiesAlong · k)

/-- `Context.disjoint`: two tensors read no common draw but through distinct uses (reads through a fixed-size norm
    included: uncorrelated only about a zero mean). -/
def disjoint (La Lb : Lineage) (undetermined : List String) : Bool :=
  undetermined.isEmpty && La.wf && Lb.wf && La.all fun (s, ps) => Lb.all fun (s', qs) =>
    s != s' || ps.all fun p => qs.all fun q =>
      !shares p q || distinctUses p q

/-- `Context.fresh`: no input reads source `param` (inputs given by the sources they read). -/
def fresh (param : String) (inputs : List (List String)) (undetermined : List String) : Bool :=
  undetermined.isEmpty && inputs.all fun ks => !ks.contains param

end TensorEngine.Core.Draws
