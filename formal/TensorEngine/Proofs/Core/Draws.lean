/- Soundness of the verified core's draw decisions (`Core/Draws.lean`, `tensor_engine/draws.py`).

   The model. A source's entries are an abstract type `E`; a `Placement` says which entry frame `F` reads at row `r`
   (a gathered frame's untracked row) and frame point `y` (a point of `[0, 1)` per frame dim, `InUnit`), and where an
   entry sits in each layout, in fractions of the source's entries row-major (`pos`). It states what the lineage's
   coordinate algebra rests on: one frame's distinct points are distinct entries (`inj`), a frame's points lie in
   its block of its layout, when nonempty (`block`), a non-gathered frame lays its leading axis out row-major
   (`lead`). Nothing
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
   `disjoint_sound` (any two pieces reading a draw both tensors read are distinct uses of a matrix, only `byUses`;
   `disjoint_exact`: no common direct read without), `fresh_sound` (no input reads the op's parameter). Direct reads
   only: reads through a fixed-size group's statistic are not modelled (the deciders compare them conservatively).
   `indepFun_of_disjoint` is Mathlib's: functions of disjoint sets of independent draws are independent; that draws
   are independent and entries measurable functions of the draws their lineage lists is the premise the engine states
   (no lemma here maps `Reads` to those sets). Distinct uses: `integral_mul_eq_zero_of_oddProduct` proves their
   inputs' mixed moment zero; that `W x` and `W y` (and functions of them) are then independent in the width limit is
   stated (`draws.DISTINCT_USES`, todo O33), not proved. Not covered: `init_provenance`'s lineage and parities,
   `zero_mean`, and the protocol. -/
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
  block : ∀ F r y, F.block.1 < F.block.2 → InUnit y → InIv (pos F.lay (place F r y)) F.block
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

/-! ### Helpers -/

/-- The model is not vacuous: a placement exists. -/
example : Nonempty (Placement (Frame × Nat × List Rat)) :=
  ⟨{ place := fun F r y => (F, r, y)
     pos := fun _ e => e.1.block.1 + e.2.2.headD 0 * (e.1.block.2 - e.1.block.1)
     inj := fun _ _ _ _ _ h => (Prod.mk.inj (Prod.mk.inj h).2).2
     block := fun F r y hb hy => by
       have h0 : InIv (y.headD 0) whole := by
         cases y with
         | nil => simp [whole, InIv]
         | cons a t => exact hy a (by simp)
       obtain ⟨h1, h2⟩ := h0
       simp only [InIv, whole] at h1 h2 ⊢
       have := sub_pos.2 hb
       constructor
       · nlinarith
       · nlinarith
     lead := fun F r y0 ys _ _ => rfl }⟩

theorem inIv_getD {x : List Rat} (h : InUnit x) (j : Nat) : InIv (x.getD j 0) whole := by
  by_cases hj : j < x.length
  · rw [List.getD_eq_getElem _ _ hj]
    exact h _ (List.getElem_mem hj)
  · rw [List.getD_eq_default _ _ (not_lt.1 hj)]
    simp [InIv, whole]

theorem frameAxis_some {p : Piece} {k f : Nat} (h : p.frameAxis k = some f) :
    p.axes.getD f 0 = k ∧ f < p.axes.length := by
  obtain ⟨hf, hk, -⟩ := List.idxOf?_eq_some_iff.1 h
  exact ⟨by rw [List.getD_eq_getElem _ _ hf, hk], hf⟩

theorem frameAxis_getD {p : Piece} (hn : p.axes.Nodup) {f : Nat} (hf : f < p.axes.length) :
    p.frameAxis (p.axes.getD f 0) = some f := by
  rw [Piece.frameAxis, List.idxOf?_eq_some_iff]
  refine ⟨hf, by rw [List.getD_eq_getElem _ _ hf], fun j hj hjf => ?_⟩
  rw [List.getD_eq_getElem _ _ hf] at hjf
  exact absurd ((hn.getElem_inj_iff).1 hjf) (by omega)

theorem not_mem_of_frameAxis_none {p : Piece} {k : Nat} (h : p.frameAxis k = none) : k ∉ p.axes :=
  List.idxOf?_eq_none_iff.1 h

/-- What `Piece.wf` says. -/
theorem wf_unpack {p : Piece} (h : p.wf = true) :
    (∀ i ∈ p.region, i.1 < i.2) ∧ (∀ i ∈ p.image, i.1 < i.2) ∧ p.frame.block.1 < p.frame.block.2 ∧
      p.image.length = p.frame.dims.length ∧ p.axes.length = p.image.length ∧
      (∀ d ∈ p.frame.dims, d.base ≠ some 0) ∧
      (p.own = true → p.axes.Nodup ∧ (∀ a ∈ p.axes, a < p.region.length) ∧ ∀ a ∈ p.repeats, a ∈ p.axes) := by
  simp only [Piece.wf, Iv.ok, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, beq_iff_eq, bne_iff_ne,
    ne_eq, Bool.or_eq_true, Bool.not_eq_true', List.contains_iff_mem] at h
  obtain ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩ := h
  refine ⟨h1, h2, h3, h4, h5, h6, fun ho => ?_⟩
  rcases h7 with h7 | ⟨⟨h8, h9⟩, h10⟩
  · simp [ho] at h7
  · exact ⟨by simpa using h8, h9, h10⟩

theorem getD_iv_ok {l : List Iv} (h : ∀ i ∈ l, i.1 < i.2) (j : Nat) : (l.getD j whole).1 < (l.getD j whole).2 := by
  by_cases hj : j < l.length
  · rw [List.getD_eq_getElem _ _ hj]
    exact h _ (List.getElem_mem hj)
  · rw [List.getD_eq_default _ _ (not_lt.1 hj)]
    simp [whole]

theorem overlaps_of_mem {a b : Iv} {m : Rat} (ha : InIv m a) (hb : InIv m b) : overlaps a b = true := by
  simp only [overlaps, decide_eq_true_eq]
  exact lt_of_le_of_lt (max_le ha.1 hb.1) (lt_min ha.2 hb.2)

/-- The line maps a point of the region interval into the image interval. -/
theorem line_mem {p : Piece} {k f : Nat} {x : Rat} (hr : (p.region.getD k whole).1 < (p.region.getD k whole).2)
    (hi : (p.image.getD f whole).1 < (p.image.getD f whole).2) (hx : InIv x (p.region.getD k whole)) :
    InIv ((p.line k f).1 * x + (p.line k f).2) (p.image.getD f whole) := by
  simp only [Piece.line]
  generalize p.region.getD k whole = r at *
  generalize p.image.getD f whole = i at *
  have hw : 0 < r.2 - r.1 := sub_pos.2 hr
  have hs : 0 < (i.2 - i.1) / (r.2 - r.1) := div_pos (sub_pos.2 hi) hw
  have hm : (i.2 - i.1) / (r.2 - r.1) * (r.2 - r.1) = i.2 - i.1 := div_mul_cancel₀ _ hw.ne'
  obtain ⟨hx1, hx2⟩ := hx
  constructor
  · nlinarith
  · nlinarith

theorem line_pos {p : Piece} {k f : Nat} (hr : (p.region.getD k whole).1 < (p.region.getD k whole).2)
    (hi : (p.image.getD f whole).1 < (p.image.getD f whole).2) : 0 < (p.line k f).1 :=
  div_pos (sub_pos.2 hi) (sub_pos.2 hr)

/-- The base entry a point of an interval lies in is among the interval's entries. -/
theorem cellOf_sub {n : Option Nat} (hn : n ≠ some 0) {u : Rat} {i : Iv} (h : InIv u i) {v : Rat}
    (hv : InIv v (cellOf n u)) : InIv v (cells n i) := by
  cases n with
  | none => exact hv
  | some m =>
    have hm : (0 : Rat) < m := by exact_mod_cast Nat.pos_of_ne_zero (fun h0 => hn (by rw [h0]))
    obtain ⟨h1, h2⟩ := hv
    simp only [cellOf, cells] at h1 h2 ⊢
    have hlo : ((i.1 * m).floor : Rat) ≤ ((u * m).floor : Rat) := by
      exact_mod_cast Int.floor_mono (mul_le_mul_of_nonneg_right h.1 hm.le)
    have hhi : (((u * m).floor : Rat) + 1) ≤ ((i.2 * m).ceil : Rat) := by
      have a1 : ((u * m).floor : Rat) < i.2 * m := lt_of_le_of_lt (Int.floor_le _) (mul_lt_mul_of_pos_right h.2 hm)
      have a2 : ((u * m).floor : Rat) < ((i.2 * m).ceil : Rat) := lt_of_lt_of_le a1 Rat.le_ceil
      have a3 : (u * m).floor < (i.2 * m).ceil := by exact_mod_cast a2
      exact_mod_cast Int.add_one_le_iff.2 a3
    exact ⟨le_trans (div_le_div_of_nonneg_right hlo hm.le) h1, lt_of_lt_of_le h2 (div_le_div_of_nonneg_right hhi hm.le)⟩

theorem readEntries_getD {p : Piece} {f : Nat} (hf : f < p.image.length) :
    p.readEntries.getD f whole =
      if (p.repeats.filterMap p.frameAxis).contains f then
        cells (p.frame.dims.getD f default).base (p.image.getD f whole)
      else p.image.getD f whole := by
  have : f < p.readEntries.length := by simpa [Piece.readEntries] using hf
  rw [List.getD_eq_getElem _ _ this]
  simp [Piece.readEntries]

/-- What a piece reads lies in its entries' box, whatever it is. -/
theorem reads_entries {E : Type} {P : Placement E} {p : Piece} {r : Nat} {x : List Rat} {e : E}
    (hw : p.wf = true) (h : p.Reads P r x e) :
    ∃ y, y.length = p.image.length ∧ InUnit y ∧ e = P.place p.frame r y ∧
      ∀ f < y.length, InIv (y.getD f 0) (p.readEntries.getD f whole) := by
  obtain ⟨hreg, -, y, hl, hy, he, hrd⟩ := h
  refine ⟨y, hl, hy, he, ?_⟩
  obtain ⟨hr, hi, -, himl, haxl, hb, hown⟩ := wf_unpack hw
  split_ifs at hrd with hc
  swap
  · exact hrd
  intro f hf
  have h1 := hrd f hf
  have hfi : f < p.image.length := hl ▸ hf
  have hfa : f < p.axes.length := haxl ▸ hfi
  obtain ⟨hnd, hlt, hsub⟩ := hown hc.1
  have hk : p.axes.getD f 0 < p.region.length :=
    hlt _ (by rw [List.getD_eq_getElem _ _ hfa]; exact List.getElem_mem hfa)
  have hu := line_mem (getD_iv_ok hr (p.axes.getD f 0)) (getD_iv_ok hi f) (hreg _ hk)
  have hrep : (p.repeats.filterMap p.frameAxis).contains f = decide (p.axes.getD f 0 ∈ p.repeats) := by
    rw [Bool.eq_iff_iff, List.contains_iff_mem, decide_eq_true_eq, List.mem_filterMap]
    constructor
    · rintro ⟨a, ha, hfa'⟩
      rwa [(frameAxis_some hfa').1] at *
    · exact fun hm => ⟨_, hm, frameAxis_getD hnd hfa⟩
  rw [readEntries_getD hfi, hrep]
  simp only [Piece.readsAxis] at h1
  by_cases hm : p.axes.getD f 0 ∈ p.repeats
  · simp only [hm, ↓reduceIte] at h1
    simp only [hm, decide_true, ↓reduceIte]
    have hd : f < p.frame.dims.length := himl ▸ hfi
    exact cellOf_sub (hb _ (List.getD_eq_getElem _ _ hd ▸ List.getElem_mem hd)) hu h1
  · simp only [hm, ↓reduceIte] at h1
    simp only [hm, decide_false, Bool.false_eq_true, ↓reduceIte]
    rw [h1]
    exact hu

theorem pos_mem_block {E : Type} {P : Placement E} {p : Piece} {r : Nat} {x : List Rat} {e : E}
    (hw : p.wf = true) (h : p.Reads P r x e) : InIv (P.pos p.frame.lay e) p.frame.block := by
  obtain ⟨y, -, hy, he, -⟩ := reads_entries hw h
  exact he ▸ P.block _ _ _ (wf_unpack hw).2.2.1 hy

/-- The entry a piece reads sits in the span `readSpan` of its layout. -/
theorem pos_mem_span {E : Type} {P : Placement E} {p : Piece} {r : Nat} {x : List Rat} {e : E}
    (hw : p.wf = true) (h : p.Reads P r x e) : InIv (P.pos p.frame.lay e) p.readSpan := by
  obtain ⟨y, hl, hy, he, hent⟩ := reads_entries hw h
  have hb := pos_mem_block hw h
  cases hg : p.frame.gathered with
  | cons => simpa [Piece.readSpan, hg] using hb
  | nil =>
    cases hre : p.readEntries with
    | nil => simpa [Piece.readSpan, hg, hre] using hb
    | cons i t =>
      cases y with
      | nil =>
        have := congrArg List.length hre
        simp [Piece.readEntries] at this hl
        omega
      | cons y0 ys =>
        have h0 := hent 0 (by simp)
        rw [hre] at h0
        have hlead := P.lead p.frame r y0 ys hg hy
        simp only [Piece.readSpan, hg, hre]
        rw [he, hlead]
        have hw0 := sub_pos.2 (wf_unpack hw).2.2.1
        obtain ⟨a1, a2⟩ := h0
        simp only [List.getD_cons_zero] at a1 a2
        constructor
        · nlinarith
        · nlinarith

theorem readOverlap_of_reads {E : Type} {P : Placement E} {p q : Piece} {r r' : Nat} {x x' : List Rat} {e : E}
    (hp : p.wf = true) (hq : q.wf = true) (h : p.Reads P r x e) (h' : q.Reads P r' x' e) :
    readOverlap p q = true := by
  simp only [readOverlap, Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne, ne_eq]
  constructor
  · by_cases hl : p.frame.lay = q.frame.lay
    · right
      refine overlaps_of_mem (pos_mem_block hp h) ?_
      rw [hl]
      exact pos_mem_block hq h'
    · exact Or.inl hl
  · by_cases hf : p.frame = q.frame
    · right
      obtain ⟨y, hl, hy, he, hent⟩ := reads_entries hp h
      obtain ⟨y', hl', hy', he', hent'⟩ := reads_entries hq h'
      rw [← hf] at he'
      have hyy : y = y' := P.inj _ _ _ _ _ (he.symm.trans he')
      subst hyy
      rw [List.all_eq_true]
      intro b hb
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hb
      simp only [List.getElem_zipWith]
      have hi' : i < y.length := by
        have : i < min p.readEntries.length q.readEntries.length := by simpa using hi
        simp only [Piece.readEntries, List.length_map, List.length_range] at this
        omega
      have a := hent i hi'
      have b' := hent' i hi'
      have hp1 : i < p.readEntries.length := by simp [Piece.readEntries]; omega
      have hq1 : i < q.readEntries.length := by simp [Piece.readEntries]; omega
      rw [List.getD_eq_getElem _ _ hp1] at a
      rw [List.getD_eq_getElem _ _ hq1] at b'
      exact overlaps_of_mem a b'
    · exact Or.inl hf

theorem shares_of_reads {E : Type} {P : Placement E} {p q : Piece} {r r' : Nat} {x x' : List Rat} {e : E}
    (hp : p.wf = true) (hq : q.wf = true) (h : p.Reads P r x e) (h' : q.Reads P r' x' e) :
    shares p q = true := by
  simp only [shares, Bool.or_eq_true, bne_iff_ne, ne_eq, Bool.and_eq_true]
  by_cases hl : p.frame.lay = q.frame.lay
  · refine Or.inr ⟨overlaps_of_mem (pos_mem_span hp h) ?_, readOverlap_of_reads hp hq h h'⟩
    have := pos_mem_span hq h'
    rwa [← hl] at this
  · exact Or.inl hl

theorem Lineage.wf_piece {L : Lineage} (h : L.wf = true) {s : String} {ps : List Piece} {p : Piece}
    (hm : (s, ps) ∈ L) (hp : p ∈ ps) : p.wf = true := by
  simp only [Lineage.wf, Bool.and_eq_true, List.all_eq_true] at h
  exact h.2 _ hm p hp

theorem getD_set_of_ne {x : List Rat} {k j : Nat} (v : Rat) (h : k ≠ j) : (x.set k v).getD j 0 = x.getD j 0 := by
  simp [List.getD_eq_getElem?_getD, h]

theorem inIv_set_getD {x : List Rat} {k : Nat} {v : Rat} (hv : InIv v whole) :
    InIv ((x.set k v).getD k 0) whole := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_set]
  by_cases hk : k < x.length
  · simpa [hk] using hv
  · simp [hk, InIv, whole]

/-- Reads of an own piece do not depend on a tensor coordinate it does not read along and whose region is whole. -/
theorem reads_set {E : Type} {P : Placement E} {p : Piece} {r : Nat} {x : List Rat} {k : Nat} {v : Rat}
    (hx : InUnit x) (hv : InIv v whole) (hk : k ∉ p.axes)
    (hreg : p.region.getD k whole = whole) (hw : p.wf = true) :
    p.Reads P r (x.set k v) = p.Reads P r x := by
  have hax : ∀ f < p.image.length, ∀ w, p.readsAxis (x.set k v) f w ↔ p.readsAxis x f w := by
    intro f hf w
    have hfa : f < p.axes.length := (wf_unpack hw).2.2.2.2.1 ▸ hf
    have hne : k ≠ p.axes.getD f 0 := fun h =>
      hk (h ▸ (List.getD_eq_getElem _ _ hfa ▸ List.getElem_mem hfa))
    simp only [Piece.readsAxis, getD_set_of_ne v hne]
  have hrg : p.InRegion (x.set k v) ↔ p.InRegion x := by
    refine forall_congr' fun j => imp_congr_right fun hj => ?_
    by_cases hjk : k = j
    · subst hjk
      rw [hreg]
      exact ⟨fun _ => inIv_getD hx _, fun _ => inIv_set_getD hv⟩
    · rw [getD_set_of_ne v hjk]
  funext e
  apply propext
  simp only [Piece.Reads]
  refine and_congr hrg (and_congr Iff.rfl (exists_congr fun y => and_congr_right fun hl =>
    and_congr_right fun _ => and_congr_right fun _ => ?_))
  by_cases hA : p.own = true ∧ p.coupled ≠ .centred
  · simp only [eq_true hA, ↓reduceIte]
    exact forall_congr' fun f => imp_congr_right fun hf => hax f (hl ▸ hf) _
  · simp only [eq_false hA, ↓reduceIte]

theorem Lineage.wf_key {L : Lineage} (h : L.wf = true) {s : String} {ps qs : List Piece} (h1 : (s, ps) ∈ L)
    (h2 : (s, qs) ∈ L) : ps = qs := by
  simp only [Lineage.wf, Bool.and_eq_true, decide_eq_true_eq] at h
  exact congrArg Prod.snd (List.inj_on_of_nodup_map h.1 h1 h2 rfl)

theorem grid_one {ns : List (Option Nat)} {x : List Rat} {j : Nat} (hg : OnGrid ns x) (h : ns.getD j none = some 1) :
    x.getD j 0 = 0 := by
  obtain ⟨i, hi, hx⟩ := hg.2 j 1 h
  obtain rfl : i = 0 := by omega
  rw [hx]
  simp

/-- Coordinates off the axes of a call (extent-one axes included) and off `free` agree. -/
theorem agree_off {ns : List (Option Nat)} {axes free : List Nat} {k : Nat} {x x' : List Rat} (hg : OnGrid ns x)
    (hg' : OnGrid ns x') (hag : ∀ j, j ∉ axes → j ∉ free → x.getD j 0 = x'.getD j 0) :
    ∀ j, j ≠ k → j ∉ (axes.filter fun k => ns.getD k none != some 1).filter (· != k) ++ free →
      x.getD j 0 = x'.getD j 0 := by
  intro j hjk hj
  rw [List.mem_append, not_or] at hj
  by_cases hja : j ∈ axes
  · have : ns.getD j none = some 1 := by
      by_contra hc
      exact hj.1 (List.mem_filter.2 ⟨List.mem_filter.2 ⟨hja, by simpa using hc⟩, by simpa using hjk⟩)
    rw [grid_one hg this, grid_one hg' this]
  · exact hag j hja hj.2

/-- Two grid points inside an interval at most one entry wide coincide. -/
theorem eq_of_spans {r : Iv} {m : Nat} {a b : Rat} (hs : decide (1 < (r.2 - r.1) * m) = false) (ha : InIv a r)
    (hb : InIv b r) {i i' : Nat} (hia : a = i / m) (hib : b = i' / m) : a = b := by
  by_contra hne
  have hm : (0 : Rat) < m := by
    rcases Nat.eq_zero_or_pos m with h0 | h0
    · subst h0
      simp at hia hib
      exact absurd (hia.trans hib.symm) hne
    · exact_mod_cast h0
  have hs' : (r.2 - r.1) * m ≤ 1 := by simpa using hs
  have key : ∀ (a b : Rat) (i i' : Nat), InIv a r → InIv b r → a = i / m → b = i' / m → a < b → False := by
    intro a b i i' ha hb hia hib hab
    have e1 : a * m = i := by rw [hia]; exact div_mul_cancel₀ _ hm.ne'
    have e2 : b * m = i' := by rw [hib]; exact div_mul_cancel₀ _ hm.ne'
    have hlt : (i : Rat) < i' := by rw [← e1, ← e2]; exact mul_lt_mul_of_pos_right hab hm
    have hle : (i : Rat) + 1 ≤ i' := by exact_mod_cast Nat.succ_le_of_lt (by exact_mod_cast hlt)
    have : (b - a) * m < (r.2 - r.1) * m := mul_lt_mul_of_pos_right (by linarith [ha.1, hb.2]) hm
    nlinarith
  rcases lt_or_gt_of_ne hne with h | h
  · exact key a b i i' ha hb hia hib h
  · exact key b a i' i hb ha hib hia h

/-- Reads of an own, uncentred piece along a non-repeated frame axis sit on the line. -/
theorem reads_line {E : Type} {P : Placement E} {p : Piece} {r : Nat} {x : List Rat} {e : E} {k f : Nat}
    (hw : p.wf = true) (hown : p.own = true) (hc : p.coupled ≠ .centred) (hk : k ∉ p.repeats)
    (hf : p.frameAxis k = some f) (h : p.Reads P r x e) :
    ∃ y, e = P.place p.frame r y ∧ y.getD f 0 = (p.line k f).1 * x.getD k 0 + (p.line k f).2 := by
  obtain ⟨-, -, y, hl, hy, he, hrd⟩ := h
  obtain ⟨hk', hfa⟩ := frameAxis_some hf
  have hfy : f < y.length := by rw [hl, ← (wf_unpack hw).2.2.2.2.1]; exact hfa
  simp only [hown, hc, ne_eq, not_false_eq_true, and_self, ↓reduceIte] at hrd
  have := hrd f hfy
  simp only [Piece.readsAxis, hk', hk, ↓reduceIte] at this
  exact ⟨y, he, this⟩

/-- Two own uncentred pieces on one line reading one entry read at one coordinate. -/
theorem coord_eq_of_line {E : Type} {P : Placement E} {p q : Piece} {r r' : Nat} {x x' : List Rat} {e : E}
    {k f : Nat} (hp : p.wf = true) (hq : q.wf = true) (hop : p.own = true) (hoq : q.own = true)
    (hcp : p.coupled ≠ .centred) (hcq : q.coupled ≠ .centred) (hkp : k ∉ p.repeats) (hkq : k ∉ q.repeats)
    (hfp : p.frameAxis k = some f) (hfq : q.frameAxis k = some f) (hframe : p.frame = q.frame)
    (hline : p.line k f = q.line k f) (h : p.Reads P r x e) (h' : q.Reads P r' x' e) :
    x.getD k 0 = x'.getD k 0 := by
  obtain ⟨y, he, hy⟩ := reads_line hp hop hcp hkp hfp h
  obtain ⟨y', he', hy'⟩ := reads_line hq hoq hcq hkq hfq h'
  rw [← hframe] at he'
  have hyy : y = y' := P.inj _ _ _ _ _ (he.symm.trans he')
  subst hyy
  rw [hline] at hy
  have hpos : 0 < (p.line k f).1 := by
    obtain ⟨hr, hi, -, -, haxl, -, hown⟩ := wf_unpack hp
    obtain ⟨hk', hfa⟩ := frameAxis_some hfp
    have hlt := (hown hop).2.1 k (by rw [← hk']; exact List.getD_eq_getElem _ _ hfa ▸ List.getElem_mem hfa)
    exact line_pos (getD_iv_ok hr k) (getD_iv_ok hi f)
  rw [hline] at hpos
  have : (q.line k f).1 * x.getD k 0 = (q.line k f).1 * x'.getD k 0 := by linarith
  exact mul_left_cancel₀ hpos.ne' this

theorem pair_overlap_of_reads {E : Type} {P : Placement E} {p q : Piece} {r r' : Nat} {x x' : List Rat} {e : E}
    {k : Nat} {free : List Nat} {ns : List (Option Nat)} (hp : p.wf = true) (hq : q.wf = true)
    (hlp : p.region.length = ns.length) (hlq : q.region.length = ns.length)
    (hag : ∀ j, j ≠ k → j ∉ free → x.getD j 0 = x'.getD j 0) (hone : oneRead p q k = false)
    (h : p.Reads P r x e) (h' : q.Reads P r' x' e) : pairOverlap p q k free = true := by
  simp only [pairOverlap, Bool.and_eq_true, List.all_eq_true, List.mem_range, Bool.or_eq_true, beq_iff_eq,
    List.contains_iff_mem, hone, Bool.not_false, and_true, lt_inf_iff]
  refine ⟨fun j hj => ?_, readOverlap_of_reads hp hq h h'⟩
  by_cases hjk : j = k
  · exact Or.inl (Or.inl hjk)
  by_cases hjf : j ∈ free
  · exact Or.inl (Or.inr hjf)
  refine Or.inr (overlaps_of_mem (m := x.getD j 0) ?_ ?_)
  · exact h.1 j (by omega)
  · have := h'.1 j (by omega)
    rwa [← hag j hjk hjf] at this

/-- Either the piece spans no more than an entry along `k`, or it is an own uncentred piece reading along `k`. -/
theorem sharedPiece_cases {p : Piece} {k : Nat} {n : Option Nat} (hnn : p.coupled ≠ .normed)
    (hsp : sharedPiece p k n = false) :
    p.spans k n = false ∨
      (p.own = true ∧ p.coupled ≠ .centred ∧ ∃ f, p.frameAxis k = some f ∧ k ∉ p.repeats) := by
  by_cases hs : p.spans k n = true
  · right
    simp only [sharedPiece, hs, Bool.and_true, Bool.or_eq_false_iff, Bool.and_eq_false_iff, bne_eq_false_iff_eq,
      beq_eq_false_iff_ne, ne_eq, Bool.not_eq_eq_eq_not] at hsp
    obtain ⟨⟨h1, h2⟩, h3⟩ := hsp
    have hown : p.own = true := by
      rcases h1 with h1 | h1
      · simpa using h1
      · exact absurd h1 hnn
    refine ⟨hown, h2, ?_⟩
    rcases h3 with h3 | h3
    · simp [hown] at h3
    · cases hf : p.frameAxis k with
      | none => simp [hf] at h3
      | some f =>
        refine ⟨f, rfl, fun hm => ?_⟩
        have := List.contains_iff_mem.2 hm
        rw [h3.2] at this
        exact Bool.false_ne_true this
  · exact Or.inl (by simpa using hs)

theorem eq_of_not_spans {p : Piece} {k : Nat} {n : Option Nat} {ns : List (Option Nat)} {x x' : List Rat}
    (hs : p.spans k n = false) (hn : n = ns.getD k none) (hg : OnGrid ns x) (hg' : OnGrid ns x')
    (ha : InIv (x.getD k 0) (p.region.getD k whole)) (hb : InIv (x'.getD k 0) (p.region.getD k whole)) :
    x.getD k 0 = x'.getD k 0 := by
  cases n with
  | none => simp [Piece.spans] at hs
  | some m =>
    obtain ⟨i, -, hi⟩ := hg.2 k m hn.symm
    obtain ⟨i', -, hi'⟩ := hg'.2 k m hn.symm
    exact eq_of_spans hs ha hb hi hi'

theorem not_mem_of_contains_false {l : List Nat} {a : Nat} (h : l.contains a = false) : a ∉ l := fun hm => by
  have := List.contains_iff_mem.2 hm
  rw [h] at this
  exact Bool.false_ne_true this

/-- One piece cannot read one entry at two grid points differing along `k`. -/
theorem same_piece_false {E : Type} {P : Placement E} {p : Piece} {r r' : Nat} {x x' : List Rat} {e : E}
    {k : Nat} {n : Option Nat} {ns : List (Option Nat)} (hp : p.wf = true) (hsp : sharedPiece p k n = false)
    (hn : n = ns.getD k none) (hk : k < p.region.length) (hg : OnGrid ns x) (hg' : OnGrid ns x')
    (hne : x.getD k 0 ≠ x'.getD k 0) (h : p.Reads P r x e) (h' : p.Reads P r' x' e) : False := by
  rcases sharedPiece_cases h.2.1 hsp with hs | ⟨hown, hc, f, hf, hkr⟩
  · exact hne (eq_of_not_spans hs hn hg hg' (h.1 k hk) (h'.1 k hk))
  · exact hne (coord_eq_of_line hp hp hown hown hc hc hkr hkr hf hf rfl rfl h h')

/-- Two pieces that read one entry at grid points differing along `k` are not `oneRead`. -/
theorem oneRead_false {E : Type} {P : Placement E} {p q : Piece} {r r' : Nat} {x x' : List Rat} {e : E}
    {k : Nat} {n : Option Nat} {ns : List (Option Nat)} (hp : p.wf = true) (hq : q.wf = true)
    (hsp : sharedPiece p k n = false) (hn : n = ns.getD k none) (hk : k < p.region.length)
    (hg : OnGrid ns x) (hg' : OnGrid ns x') (hne : x.getD k 0 ≠ x'.getD k 0) (h : p.Reads P r x e)
    (h' : q.Reads P r' x' e) : oneRead p q k = false := by
  by_contra hone
  rw [Bool.not_eq_false] at hone
  unfold oneRead at hone
  split_ifs at hone with hb
  · simp only [Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hb hone
    rcases sharedPiece_cases h.2.1 hsp with hs | ⟨hown, -⟩
    · refine hne (eq_of_not_spans hs hn hg hg' (h.1 k hk) ?_)
      have := h'.1 k (hone.1 ▸ hk)
      rwa [← hone.1] at this
    · simp [hb.1] at hown
  · cases hf : p.frameAxis k with
    | none => simp [hf] at hone
    | some f =>
      simp only [hf, Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true', bne_iff_ne, ne_eq] at hone
      obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨hop, hoq⟩, hfr⟩, -⟩, hfq⟩, hkp⟩, hkq⟩, hl⟩, hcp⟩, hcq⟩ := hone
      exact hne (coord_eq_of_line hp hq hop hoq hcp hcq (not_mem_of_contains_false hkp)
        (not_mem_of_contains_false hkq) hf hfq hfr hl h h')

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
  have hkA : k ∈ axes.filter (fun k => ns.getD k none != some 1) := List.mem_filter.2 ⟨hk, by simpa using hk1⟩
  simp only [distinct, Bool.or_eq_true, Bool.and_eq_true, List.isEmpty_iff] at h
  rcases h with h0 | ⟨⟨⟨⟨⟨hu, hwf⟩, hlen⟩, hpre⟩, hz⟩, hrep⟩
  · rw [h0] at hkA
    exact absurd hkA List.not_mem_nil
  have hrf := List.all_eq_true.1 hrep k hkA
  simp only [Bool.not_eq_true'] at hrf
  have hn1 : (ns.getD k none != some 1) = true := by simpa using hk1
  unfold repeatedAlong at hrf
  rw [hn1, Bool.true_and, List.any_eq_false] at hrf
  have hno : ∀ s ps, (s, ps) ∈ L → (∀ p ∈ ps, sharedPiece p k (ns.getD k none) = false) ∧
      ∀ p ∈ ps, ∀ q ∈ ps, p ≠ q → pairOverlap p q k
        ((axes.filter fun k => ns.getD k none != some 1).filter (· != k) ++ free) = false := by
    intro s ps hm
    have := hrf (s, ps) hm
    simp only [Bool.or_eq_true, not_or, List.any_eq_true, Bool.and_eq_true, bne_iff_ne, ne_eq, not_exists,
      not_and] at this
    refine ⟨fun p hp => ?_, fun p hp q hq hpq => ?_⟩
    · simpa using this.1 p hp
    · simpa using this.2 p hp q hq hpq
  refine ⟨hu, fun s ps hm hs => ?_, ?_, ?_⟩
  · simp only [Bool.not_eq_true', List.any_eq_false] at hpre
    have := hpre (s, ps) hm
    simp only [List.contains_iff_mem] at this
    exact this (by simpa using hs)
  · rcases hz with hz | hz
    · exact Or.inl hz
    · refine Or.inr fun s ps p hm hp hc => ?_
      have : hasNormed L = true := by
        simp only [hasNormed, List.any_eq_true, beq_iff_eq]
        exact ⟨(s, ps), hm, p, hp, hc⟩
      rw [this] at hz
      exact Bool.false_ne_true hz
  intro E P ρ ρ' x x' hxl hxl' hg hg' hag hne
  have hkl : k < ns.length := by
    by_contra hc
    exact hne (by rw [List.getD_eq_default _ _ (hxl ▸ not_lt.1 hc), List.getD_eq_default _ _ (hxl' ▸ not_lt.1 hc)])
  refine Set.disjoint_left.2 fun d ⟨ps, p, hps, hp, hrp⟩ ⟨qs, q, hqs, hq, hrq⟩ => ?_
  obtain rfl := Lineage.wf_key hwf hps hqs
  obtain ⟨hsh, hpair⟩ := hno _ _ hps
  have hwp := Lineage.wf_piece hwf hps hp
  have hwq := Lineage.wf_piece hwf hps hq
  have hlp : p.region.length = ns.length := by simpa using (List.all_eq_true.1 (List.all_eq_true.1 hlen _ hps) p hp)
  have hlq : q.region.length = ns.length := by simpa using (List.all_eq_true.1 (List.all_eq_true.1 hlen _ hps) q hq)
  by_cases hpq : p = q
  · subst hpq
    exact same_piece_false hwp (hsh p hp) rfl (hlp ▸ hkl) hg hg' hne hrp hrq
  · have hone := oneRead_false hwp hwq (hsh p hp) rfl (hlp ▸ hkl) hg hg' hne hrp hrq
    have := pair_overlap_of_reads hwp hwq hlp hlq (agree_off hg hg' hag) hone hrp hrq
    rw [hpair p hp q hq hpq] at this
    exact Bool.false_ne_true this

/-- Certified copies along `axes`: a nonempty lineage, nothing undetermined, and along each axis every piece is own
    and reads the same entries at every coordinate of it, or reads a frame axis by a repeat whose dim is marked fixed
    (structural: that its size is fixed is the engine's `FDim.fixed`, not modelled). -/
theorem copies_sound {L : Lineage} {axes : List Nat} {undetermined : List String}
    (h : copies L axes undetermined = true) :
    L ≠ [] ∧ undetermined = [] ∧ ∀ k ∈ axes, ∀ s ps p, (s, ps) ∈ L → p ∈ ps → p.own = true ∧
      ((∀ {E : Type} (P : Placement E) r (x : List Rat) v, InUnit x → InIv v whole →
          p.Reads P r (x.set k v) = p.Reads P r x)
        ∨ (k ∈ p.repeats ∧ ∃ f, p.frameAxis k = some f ∧ (p.frame.dims.getD f default).fixed = true)) := by
  simp only [copies, Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true', List.isEmpty_iff] at h
  obtain ⟨⟨⟨hne, hu⟩, hwf⟩, h⟩ := h
  refine ⟨by rintro rfl; simp at hne, hu, fun k hk s ps p hps hp => ?_⟩
  have hc := h k hk _ hps p hp
  simp only [copiesAlong, Bool.and_eq_true, beq_iff_eq] at hc
  obtain ⟨⟨⟨⟨-, hown⟩, -⟩, hreg⟩, hm⟩ := hc
  refine ⟨hown, ?_⟩
  cases hfa : p.frameAxis k with
  | none =>
    rw [hfa] at hm
    refine Or.inl fun {E} P r x v hx hv => ?_
    exact reads_set hx hv (not_mem_of_frameAxis_none hfa) hreg (Lineage.wf_piece hwf hps hp)
  | some f =>
    rw [hfa] at hm
    simp only [Bool.and_eq_true, List.contains_iff_mem] at hm
    exact Or.inr ⟨hm.1, f, rfl, hm.2⟩

/-- Certified disjoint: nothing undetermined, and any two pieces of `a` and `b` reading one draw, at any points and
    rows, are distinct uses of one matrix, certified only `byUses`. -/
theorem disjoint_sound {byUses : Bool} {La Lb : Lineage} {undetermined : List String}
    (h : disjoint byUses La Lb undetermined = true) :
    undetermined = [] ∧ ∀ {E : Type} (P : Placement E) (r r' : Nat) (x x' : List Rat) (d : Draw E) ps qs p q,
      (d.1, ps) ∈ La → (d.1, qs) ∈ Lb → p ∈ ps → q ∈ qs → p.Reads P r x d.2 → q.Reads P r' x' d.2 →
      byUses = true ∧ distinctUses p q = true := by
  simp only [disjoint, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, bne_iff_ne, ne_eq,
    List.isEmpty_iff] at h
  obtain ⟨⟨⟨hu, hwa⟩, hwb⟩, h⟩ := h
  refine ⟨hu, fun P r r' x x' d ps qs p q hps hqs hp hq hrp hrq => ?_⟩
  rcases h _ hps _ hqs with h0 | this
  · exact absurd rfl h0
  rcases this p hp q hq with h1 | h1
  · rw [shares_of_reads (Lineage.wf_piece hwa hps hp) (Lineage.wf_piece hwb hqs hq) hrp hrq] at h1
    simp at h1
  · exact h1

/-- Certified disjoint without distinct uses: the two tensors read no common draw directly, at any points and rows. -/
theorem disjoint_exact {La Lb : Lineage} {undetermined : List String}
    (h : disjoint false La Lb undetermined = true) :
    undetermined = [] ∧ ∀ {E : Type} (P : Placement E) (ρ ρ' : Piece → Nat) (x x' : List Rat),
      Disjoint (La.Reads P ρ x) (Lb.Reads P ρ' x') := by
  refine ⟨(disjoint_sound h).1, fun P ρ ρ' x x' => Set.disjoint_left.2 ?_⟩
  rintro d ⟨ps, p, hps, hp, hrp⟩ ⟨qs, q, hqs, hq, hrq⟩
  exact absurd ((disjoint_sound h).2 P _ _ x x' d ps qs p q hps hqs hp hq hrp hrq).1 Bool.false_ne_true

/-! ### Witnesses: each decision certifies something and refuses something -/

/-- An own read of a width-8 matrix `W` along axis 0, and a broadcast of a scalar `b` along it. -/
def ownW : Lineage :=
  [("W", [⟨⟨[⟨"d", some 8, false⟩], whole, [], []⟩, [whole], [whole], true, none, .none, [0], []⟩])]
def broadcastB : Lineage := [("b", [⟨⟨[], whole, [], []⟩, [whole], [], true, none, .none, [], []⟩])]

example : distinct ownW [some 8] [0] [] false [] [] = true := by decide
example : distinct broadcastB [some 8] [0] [] false [] [] = false := by decide +kernel
example : copies broadcastB [0] [] = true := by decide
example : copies ownW [0] [] = false := by decide +kernel
example : disjoint false ownW broadcastB [] = true := by decide
example : disjoint true ownW ownW [] = false := by decide +kernel

/-! ### Distinct uses: an odd product has mean zero

A use's `via` records its input's parity in each source (`provenance.Parity`, encoded by `tensor_engine/draws.py`):
odd (`true`), mixed (`false`) or, absent, even, under the source's sign flip `σ s`. -/

/-- `f` has the parities `a` records under the sign flips `σ`. -/
def HasParity {Ω : Type*} (σ : String → Ω → Ω) (f : Ω → ℝ) (a : List (String × Bool)) : Prop :=
  ∀ s, ((s, true) ∈ a → ∀ ω, f (σ s ω) = -f ω) ∧ ((s, true) ∉ a → (s, false) ∉ a → ∀ ω, f (σ s ω) = f ω)

/-- An odd product names a source odd in exactly one parity, mixed in neither. -/
theorem oddProduct_source {a b : List (String × Bool)} (h : oddProduct a b = true) : ∃ s,
    ((s, true) ∈ a ↔ (s, true) ∉ b) ∧ (s, false) ∉ a ∧ (s, false) ∉ b := by
  unfold oddProduct at h
  rw [List.any_eq_true] at h
  obtain ⟨⟨s, _⟩, -, hc⟩ := h
  simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, Bool.not_eq_true'] at hc
  obtain ⟨⟨hne, ha⟩, hb⟩ := hc
  simp at hne ha hb
  exact ⟨s, by tauto, ha, hb⟩

/-- Two uses' inputs `f`, `g` of parities `a`, `b` with an odd product (`oddProduct`, what `distinctUses` checks) have
    mixed moment `E[f g] = 0` where each source's flip preserves the law (vacuously 0 where `f g` is not integrable).
    A draw's sign flip does at any width; an own-values flip (`provenance.OWN`, `name~`) only in the width limit.
    Gaussian conditioning gives `(W x)_i`, `(W y)_i` the covariance `(1/n) Σ_j x_j y_j`, whose limit is this moment
    by the law of large numbers (not proved here). -/
theorem integral_mul_eq_zero_of_oddProduct {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    (σ : String → Ω ≃ᵐ Ω) (hσ : ∀ s, MeasurePreserving (σ s) μ μ) {f g : Ω → ℝ} {a b : List (String × Bool)}
    (hf : HasParity (fun s => σ s) f a) (hg : HasParity (fun s => σ s) g b) (h : oddProduct a b = true) :
    ∫ ω, f ω * g ω ∂μ = 0 := by
  obtain ⟨s, hne, hna, hnb⟩ := oddProduct_source h
  have flip : ∀ ω, f (σ s ω) * g (σ s ω) = -(f ω * g ω) := by
    intro ω
    by_cases ha : (s, true) ∈ a
    · rw [(hf s).1 ha, (hg s).2 (hne.1 ha) hnb]
      ring
    · rw [(hf s).2 ha hna, (hg s).1 (by by_contra hb; exact ha (hne.2 hb))]
      ring
  have := (hσ s).integral_comp' (g := fun ω => f ω * g ω)
  simp only [flip, integral_neg] at this
  linarith

/-- The flips: `u` negates, every other source fixes. -/
def flipU (s : String) : ℝ ≃ᵐ ℝ := if s = "u" then MeasurableEquiv.neg ℝ else MeasurableEquiv.refl ℝ

example : (∀ s, MeasurePreserving (flipU s) volume volume) ∧ HasParity (fun s => flipU s) id [("u", true)] ∧
    HasParity (fun s => flipU s) (fun _ => 1) [] ∧ oddProduct [("u", true)] [] = true := by
  refine ⟨fun s => ?_, fun s => ?_, fun s => ?_, by decide⟩
  · unfold flipU
    split_ifs
    · exact Measure.measurePreserving_neg volume
    · exact MeasurePreserving.id volume
  · by_cases hs : s = "u"
    · subst hs
      refine ⟨fun _ ω => ?_, fun h => absurd (by simp) h⟩
      simp [flipU]
    · refine ⟨fun h => absurd h (by simp [hs]), fun _ _ ω => ?_⟩
      simp [flipU, hs]
  · refine ⟨fun h => absurd h (by simp), fun _ _ ω => rfl⟩
/-- Certified fresh: nothing undetermined, and no input (given by the sources its lineage reads) reads `param`. -/
theorem fresh_sound {param : String} {inputs : List Lineage} {undetermined : List String}
    (h : fresh param (inputs.map fun L => L.map Prod.fst) undetermined = true) :
    undetermined = [] ∧ ∀ L ∈ inputs, ∀ {E : Type} (P : Placement E) ρ x (d : Draw E), d ∈ L.Reads P ρ x →
      d.1 ≠ param := by
  simp only [fresh, Bool.and_eq_true, List.all_eq_true, List.isEmpty_iff, List.mem_map, Bool.not_eq_true'] at h
  refine ⟨h.1, fun L hL E P ρ x d hd hp => ?_⟩
  obtain ⟨ps, p, hmem, -, -⟩ := hd
  have := h.2 _ ⟨L, hL, rfl⟩
  rw [← hp] at this
  simp at this
  exact this ps hmem

/-- Functions of disjoint sets of independent draws are independent. -/
theorem indepFun_of_disjoint {Ω ι γ δ : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {β : ι → Type*} [∀ i, MeasurableSpace (β i)] [MeasurableSpace γ] [MeasurableSpace δ]
    {X : (i : ι) → Ω → β i} (hX : iIndepFun X μ) (hm : ∀ i, Measurable (X i)) {S T : Finset ι}
    (hST : Disjoint S T) {f : ((i : S) → β i) → γ} {g : ((i : T) → β i) → δ} (hf : Measurable f)
    (hg : Measurable g) :
    IndepFun (fun ω => f fun i => X i ω) (fun ω => g fun i => X i ω) μ := by
  exact (hX.indepFun_finset S T hST hm).comp hf hg

end TensorEngine.Core.Draws
