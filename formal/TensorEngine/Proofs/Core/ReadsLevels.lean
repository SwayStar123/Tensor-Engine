/- Soundness of the read levels (`Core/Reads.lean`: `Flat.every`, `Map.whole`, `Map.placed`, `leveled`)
   against an op's actual support.

   The model. A tensor's entries are any type, seen through a `View`: the points (a position and a point of each named
   dim's fraction [0, 1), `Entry`) each entry covers, all at its one position. Batch, key and repeated axes stay in the
   entry, unseen: no claim names them. An op's actual support `D o i` (output entry `o` reads input entry `i`: one
   step's dependence, not a nonzero gradient) is what `Declared` relates to an input's `Map`: only `shown` output
   entries read the input (a mask's visible scores; everything for an unmasked map); every read pair relates each
   point of `o` to a point of `i` through the position relation's family, the lag and the features (`passes` dims at
   their own coordinate); and, unless the map is `top` or `unsure`, each shown output entry reads, at every related
   position from the lag on and every point the features relate, an entry agreeing there on the dims the map places
   (`Map.placed`: related, passed or `whole`); a map that `moves` entries between positions and features, only some
   entry where such a position and point exist. An unplaced dim is read at some coordinate, never whole by omission.
   A covering map gives each visible input point an output point where all shown entries read that input
   point. A full EVERY read therefore survives a covering move, including with a hidden batch coordinate.
   An input whose key parts or key relation the map does not track (`keys` part or top) is `unsure`.
   A masked map's read rests on `Shows` per product (`ShowsBy`). From the lag on, each read output entry shares
   its points with a shown read entry of its product
   (`mask_shows`, from the row demand `Reads.demand` and the downstream need, `hneed`, a Python premise). Only an
   identity or prefix map has a lag (`Extents.lagged`).
   A dropout map's support is the eval-mode network's, under the dropout premise Python states.

   A certain read is support. That the gradient there is nonzero needs non-cancellation across paths and generic
   weights, a premise Python states and cites wherever a certain read is used as a nonzero gradient.

   A record's meaning (`Flat.Holds`): every read entry meets the box at a possible position; EVERY (`every`): each
   certain position is read at every point of the box and, with `anyRead`, every point at some position; SOMEWHERE:
   each certain position at some entry and, with `anyRead`, some entry. A blocked read is the union of its blocks, its
   own fields their SOMEWHERE projections.

   The statements: `pullAt_holds`, `pullEventually_holds` (the transfer), `join_holds`, `combine_holds`,
   `seedAt_holds`, `seedEventually_holds` (`ReadsJoin`), `mask_shows` (a masked read's `Shows`).
   Python supplies: the views and supports (the executed ops); `Declared` per input (each `index_map`'s relation,
   lag, features, `passes`, `whole`, `moves`, `covers`, `detached`, `unsure` and shown entries, planted in `tests/plants/`; a
   term's map is `Core/Term.lean`'s, stated past what it proves: `assumptions.TERM_READ_FIELDS`); `Extents` (spans and floors);
   the graph walk. -/
import TensorEngine.Proofs.Core.ReadsMask
import TensorEngine.Proofs.Core.ReadsTransfer

namespace TensorEngine.Core.Reads

set_option linter.dupNamespace false

open private lagRel rotatedMay crossedMap no_crossedMap dim_of_count active_counts noClaims_after_rotation
  noClaims_lagged positions_features_subset lagged_features_subset not_unread_features proven_unread
  rotation_proven_unread positions_ready_dispatch matchingSpans_sound concat_ready_of_extents span_cmp span_exact
  floor_input_cmp id_mapM_eq_map pullFlat_length from TensorEngine.Proofs.Core.ReadsPull
open private holds_top holds_none inParts_merged from TensorEngine.Proofs.Core.ReadsJoin

/-! ### Positions after crossing and moving -/

/-- A position witnessing a lower claim must show and must allow any rotated partner the box uses. -/
private def Source (mp : Map) (out : Flat) (R : Nat → Nat → Prop) (ps : Set Nat) (q : Nat) : Prop :=
  ∃ p ∈ ps, R p q ∧ mp.lag ≤ q ∧ mp.lag ≤ p ∧ RotOk mp out p

private structure PosPack (mp : Map) (xd yd : List String) (out r : Flat) (nOut n : Nat)
    (R : Nat → Nat → Prop) : Prop where
  unread : r.unread = true → r.may = some []
  upper : ∀ ps, PosCovers out nOut ps → ∀ q ∈ posPull (lagRel mp R) ps, r.Possible n q
  certain : ∀ q, r.Certain n q → ∀ ps, PosCovers out nOut ps → Source mp out R ps q
  someRead : r.anyRead = true → r.unread = false → ∀ ps, PosCovers out nOut ps → ∃ q, Source mp out R ps q
  live : r.unread = false → ((∃ q, r.Certain n q) ∨ r.anyRead = true) →
    mp.rel ≠ .top ∧ mp.unsure = false ∧ crossedMap mp xd yd = false ∧ (∀ q, r.Certain n q → mp.moves = false)

/-- Crossing clears both lower claims. Moving clears the position claim and can only drop existence. -/
private theorem after_steps (mp : Map) (xd yd : List String) (p : Flat) (n : Nat) :
    let r := movesStep mp (crossedStep mp xd yd p)
    r.may = p.may ∧ r.unread = p.unread ∧
    (∀ q, r.Certain n q → p.Certain n q) ∧ (r.anyRead = true → p.anyRead = true) ∧
    (r.unread = false → ((∃ q, r.Certain n q) ∨ r.anyRead = true) →
      crossedMap mp xd yd = false ∧ (∀ q, r.Certain n q → mp.moves = false)) := by
  intro r
  have hc : (crossedStep mp xd yd p).unread = p.unread := by
    unfold crossedStep
    split <;> rfl
  have hr : r.unread = p.unread := by
    unfold r movesStep
    split <;> exact hc
  rw [hr]
  simp only [r, movesStep, hc]
  cases hu : p.unread <;> cases hx : crossedMap mp xd yd <;> cases hm : mp.moves <;>
    simp [hu, crossedStep, hx, Flat.Certain]
  exact fun h _ => h

private theorem positions_pack {C : Cmp Id} {x : Input} {outSpan : Span} {yd : List String} {out : Flat}
    {parts : List Span} {alone : Bool} {R : Nat → Nat → Prop} {nOut n : Nat}
    (hOut : out.unread = false) (hd : x.map.detached = false)
    (hraw : ∀ ps, PosCovers out nOut ps →
      PosReady (positions C x.map out x.span outSpan parts alone) n (posPull R ps))
    (hcp : ∀ c, C.atLeast x.span.bound c = true → c ≤ (n : Int))
    (hcf : ∀ c, C.atLeast (x.floor.getD (.const 1)) c = true → c ≤ (n : Int))
    (hlag : ∀ p q, p < nOut → R p q → x.map.lag ≤ q → x.map.lag ≤ p)
    (hrot : x.map.features.any (·.kind == "rotate") = true →
      ∀ p q, p < nOut → R p q → 1 ≤ q → p ≠ 0) :
    PosPack x.map x.dims yd out
      (movesStep x.map (crossedStep x.map x.dims yd (pullPositions C x outSpan out parts alone))) nOut n R := by
  let raw := positions C x.map out x.span outSpan parts alone
  let lag := lagged C raw x.map.lag x.span
  let P := pullPositions C x outSpan out parts alone
  obtain ⟨hm, hu, hcertain, hany, hlive⟩ := after_steps x.map x.dims yd P n
  have pack ps hp := pullPositions_pack (x := x) (R := R) hOut (hraw ps hp) hcp hcf
  have source {ps : Set Nat} (hp : PosCovers out nOut ps) {q : Nat}
      (hq : q ∈ posPull (lagRel x.map R) ps)
      (hs : (x.map.features.any (·.kind == "rotate") && rotatedMay out) = true → 1 ≤ q) :
      Source x.map out R ps q := by
    obtain ⟨p, hp', hr, hl⟩ := hq
    have hb := (hp.upper p hp').1
    exact ⟨p, hp', hr, hl, hlag p q hb hr hl, fun h1 h2 =>
      hrot h2 p q hb hr (hs (by simp [h2, h1]))⟩
  have hun : P.unread = lag.unread := by
    unfold P
    cases hl : lag.unread with
    | true =>
      rw [pullPositions_unread C x outSpan out parts alone hl, proven_unread]
      exact hl
    | false => rw [pullPositions_eq C x outSpan out parts alone hl, rotation_proven_unread, lagStripped_unread hl]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro h
    have hl := hun.symm.trans (hu.symm.trans h)
    have hsub := List.Subset.trans (lagged_features_subset C raw x.map.lag x.span)
      (positions_features_subset C x.map out x.span outSpan parts alone)
    rw [hm]
    unfold P
    rw [pullPositions_unread C x outSpan out parts alone hl, (proven_fields _ _ _).1]
    exact (not_unread_features hsub hOut).mp hl
  · intro ps hp q hq
    obtain ⟨hb, hmay⟩ := (pack ps hp).1 q hq
    exact ⟨hb, fun ks h => hmay ks (hm.symm.trans h)⟩
  · intro q hq ps hp
    obtain ⟨h1, h2⟩ := (pack ps hp).2.1 q (hcertain q hq)
    exact source hp h1 h2
  · intro ha h ps hp
    obtain ⟨q, h1, h2⟩ := (pack ps hp).2.2 (hany ha) (hu.symm.trans h)
    exact ⟨q, source hp h1 h2⟩
  · intro h hl
    have hlag' := hun.symm.trans (hu.symm.trans h)
    have claims (hno : (lagStripped x.map lag).must = some [] ∧
        (lagStripped x.map lag).anyRead = false) : False := by
      have hP : P.must = some [] ∧ P.anyRead = false := by
        unfold P
        rw [pullPositions_eq C x outSpan out parts alone hlag']
        exact noClaims_after_rotation hno.1 hno.2
      rcases hl with ⟨q, hq⟩ | ha
      · have := hcertain q hq
        simp [Flat.Certain, hP.1] at this
      · exact Bool.false_ne_true (hP.2.symm.trans (hany ha))
    have hs : x.map.unsure = false := by
      apply Bool.eq_false_iff.mpr
      intro he
      exact claims (by simp [lagStripped, he])
    refine ⟨?_, hs, hlive h hl⟩
    intro ht
    have htop : raw = TOP := by simp [raw, positions, hOut, hd, ht, pure]
    apply claims
    simp only [lagStripped, hs, Bool.false_eq_true, ite_false, lag, htop]
    exact noClaims_lagged (r := TOP) rfl rfl

/-! ### Choosing a shown output point -/

section
variable {α β : Type} {xd yd : List String} {nOut n : Nat} {vo : View β yd nOut} {vi : View α xd n}
  {out r : Flat} {A : Set β} {shown : β → Prop} {D : β → α → Prop} {mp : Map} {c : Regroup → Nat}
  {R : Nat → Nat → Prop}

/-- At EVERY, the positions of the entries covering a fixed point satisfy the same position bounds. -/
private theorem point_positions (hA : out.Holds vo A) (he : out.every = true)
    {x : String → Rat} (hx : out.InBox yd x) : PosCovers out nOut {p | vo.ReadAt A p x} := by
  have hl := hA.2
  simp only [he, ite_true] at hl
  refine ⟨?_, fun p hp => hl.1 p hp x hx, fun ha hu => hl.2 ha hu x hx⟩
  rintro p ⟨o, ho, x', -, hv⟩
  obtain ⟨e, he, hp, -⟩ := hA.1 o ho
  have hpos : e.1 = p := (vo.at_pos o e he).trans (vo.at_pos o _ hv).symm
  rwa [← hpos]

/-- A property of every meeting point can use the global position set. At EVERY we can instead
    select a single suitable point, up to agreement on output dims. Both witnesses survive masking. -/
private theorem shown_points (hA : out.Holds vo A) (hS : Shows vo A shown mp.lag)
    (hkeys : (out.features.map (·.1)).Nodup) (hv : out.void = false) (P : Nat → (String → Rat) → Prop)
    (h : (∀ x, out.InBox yd x → ∀ p, RotOk mp out p → P p x) ∨
      (out.every = true ∧ ∃ x, out.InBox yd x ∧ ∀ p, RotOk mp out p →
        ∀ x' : String → Rat, (∀ d ∈ yd, x' d = x d) → P p x')) :
    ∃ ps, PosCovers out nOut ps ∧ ∀ p ∈ ps, mp.lag ≤ p → RotOk mp out p →
      ∃ o ∈ A, shown o ∧ ∃ x, vo.V o (p, x) ∧ P p x := by
  have showAt (o : β) (ho : o ∈ A) (p : Nat) (hl : mp.lag ≤ p) (x : String → Rat)
      (hx : vo.V o (p, x)) (hP : P p x) : ∃ o ∈ A, shown o ∧ ∃ x, vo.V o (p, x) ∧ P p x := by
    obtain ⟨b, hb, hs, hV⟩ := hS o ho (hl.trans_eq (vo.at_pos o _ hx)) _ hx
    exact ⟨b, hb, hs, x, hV, hP⟩
  rcases h with hall | ⟨he, x, hx, hp⟩
  · refine ⟨_, posCovers_of_holds hA hkeys hv, ?_⟩
    rintro p ⟨o, ho, rfl⟩ hl hr
    obtain ⟨⟨p, x⟩, hV, -, hb⟩ := hA.1 o ho
    have he : p = vo.pos o := vo.at_pos o _ hV
    subst p
    exact showAt o ho _ hl x hV (hall x hb _ hr)
  · refine ⟨_, point_positions hA he hx, ?_⟩
    rintro p ⟨o, ho, x', hxx, hV⟩ hl hr
    exact showAt o ho p hl x' hV (hp p hr x' hxx)

/-- On a dense map all input coordinates are whole. No link constrains the output point. -/
private theorem dense_links (hd : mp.dense xd yd = true) :
    (∀ d ∈ xd, mp.placed xd yd d = true) ∧
    ∀ p x y, mp.Feat xd yd p x y ∧ mp.Regrouped xd yd c x y := by
  simp only [Map.dense, List.all_eq_true, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq,
    List.contains_iff_mem, List.any_eq_false] at hd
  refine ⟨fun d hd' => ?_, fun p x y => ⟨⟨?_, ?_⟩, ?_⟩⟩
  · obtain ⟨⟨⟨⟨h1, h2⟩, -⟩, -⟩, -⟩ := hd d hd'
    simp [Map.placed, h1, h2]
  · intro f hf
    obtain ⟨hm, hx, -⟩ := active_counts hf
    exact ((hd _ (dim_of_count hx)).1.1.2 f hm rfl).elim
  · intro d hs
    have := (hd d (dim_of_count hs.2.1)).2
    simp [hs.1, hs.2.2.1] at this
  · intro g hg
    have hne : g.inputs ≠ [] := by
      unfold Regroup.inputs
      split <;> simp
    obtain ⟨d, hmem⟩ := List.exists_mem_of_ne_nil _ hne
    have hx := ((fits_spec (regrouped_mem hg).2.1).2.2.1 d hmem).1
    exact ((hd _ (dim_of_count hx)).1.2 g hg hmem).elim

private theorem related_congr {p : Nat} {x x' y : String → Rat} (he : ∀ d ∈ yd, x' d = x d)
    (h : mp.Feat xd yd p x y ∧ mp.Regrouped xd yd c x y) :
    mp.Feat xd yd p x' y ∧ mp.Regrouped xd yd c x' y := by
  refine ⟨feat_congr_out (fun f hf => he _ (dim_of_count (active_counts hf).2.2))
    (fun d hd => he _ (dim_of_count hd.2.2.1)) h.1, fun g hg => ?_⟩
  have hout := (fits_spec (regrouped_mem hg).2.1).2.2.2
  refine (links_congr_out (x := x) ?_).mpr (h.2 g hg)
  intro d hd
  apply he
  apply dim_of_count
  apply (hout d _).1
  simpa only [Regroup.outputs] using hd

/-! ### The two lower guarantees -/

private theorem holds_of_no_claims {A' : Set α} (h : r.Meets vi A') (hc : ∀ q, ¬ r.Certain n q)
    (ha : r.anyRead = true → r.unread = false → False) : r.Holds vi A' := by
  refine ⟨h, ?_⟩
  split <;> exact ⟨fun q hq => (hc q hq).elim, fun h1 h2 => (ha h1 h2).elim⟩

/-- At EVERY each requested input point has a covering set of output positions witnessing it.
    Dense maps may use any read entry. Otherwise the feature and exact regroup inverses select a point. -/
private theorem every_sources (hA : out.Holds vo A) (hS : Shows vo A shown mp.lag)
    (hw : mp.WF) (hkeys : (out.features.map (·.1)).Nodup) (hv : out.void = false)
    (hc : ∀ g ∈ mp.regrouped xd yd, 0 < c g ∧ g.cells ∣ c g ∧ (g.scaled = false → c g = g.cells))
    (hr : r.features = features mp out xd yd ++ (mp.regrouped xd yd).flatMap fun (g : Regroup) => (g.read out).1)
    (hcross : crossedMap mp xd yd = false)
    (he : mp.dense xd yd = true ∨ (out.every = true ∧ (∀ d ∈ xd, mp.placed xd yd d = true)) ∧
      ∀ g ∈ mp.regrouped xd yd, (g.read out).2 = true)
    {y : String → Rat} (hy : r.InBox xd y) :
    (∀ d ∈ xd, mp.placed xd yd d = true) ∧
    ∃ ps, PosCovers out nOut ps ∧ ∀ p ∈ ps, mp.lag ≤ p → RotOk mp out p →
      ∃ o ∈ A, shown o ∧ ∃ x, vo.V o (p, x) ∧ mp.Feat xd yd p x y ∧ mp.Regrouped xd yd c x y := by
  rcases he with hd | ⟨⟨he, hpl⟩, hex⟩
  · obtain ⟨hpl, hlink⟩ := dense_links (c := c) hd
    exact ⟨hpl, shown_points (mp := mp) hA hS hkeys hv _ (Or.inl fun x _ p _ => hlink p x y)⟩
  · obtain ⟨x, hx, hlink⟩ := exists_source hw hkeys hv (no_crossedMap hcross) hc hr hex hy
    refine ⟨hpl, shown_points (mp := mp) hA hS hkeys hv _ (Or.inr ⟨he, x, hx, ?_⟩)⟩
    exact fun p hp _ heq => related_congr heq (hlink p hp)

/-- At SOMEWHERE it suffices to find one related point in the input, including for a moving map. -/
private theorem somewhere_sources (hA : out.Holds vo A) (hS : Shows vo A shown mp.lag)
    (hw : mp.WF) (hkeys : (out.features.map (·.1)).Nodup) (hv : out.void = false)
    (hc : ∀ g ∈ mp.regrouped xd yd, 0 < c g ∧ g.cells ∣ c g ∧ (g.scaled = false → c g = g.cells))
    (hr : r.features = features mp out xd yd ++ (mp.regrouped xd yd).flatMap fun (g : Regroup) => (g.read out).1)
    (hu : r.unread = false) (hl : mp.unlocated out xd yd = false) :
    ∃ ps, PosCovers out nOut ps ∧ ∀ p ∈ ps, mp.lag ≤ p → RotOk mp out p →
      ∃ o ∈ A, shown o ∧ ∃ x, vo.V o (p, x) ∧ ∃ y, (∀ d ∈ xd, 0 ≤ y d ∧ y d < 1) ∧
        mp.Feat xd yd p x y ∧ mp.Regrouped xd yd c x y := by
  apply shown_points (mp := mp) hA hS hkeys hv
  cases he : out.every with
  | false =>
    exact Or.inl fun _ hx _ _ =>
      exists_related_full hw hx.1 (place_in_range hl he hx) fun g hg => (hc g hg).1
  | true =>
    obtain ⟨x, hx, hp⟩ := exists_place_point hw hkeys hv fun _ hf _ => projected_ne hf hr hu
    refine Or.inr ⟨rfl, x, hx, fun p _ x' heq => ?_⟩
    refine exists_related_full hw (fun d hd => ?_) (fun f hf hk => ?_) fun g hg => (hc g hg).1
    · rw [heq d hd]
      exact hx.1 d hd
    · rw [heq _ (dim_of_count (active_counts hf).2.2)]
      exact hp f hf hk

/-- A full read covers every visible point, even when the box lists extra dimensions. -/
private theorem full_readAt (hA : out.Holds vo A) (hf : out.full = true)
    {q : Nat} (hq : q < nOut) {x : String → Rat} (hx : ∀ d ∈ yd, 0 ≤ x d ∧ x d < 1) :
    vo.ReadAt A q x := by
  simp only [Flat.full, Bool.and_eq_true, Option.isNone_iff_eq_none, List.isEmpty_iff, List.all_eq_true,
    beq_iff_eq] at hf
  obtain ⟨⟨⟨he, hm⟩, hmiss⟩, hparts⟩ := hf
  let z (d : String) := if d ∈ yd then x d else 0
  have hz (d : String) : 0 ≤ z d ∧ z d < 1 := by
    unfold z
    split
    · exact hx d ‹_›
    · norm_num
  have hbox : out.InBox yd z := by
    refine ⟨fun d _ => hz d, fun dp hd => ⟨?_, hz dp.1⟩⟩
    rw [← inParts_merged, hparts dp hd]
    exact ⟨(0, 1), by simp, hz dp.1⟩
  have hc : out.Certain nOut q := by simp [Flat.Certain, hq, hm, hmiss]
  obtain ⟨o, ho, x', heq, hv⟩ := (point_positions hA he hbox).lower q hc
  exact ⟨o, ho, x', fun d hd => (heq d hd).trans (ite_eq_left hd), hv⟩

/-- At the output witness for a point, `Shows` selects a shown read entry, so coverage applies to it. -/
private theorem covering_holds {lag : Nat} {anyRead : Bool} (hA : out.Holds vo A)
    (hS : Shows vo A shown lag) (hc : PointCovers xd yd n nOut lag vo.V vi.V shown D)
    (hf : out.full = true) (hex : anyRead = true → ∃ p, p < n) :
    ({ ALL with anyRead } : Flat).Holds vi (readBy D A) := by
  have point (p : Nat) (hp : p < n) (y : String → Rat) (hy : ∀ d ∈ xd, 0 ≤ y d ∧ y d < 1) :
      vi.ReadAt (readBy D A) p y := by
    obtain ⟨q, hq, hl, x, hx, hdep⟩ := hc p hp y hy
    obtain ⟨o, ho, x', heq, hv⟩ := full_readAt hA hf hq hx
    obtain ⟨b, hb, hs, hv'⟩ := hS o ho (hl.trans_eq (vo.at_pos o _ hv)) _ hv
    obtain ⟨i, hi, y', hy', hi'⟩ := hdep b hs x' heq hv'
    exact ⟨i, ⟨b, hb, hi⟩, y', hy', hi'⟩
  refine ⟨fun i _ => ?_, ?_⟩
  · obtain ⟨e, he⟩ := vi.some_point i
    obtain ⟨hp, hy⟩ := vi.in_range i e he
    exact ⟨e, he, ⟨hp, by simp [ALL]⟩, hy, by simp [ALL]⟩
  · simp only [ALL, ite_true]
    refine ⟨fun p hp y hy => point p hp.1 y hy.1, ?_⟩
    intro ha _ y hy
    obtain ⟨p, hp⟩ := hex ha
    exact ⟨p, point p hp y hy.1⟩

/-- Transfer a position claim to support at the level selected by `leveled`. -/
private theorem leveled_holds (hA : out.Holds vo A) (hS : Shows vo A shown mp.lag)
    (hw : mp.WF) (hkeys : (out.features.map (·.1)).Nodup) (hv : out.void = false)
    (hc : ∀ g ∈ mp.regrouped xd yd, 0 < c g ∧ g.cells ∣ c g ∧ (g.scaled = false → c g = g.cells))
    (hcover : mp.covers = true → PointCovers xd yd n nOut mp.lag vo.V vi.V shown D)
    (hpos : PosPack mp xd yd out r nOut n R)
    (hdu : ∀ o i, D o i → ∀ eo, vo.V o eo → ∃ ei, vi.V i ei ∧ R eo.1 ei.1 ∧ mp.lag ≤ ei.1 ∧
      mp.Feat xd yd eo.1 eo.2 ei.2 ∧ mp.Regrouped xd yd c eo.2 ei.2)
    (hdl : mp.rel ≠ .top → mp.unsure = false → ∀ o, shown o → ∀ eo, vo.V o eo →
      if mp.moves then (∃ q y, R eo.1 q ∧ mp.lag ≤ q ∧ (∀ d ∈ xd, 0 ≤ y d ∧ y d < 1) ∧
        mp.Feat xd yd eo.1 eo.2 y ∧ mp.Regrouped xd yd c eo.2 y) → ∃ i, D o i else
        ∀ q, R eo.1 q → mp.lag ≤ q → ∀ y, (∀ d ∈ xd, 0 ≤ y d ∧ y d < 1) →
          mp.Feat xd yd eo.1 eo.2 y → mp.Regrouped xd yd c eo.2 y →
          ∃ i, D o i ∧ ∃ y', vi.V i (q, y') ∧ ∀ d ∈ xd, mp.placed xd yd d = true → y' d = y d) :
    (leveled mp out r xd yd).Holds vi (readBy D A) := by
  let b := { r with features := features mp out xd yd ++
    (mp.regrouped xd yd).flatMap fun (g : Regroup) => (g.read out).1 }
  have global := posCovers_of_holds hA hkeys hv
  have meet : b.Meets vi (readBy D A) := by
    rintro i ⟨o, ho, hd⟩
    obtain ⟨eo, he, hp, hx⟩ := hA.1 o ho
    obtain ⟨ei, hi, hR, hq, hf, hg⟩ := hdu o i hd eo he
    exact ⟨ei, hi, hpos.upper _ global _ ⟨eo.1, ⟨o, ho, (vo.at_pos o _ he).symm⟩, hR, hq⟩,
      box_upper hw hc rfl hp hx (vi.in_range i ei hi).2 hf hg⟩
  unfold leveled
  split
  · rename_i hu
    have impossible (q : Nat) (hq : r.Possible n q) : False := by
      obtain ⟨_, hk, -⟩ := hq.2 [] (hpos.unread hu)
      exact List.not_mem_nil hk
    apply holds_of_no_claims
    · intro i hi
      obtain ⟨e, -, hp, -⟩ := meet i hi
      exact (impossible _ hp).elim
    · intro q hq
      obtain ⟨p, hp, hr, hl, -⟩ := hpos.certain q hq _ global
      exact impossible q (hpos.upper _ global _ ⟨p, hp, hr, hl⟩)
    · exact fun _ h => Bool.false_ne_true (h.symm.trans hu)
  rename_i h
  have hu := Bool.eq_false_iff.mpr h
  split
  · rename_i hfull
    simp only [Bool.and_eq_true] at hfull
    apply covering_holds hA hS (hcover hfull.1.2) hfull.2
    intro ha
    obtain ⟨q, p, hp, hr, hl, -⟩ := hpos.someRead ha hu _ global
    exact ⟨q, (hpos.upper _ global q ⟨p, hp, hr, hl⟩).1⟩
  dsimp only
  split
  · exact holds_of_no_claims meet (by simp [Flat.Certain]) (by simp)
  rename_i hclear
  have hloc : b.unread = false ∧ mp.unlocated out xd yd = false :=
    Bool.or_eq_false_iff.mp (Bool.eq_false_iff.mpr hclear)
  by_cases claims : (∃ q, r.Certain n q) ∨ r.anyRead = true
  · obtain ⟨ht, hs, hcross, hmove⟩ := hpos.live hu claims
    have lower := hdl ht hs
    refine ⟨meet, ?_⟩
    split
    · rename_i he
      simp only [Bool.and_eq_true, Bool.not_eq_true', Bool.or_eq_true, List.all_eq_true] at he
      have atPoint (y : String → Rat) (hy : b.InBox xd y) :
          ∃ ps, PosCovers out nOut ps ∧ ∀ q, Source mp out R ps q → vi.ReadAt (readBy D A) q y := by
        obtain ⟨hpl, ps, hp, hsrc⟩ := every_sources hA hS hw hkeys hv hc rfl hcross he.2 hy
        refine ⟨ps, hp, ?_⟩
        rintro q ⟨p, hmem, hR, hl, hlp, hr⟩
        obtain ⟨o, ho, hsh, x, hV, hf, hg⟩ := hsrc p hmem hlp hr
        have hread := lower o hsh _ hV
        simp only [he.1, Bool.false_eq_true, ite_false] at hread
        obtain ⟨i, hi, y', hvi, heq⟩ := hread q hR hl y hy.1 hf hg
        exact ⟨i, ⟨o, ho, hi⟩, y', fun d hd => heq d hd (hpl d hd), hvi⟩
      constructor
      · intro q hq y hy
        obtain ⟨ps, hp, hs⟩ := atPoint y hy
        exact hs q (hpos.certain q hq ps hp)
      · intro ha _ y hy
        obtain ⟨ps, hp, hs⟩ := atPoint y hy
        obtain ⟨q, hq⟩ := hpos.someRead ha hu ps hp
        exact ⟨q, hs q hq⟩
    · obtain ⟨ps, hp, hsrc⟩ := somewhere_sources hA hS hw hkeys hv hc rfl hloc.1 hloc.2
      have someAt (q : Nat) (hq : Source mp out R ps q) :
          ∃ i ∈ readBy D A, mp.moves = false → vi.pos i = q := by
        obtain ⟨p, hmem, hR, hl, hlp, hr⟩ := hq
        obtain ⟨o, ho, hsh, x, hV, y, hy, hf, hg⟩ := hsrc p hmem hlp hr
        have hread := lower o hsh _ hV
        split at hread
        · rename_i hm
          obtain ⟨i, hi⟩ := hread ⟨q, y, hR, hl, hy, hf, hg⟩
          exact ⟨i, ⟨o, ho, hi⟩, by simp [hm]⟩
        · obtain ⟨i, hi, y', hvi, -⟩ := hread q hR hl y hy hf hg
          exact ⟨i, ⟨o, ho, hi⟩, fun _ => (vi.at_pos i _ hvi).symm⟩
      constructor
      · intro q hq
        obtain ⟨i, hi, hpi⟩ := someAt q (hpos.certain q hq ps hp)
        exact ⟨i, hi, hpi (hmove q hq)⟩
      · intro ha _
        obtain ⟨q, hq⟩ := hpos.someRead ha hu ps hp
        obtain ⟨i, hi, -⟩ := someAt q hq
        exact ⟨i, hi⟩
  · exact holds_of_no_claims meet (fun q hq => claims (.inl ⟨q, hq⟩)) (fun ha _ => claims (.inr ha))

/-! ### The transfer through one input -/

private theorem ofFlat_holds {s : Flat} {B : Set α} : (Reads.ofFlat s).Holds vi B ↔ s.Holds vi B := Iff.rfl

private theorem detached_none (C : Cmp Id) (x : Input) (outSpan : Span) (yd : List String) (out : Flat)
    (parts : List Span) (alone : Bool) (hd : x.map.detached = true) :
    pullOne C x outSpan yd out parts alone = NONE := by
  have he : positions C x.map out x.span outSpan parts alone = NONE := by simp [positions, hd, pure]
  have hl : lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span = NONE := by
    rw [he]
    simp [lagged, NONE, Flat.unread, pure]
  unfold pullOne
  rw [pullPositions_unread C x outSpan out parts alone (congrArg Flat.unread hl), hl]
  simp [proven, NONE, pure, movesStep, crossedStep, Flat.unread, leveled]

private theorem pullFlat_holds {ev : Bool} {fl : Floors} {ins : List Input} {outSpan : Span} {sh : Shape}
    {ns : List Nat} (hF : AtLeast fl sh.ρ) (hx : Extents sh ins outSpan ns nOut)
    (hA : out.Holds vo A) {j : Nat} (hj : j < ins.length)
    (v : View α ins[j].dims (ns[j]'(by rwa [hx.length])))
    (hD : Declared ins ns nOut yd j vo.V v.V shown D) (hS : Shows vo A shown ins[j].map.lag) :
    (Reads.ofFlat ((pullFlat (floorCmp ev fl) ins outSpan yd out).getD j NONE)).Holds v (readBy D A) := by
  let C := floorCmp ev fl
  let x := ins[j]
  have hj' : j < ns.length := by rwa [hx.length]
  let m := ns[j]
  by_cases hrep : out.repeats = true
  · have he : (pullFlat C ins outSpan yd out).getD j NONE = TOP := by
      simp only [pullFlat, hrep, ite_true, pure, List.getD_eq_getElem?_getD,
        List.getElem?_map, List.getElem?_eq_getElem hj, Option.map_some, Option.getD_some]
    rw [he]
    apply holds_top
    intro i _
    obtain ⟨e, he⟩ := v.some_point i
    exact ⟨e, he, v.in_range i e he⟩
  by_cases hvoid : out.void = true
  · have he : (pullFlat C ins outSpan yd out).getD j NONE = NONE := by
      simp only [pullFlat, hrep, ite_true, Bool.false_eq_true, ite_false, hvoid, pure, List.getD_eq_getElem?_getD,
        List.getElem?_map, List.getElem?_eq_getElem hj, Option.map_some, Option.getD_some]
    have empty : readBy D ∅ = ∅ := by
      ext
      simp [readBy]
    rw [he, meets_void_empty hvoid hA.1, empty]
    exact holds_none
  have hn := Bool.eq_false_iff.mpr hrep
  have hv := Bool.eq_false_iff.mpr hvoid
  rw [pullFlat_getD_one C ins outSpan yd out hn hv j hj]
  have ha := hD x (List.getElem?_eq_getElem hj) m (List.getElem?_eq_getElem hj')
  split at ha
  · rename_i hdet
    have he : readBy D A = ∅ := by
      apply Set.eq_empty_iff_forall_notMem.mpr
      rintro i ⟨o, -, h⟩
      exact ha o i h
    rw [he, detached_none C _ _ _ _ _ _ hdet]
    exact holds_none
  rename_i hdet
  obtain ⟨-, hcover, c, hc, R, hb, hFam, hdu, hdl⟩ := ha
  have hkeys : (out.features.map (·.1)).Nodup := by simpa [Flat.repeats] using hn
  have ho : out.unread = false := (Bool.or_eq_false_iff.mp hv).1
  have hw := hx.wf j hj
  have hspan := hx.span j hj
  have hCmp (k : Int) (h : C.atLeast x.span.bound k = true) : k ≤ (m : Int) :=
    span_cmp hF hspan.1 hspan.2 h
  have hEx (k : Int) (h : x.span.exact = some k) : k = (m : Int) := span_exact hspan.1 h
  rw [ofFlat_holds]
  unfold pullOne
  refine leveled_holds hA hS hw hkeys hv hc hcover ?_ hdu hdl
  refine positions_pack ho (Bool.eq_false_iff.mpr hdet) ?_ hCmp (floor_input_cmp hF hx hj)
    (fun _ _ hp hr hl => lag_le_output hx hj hFam hp hr hl) ?_
  · intro ps hp
    refine positions_ready_dispatch (Bool.eq_false_iff.mpr hdet) ho hp hb hFam hCmp hEx ?_
      (fun _ h => concat_ready_of_extents hF hx h hp)
    intro hf hr hm
    refine matchingSpans_sound (ev := ev) (R := R) (fun a b h => CExpr.beq_eq a b h) hF hx hj hf hr ?_ hm
    have hf' : (x.span == .free) = false := hf
    simpa only [hf', Bool.false_and, Bool.false_eq_true, ite_false] using hFam
  · intro hrot p q hp hr hq
    obtain ⟨f, hf, hk⟩ := List.any_eq_true.mp hrot
    have he : x.map.rel = .identity := hw.2.2.2 f hf (beq_iff_eq.mp hk)
    have hrel : Rel.Pos .identity ns m nOut R := by
      split at hFam
      · exact Or.inr hFam
      · rw [he] at hFam
        exact hFam
    exact rotation_positive_output hrel hp hq hr

/-! ### Joins of separately pulled blocks -/

private theorem readBy_cons (D : β → α → Prop) (B : Set β) (Bs : List (Set β)) :
    readBy D {o | ∃ E ∈ B :: Bs, o ∈ E} = readBy D B ∪ readBy D {o | ∃ E ∈ Bs, o ∈ E} := by
  ext i
  constructor
  · rintro ⟨o, ⟨E, hE, ho⟩, hd⟩
    rcases List.mem_cons.mp hE with rfl | hE
    · exact Or.inl ⟨o, ho, hd⟩
    · exact Or.inr ⟨o, ⟨E, hE, ho⟩, hd⟩
  · rintro (⟨o, ho, hd⟩ | ⟨o, ⟨E, hE, ho⟩, hd⟩)
    · exact ⟨o, ⟨B, List.mem_cons_self, ho⟩, hd⟩
    · exact ⟨o, ⟨E, List.mem_cons_of_mem _ hE, ho⟩, hd⟩

private theorem join_blocks_holds {fs : List Flat} {As : List (Set β)}
    (hh : List.Forall₂ (fun f B => (Reads.ofFlat f).Holds vi (readBy D B)) fs As) :
    (match fs with
    | [] => Reads.ofFlat NONE
    | r :: rs => rs.foldl (fun acc f => join acc (Reads.ofFlat f)) (Reads.ofFlat r)).Holds
      vi (readBy D {o | ∃ B ∈ As, o ∈ B}) := by
  have empty : readBy D {o | ∃ B ∈ ([] : List (Set β)), o ∈ B} = ∅ := by
    ext
    simp [readBy]
  cases hh with
  | nil =>
    rw [empty]
    exact holds_none
  | cons hf hs =>
    rw [readBy_cons]
    have fold {gs : List Flat} {Bs : List (Set β)}
        (hg : List.Forall₂ (fun f B => (Reads.ofFlat f).Holds vi (readBy D B)) gs Bs)
        {s : Reads} {E : Set α} (he : s.Holds vi E) :
        (gs.foldl (fun acc f => join acc (Reads.ofFlat f)) s).Holds vi (E ∪ readBy D {o | ∃ B ∈ Bs, o ∈ B}) := by
      induction hg generalizing s E with
      | nil =>
        rw [empty, Set.union_empty]
        exact he
      | cons h _ ih =>
        rw [List.foldl_cons, readBy_cons, ← Set.union_assoc]
        exact ih (join_holds he h)
    exact fold hs hf

end

/-- The transfer at floors `fl`, at every shape whose free counts are at least their floors: what it says input `j`
    is read at holds of the entries the op's actual support reads for any read entries `out` describes, each of its
    products showing from the map's lag on (`ShowsBy`; a lag only on an identity or prefix map, `Extents.lagged`, so
    an input position from the lag on is read only by output positions from it on). -/
theorem pullAt_holds {ev : Bool} {fl : Floors} {ins : List Input} {outSpan : Span} {yDims : List String}
    {out : Reads} {sh : Shape} (hF : AtLeast fl sh.ρ) {ns : List Nat} {nOut : Nat}
    (hx : Extents sh ins outSpan ns nOut) {β : Type} (vo : View β yDims nOut) {A : Set β} (hA : out.Holds vo A)
    (j : Nat) (h : j < ins.length) {α : Type} (vi : View α ins[j].dims (ns[j]'(by rw [hx.length]; exact h)))
    {shown : β → Prop} {D : β → α → Prop} (hD : Declared ins ns nOut yDims j vo.V vi.V shown D)
    (hS : ShowsBy out vo A shown ins[j].map.lag) :
    ∃ r, (pullAt ev fl ins outSpan yDims out)[j]? = some r ∧ r.Holds vi (readBy D A) := by
  have hj : j < (pullAt ev fl ins outSpan yDims out).length := by rwa [pullAt_length]
  refine ⟨_, List.getElem?_eq_getElem hj, ?_⟩
  by_cases h0 : out.blocks = []
  · simp only [Reads.Holds, ShowsBy, h0, ite_true] at hA hS
    have hf := pullFlat_holds (ev := ev) hF hx hA h vi hD hS
    have hlen : j < (pullFlat (floorCmp ev fl) ins outSpan yDims out.toFlat).length := by
      rwa [pullFlat_length]
    simpa [pullAt, pull, h0, pure, bind, Id.run, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem hlen] using hf
  · simp only [ShowsBy, h0, ite_false] at hS
    obtain ⟨As, he, hs⟩ := hS
    have hh : List.Forall₂ (fun f B => (Reads.ofFlat f).Holds vi (readBy D B))
        (out.blocks.map fun f => (pullFlat (floorCmp ev fl) ins outSpan yDims f).getD j NONE) As := by
      apply List.forall₂_map_left_iff.mpr
      exact hs.imp fun _ _ hb => pullFlat_holds hF hx hb.1 h vi hD hb.2
    have hemp : out.blocks.isEmpty = false := by simpa [List.isEmpty_iff] using h0
    rw [he]
    simp only [pullAt, pull, hemp, Bool.false_eq_true, ite_false, id_mapM_eq_map, pure, bind,
      Id.run, List.getElem_map, List.getElem_range, List.map_map, Function.comp_def]
    exact join_blocks_holds hh

/-- The eventual transfer, at every shape whose free counts are at least the floors its thresholds propose. -/
theorem pullEventually_holds {ins : List Input} {outSpan : Span} {yDims : List String} {out : Reads} {sh : Shape}
    (hF : AtLeast (floorsOf (pullEventually ins outSpan yDims out).2) sh.ρ) {ns : List Nat} {nOut : Nat}
    (hx : Extents sh ins outSpan ns nOut) {β : Type} (vo : View β yDims nOut) {A : Set β} (hA : out.Holds vo A)
    (j : Nat) (h : j < ins.length) {α : Type} (vi : View α ins[j].dims (ns[j]'(by rw [hx.length]; exact h)))
    {shown : β → Prop} {D : β → α → Prop} (hD : Declared ins ns nOut yDims j vo.V vi.V shown D)
    (hS : ShowsBy out vo A shown ins[j].map.lag) :
    ∃ r, (pullEventually ins outSpan yDims out).1[j]? = some r ∧ r.Holds vi (readBy D A) := by
  exact pullAt_holds (ev := true) hF hx vo hA j h vi hD hS

/-- A masked map's `Shows` from the row demand (`Reads.demand`): where `demand` places the lag, every row from it on
    realizes its rows' facts with `count q` shown entries at each point (`RealizesRow`), and the downstream need puts a
    shown read entry at each point of a read row holding one, the read output entries show from the lag on. -/
theorem mask_shows {use : Use} {x y : Rows} {ds : List Need} {others : List (Option Nat × Bool)}
    {key inherited full uniform : Bool} {lag : Nat} {act sep other : Prop}
    (h : (demand use x y ds others key inherited full uniform).2.2 = some lag) (edge : onScore use x y)
    {β : Type} {yDims : List String} {nOut : Nat} (vo : View β yDims nOut) {A : Set β} {shown : β → Prop}
    (count : Nat → Nat) (hrow : ∀ q, lag ≤ q → RealizesRow (scoreRow use x y) q (count q) act sep)
    (ho : (some 0, true) ∈ others → other)
    (hneed : ∀ o ∈ A, 1 ≤ count (vo.pos o) → ∀ e, vo.V o e → ∃ o' ∈ A, shown o' ∧ vo.V o' e) :
    Shows vo A shown lag := by
  intro b hb hl e he
  obtain ⟨_, _, hs⟩ := demand_sound h edge (hrow (vo.pos b) hl) ho hl
  have hone : 1 ≤ count (vo.pos b) := by
    simp only [sends] at hs
    cases use with
    | stop => exact hs.elim
    | whole values => exact hs.1
    | sink =>
      obtain ⟨hne, hd⟩ := hs
      obtain ⟨d, hd'⟩ := List.exists_mem_of_ne_nil _ hne
      exact (hd d hd').2
    | normalize =>
      obtain ⟨hne, hd⟩ := hs
      obtain ⟨d, hd'⟩ := List.exists_mem_of_ne_nil _ hne
      exact Nat.le_trans (by decide) (hd d hd').2.1
    | part =>
      obtain ⟨hne, hd⟩ := hs
      obtain ⟨d, hd'⟩ := List.exists_mem_of_ne_nil _ hne
      exact (hd d hd').1
    | pass | mask | seed =>
      all_goals
        obtain ⟨hne, hd⟩ := hs
        obtain ⟨d, hd'⟩ := List.exists_mem_of_ne_nil _ hne
        have := hd d hd'
        cases d <;> simp only [supported] at this
        all_goals first | exact this | exact Nat.le_trans (by decide) this.1
  exact hneed b hb hone e he

end TensorEngine.Core.Reads
