/- Preparation for the transfer theorems (`ReadsLevels.lean`): the per-input decomposition of `pullFlat` and the
   position sets and feature points related by an input map. -/
import TensorEngine.Proofs.Core.ReadsRegroup

namespace TensorEngine.Core.Reads

open private positions_features_subset not_unread_features lagged_features_subset projectedParts projectPlace active_projected outFeatureParts clip_parts_iff outFeatureParts_of_box merged_positive id_mapM_eq_map outFeatureParts_exists box_of_outFeatureParts rotatedMay lagRel rotateWrite clearPositions lagged_section_ready rotation_proven_unread proven_unread crossedMap no_crossedMap active_counts dim_of_count nodup_key_unique from TensorEngine.Proofs.Core.ReadsPull
open private meets_unread_empty holds_top holds_none lookup_featDict_of_mem lookup_featDict_mem inParts_merged from TensorEngine.Proofs.Core.ReadsJoin

/-- The position, lag, uncertainty, rotation and existence steps for one input of `pullFlat`. -/
def pullPositions (C : Cmp Id) (x : Input) (outSpan : Span) (out : Flat) (parts : List Span) (alone : Bool) : Flat :=
  Id.run do
    let mp := x.map
    let mut reads ← lagged C (← positions C mp out x.span outSpan parts alone) mp.lag x.span
    if mp.unsure && !reads.unread then reads := ⟨some [], reads.may, false, [], [], true⟩
    let rotated := rotatedMay out
    if !reads.unread && mp.features.any (·.kind == "rotate") && rotated then
      let l ← lagged C reads 1 x.span
      reads := { reads with must := l.must, anyRead := l.anyRead, missing := l.missing }
    reads ← proven C reads x.floor
    return reads

/-- Positions of an output read: the positions some read entry sits at. -/
def posSet {β : Type} {yDims : List String} {nOut : Nat} (vo : View β yDims nOut) (A : Set β) : Set Nat :=
  {p | ∃ a ∈ A, vo.pos a = p}

theorem posCovers_of_holds {out : Flat} {β : Type} {yDims : List String} {nOut : Nat} {vo : View β yDims nOut}
    {A : Set β} (hA : out.Holds vo A) (hkeys : (out.features.map (·.1)).Nodup) (hv : out.void = false) :
    PosCovers out nOut (posSet vo A) := by
  have hbox : ∃ y, out.InBox yDims y := by
    refine ⟨fun d => Classical.choose (outFeatureParts_exists hv d), box_of_outFeatureParts hkeys fun d => ?_⟩
    exact Classical.choose_spec (outFeatureParts_exists hv d)
  obtain ⟨y, hy⟩ := hbox
  have hev : out.every = true ∨ out.every = false := by cases out.every <;> simp
  refine ⟨?_, ?_, ?_⟩
  · rintro p ⟨a, ha, rfl⟩
    obtain ⟨e, he, hp, -⟩ := hA.1 a ha
    rw [← vo.at_pos a e he]
    exact hp
  · intro p hp
    rcases hev with h | h
    · have hl := hA.2
      simp only [h, ite_true] at hl
      obtain ⟨a, ha, y', -, hV⟩ := hl.1 p hp y hy
      exact ⟨a, ha, (vo.at_pos a _ hV).symm⟩
    · have hl := hA.2
      simp only [h, Bool.false_eq_true, ite_false] at hl
      exact hl.1 p hp
  · intro hany hu
    rcases hev with h | h
    · have hl := hA.2
      simp only [h, ite_true] at hl
      obtain ⟨q, a, ha, y', -, hV⟩ := hl.2 hany hu y hy
      exact ⟨q, a, ha, (vo.at_pos a _ hV).symm⟩
    · have hl := hA.2
      simp only [h, Bool.false_eq_true, ite_false] at hl
      obtain ⟨a, ha⟩ := hl.2 hany hu
      exact ⟨vo.pos a, a, ha, rfl⟩


/-- The read after the lag, with its uncertainty stripped where the map is unsure. -/
def lagStripped (mp : Map) (lag : Flat) : Flat :=
  if mp.unsure then ⟨some [], lag.may, false, [], [], true⟩ else lag

theorem lagStripped_unread {mp : Map} {lag : Flat} (hu : lag.unread = false) : (lagStripped mp lag).unread = false := by
  have hm : (lag.may == some []) = false := by
    unfold Flat.unread at hu
    cases ha : (lag.may == some []) <;> simp_all
  unfold lagStripped
  split
  · simp only [Flat.unread, hm, List.any_nil, Bool.or_false]
  · exact hu

theorem pullPositions_eq (C : Cmp Id) (x : Input) (outSpan : Span) (out : Flat) (parts : List Span) (alone : Bool)
    (hu : (lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span).unread = false) :
    pullPositions C x outSpan out parts alone =
      proven C (rotateWrite C x.span (x.map.features.any (·.kind == "rotate") && rotatedMay out)
        (lagStripped x.map (lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span))) x.floor := by
  unfold pullPositions
  simp only [Id.run, bind]
  generalize lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span = lag at hu ⊢
  have hun := lagStripped_unread (mp := x.map) hu
  have hm : (lag.may == some []) = false := by
    unfold Flat.unread at hu
    cases ha : (lag.may == some []) <;> simp_all
  have hs : (⟨some [], lag.may, false, [], [], true⟩ : Flat).unread = false := by
    simp only [Flat.unread, hm, List.any_nil, Bool.or_false]
  cases hs : x.map.unsure <;> cases hf : x.map.features.any (·.kind == "rotate") <;>
    cases hr : rotatedMay out <;> simp_all [lagStripped, rotateWrite]


/-- The positions `pullFlat` reads of an input before its features and levels: possible wherever the output read's
    positions relate and the lag allows, and certain only at related positions (past the rotation's position 0). -/
theorem pullPositions_cover {C : Cmp Id} {x : Input} {outSpan : Span} {out : Flat} {parts : List Span} {alone : Bool}
    {R : Nat → Nat → Prop} {ps : Set Nat} {n : Nat}
    (hu : (lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span).unread = false)
    (hlag : PosReady (lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span) n
      (posPull (lagRel x.map R) ps))
    (hcp : ∀ c, C.atLeast x.span.bound c = true → c ≤ (n : Int))
    (hcf : ∀ c, C.atLeast (x.floor.getD (.const 1)) c = true → c ≤ (n : Int)) :
    (∀ q ∈ posPull (lagRel x.map R) ps, (pullPositions C x outSpan out parts alone).Possible n q) ∧
      PosCovers (pullPositions C x outSpan out parts alone) n
        {q | q ∈ posPull (lagRel x.map R) ps ∧
          ((x.map.features.any (·.kind == "rotate") && rotatedMay out) = true → 1 ≤ q)} := by
  rw [pullPositions_eq C x outSpan out parts alone hu]
  have hun := lagStripped_unread (mp := x.map) hu
  refine rotation_proven_positions (flag := x.map.features.any (·.kind == "rotate") && rotatedMay out) ?_ hun hcp hcf
  unfold lagStripped
  split
  · exact ⟨hlag.upper, by simp [Flat.Certain], by simp⟩
  · exact hlag


/-- The input coordinate a feature relates to the output coordinate `v`. -/
def featVal (f : Feature) (v : Rat) : Rat :=
  if f.kind = "place" then (v - f.lo) / (f.hi - f.lo)
  else if f.kind = "prefix" then 0
  else if f.kind = "rotate" then v
  else f.lo + v * (f.hi - f.lo)

theorem featVal_links {f : Feature} (hΔ : f.lo < f.hi) {p : Nat} {x y : String → Rat}
    (h : y f.inDim = featVal f (x f.outDim)) (hx0 : 0 ≤ x f.outDim) : f.Links p x y := by
  unfold featVal at h
  unfold Feature.Links
  by_cases h1 : f.kind = "place"
  · simp only [h1, ite_true] at h ⊢
    rw [h, div_mul_cancel₀ _ (sub_pos.mpr hΔ).ne']
    ring
  by_cases h2 : f.kind = "prefix"
  · simp only [h2, ite_true] at h ⊢
    rw [h]; exact hx0
  by_cases h3 : f.kind = "rotate"
  · simp only [h3, ite_true] at h ⊢
    exact Or.inl h
  · simp only [h1, h2, h3, ite_false] at h ⊢
    exact h

theorem featVal_unit {f : Feature} (hb : 0 ≤ f.lo ∧ f.lo < f.hi ∧ f.hi ≤ 1) {v : Rat} (h0 : 0 ≤ v) (h1 : v < 1)
    (hplace : f.kind = "place" → f.lo ≤ v ∧ v < f.hi) : 0 ≤ featVal f v ∧ featVal f v < 1 := by
  obtain ⟨hl0, hlh, hh1⟩ := hb
  have hd : 0 < f.hi - f.lo := sub_pos.mpr hlh
  unfold featVal
  by_cases k1 : f.kind = "place"
  · simp only [k1, ite_true]
    obtain ⟨a, b⟩ := hplace k1
    exact ⟨div_nonneg (by linarith) hd.le, by rw [div_lt_iff₀ hd]; linarith⟩
  by_cases k2 : f.kind = "prefix"
  · simp only [k2, ite_true]; norm_num
  by_cases k3 : f.kind = "rotate"
  · simp only [k3, ite_true]; exact ⟨h0, h1⟩
  · simp only [k1, k2, k3, ite_false]
    exact ⟨by nlinarith, by nlinarith⟩

/-- Every output point in range, and in the place of each placing feature, relates to some input point. -/
theorem exists_related {mp : Map} {xd yd : List String} {p : Nat} {x : String → Rat} (hw : mp.WF)
    (hx : ∀ d ∈ yd, 0 ≤ x d ∧ x d < 1)
    (hplace : ∀ f ∈ mp.active xd yd, f.kind = "place" → f.lo ≤ x f.outDim ∧ x f.outDim < f.hi) :
    ∃ y, (∀ d ∈ xd, 0 ≤ y d ∧ y d < 1) ∧ mp.Feat xd yd p x y := by
  classical
  let y (d : String) : Rat :=
    if h : ∃ f ∈ mp.active xd yd, f.inDim = d then featVal h.choose (x h.choose.outDim)
    else if mp.Shared xd yd d then x d else 0
  have hy_feat (f : Feature) (hf : f ∈ mp.active xd yd) : y f.inDim = featVal f (x f.outDim) := by
    have h : ∃ g ∈ mp.active xd yd, g.inDim = f.inDim := ⟨f, hf, rfl⟩
    have hg := h.choose_spec
    have : h.choose = f := nodup_key_unique hw.2.1 (active_counts hg.1).1 (active_counts hf).1 hg.2
    simp only [y, h, dite_true, this]
  refine ⟨y, ?_, ?_, ?_⟩
  · intro d hd
    by_cases h : ∃ f ∈ mp.active xd yd, f.inDim = d
    · obtain ⟨f, hf, rfl⟩ := h
      rw [hy_feat f hf]
      have ⟨hm, _, hyc⟩ := active_counts hf
      exact featVal_unit ⟨(hw.1 f hm).1, (hw.1 f hm).2.1, (hw.1 f hm).2.2⟩ (hx _ (dim_of_count hyc)).1
        (hx _ (dim_of_count hyc)).2 (hplace f hf)
    · by_cases hs : mp.Shared xd yd d
      · simp only [y, h, hs, dite_false, ite_true]
        exact hx d (dim_of_count hs.2.2.1)
      · simp only [y, h, hs, dite_false, ite_false]; norm_num
  · intro f hf
    have ⟨hm, _, hyc⟩ := active_counts hf
    exact featVal_links (hw.1 f hm).2.1 (hy_feat f hf) (hx _ (dim_of_count hyc)).1
  · intro d hs
    have h : ¬ ∃ f ∈ mp.active xd yd, f.inDim = d := by
      rintro ⟨f, hf, rfl⟩
      exact hs.2.2.2 (List.mem_map.mpr ⟨f, (active_counts hf).1, rfl⟩)
    simp only [y, h, hs, dite_false, ite_true]


/-- An input position from the lag on is read only by output positions from it on (a lag only on an identity or
    prefix map, `Extents.lagged`). -/
theorem lag_le_output {sh : Shape} {ins : List Input} {outSpan : Span} {ns : List Nat} {nOut : Nat}
    (hx : Extents sh ins outSpan ns nOut) {j : Nat} (hj : j < ins.length) {R : Nat → Nat → Prop}
    (hFam : if (ins[j].span == .free && ins[j].map.rel != .top) = true then
      Broadcast (ns[j]'(by rw [hx.length]; exact hj)) nOut R
      else ins[j].map.rel.Pos ns (ns[j]'(by rw [hx.length]; exact hj)) nOut R)
    {p q : Nat} (hp : p < nOut) (hR : R p q) (hq : ins[j].map.lag ≤ q) : ins[j].map.lag ≤ p := by
  by_cases h0 : ins[j].map.lag = 0
  · omega
  have hrel := hx.lagged j hj h0
  by_cases hfree : (ins[j].span == .free && ins[j].map.rel != .top) = true
  · have hb : Broadcast (ns[j]'(by rw [hx.length]; exact hj)) nOut R := by simpa only [hfree, ite_true] using hFam
    have := (hb.2 p hp q).mp hR
    omega
  · have hr : ins[j].map.rel.Pos ns (ns[j]'(by rw [hx.length]; exact hj)) nOut R := by simpa only [hfree, Bool.false_eq_true, ite_false] using hFam
    rcases hrel with he | he <;> rw [he] at hr
    · rcases hr with ⟨_, hm⟩ | hb
      · have := (hm p hp q).mp hR
        omega
      · have := (hb.2 p hp q).mp hR
        omega
    · rcases hr with ⟨_, hm⟩ | hb
      · have := (hm p hp q).mp hR
        omega
      · have := (hb.2 p hp q).mp hR
        omega


/-- A void read (proven unread, or a feature excluding every point) reads no entry. -/
theorem meets_void_empty {f : Flat} {α : Type} {dims : List String} {n : Nat} {v : View α dims n} {A : Set α}
    (hv : f.void = true) (h : f.Meets v A) : A = ∅ := by
  by_cases hu : f.unread = true
  · exact meets_unread_empty hu h
  apply Set.eq_empty_iff_forall_notMem.mpr
  intro a ha
  obtain ⟨e, -, -, hb⟩ := h a ha
  have hu' : f.unread = false := Bool.eq_false_iff.mpr hu
  have hf : f.features.any (fun (_, ps) => ps.all fun (lo, hi) => !(lo < hi && lo < 1 && 0 < hi)) = true := by
    unfold Flat.void at hv
    rw [hu', Bool.false_or] at hv
    exact hv
  obtain ⟨⟨d, ps⟩, hd, hall⟩ := List.any_eq_true.mp hf
  obtain ⟨⟨lo, hi⟩, hp, hlo, hhi⟩ := (hb.2 _ hd).1
  have h0 := (hb.2 _ hd).2
  have hbad := List.all_eq_true.mp hall _ hp
  simp only at hlo hhi hbad
  have hok : (decide (lo < hi) && decide (lo < 1) && decide (0 < hi)) = true := by
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨⟨lt_of_le_of_lt hlo hhi, lt_of_le_of_lt hlo h0.2⟩, lt_of_le_of_lt h0.1 hhi⟩
  rw [hok] at hbad
  exact absurd hbad (by decide)


/-! ### The regroups a map applies -/

theorem count_flatMap_unique {α β : Type} [BEq β] [LawfulBEq β] {l : List α} {f : α → List β} {d : β}
    (h : (l.flatMap f).count d = 1) {a b : α} (ha : a ∈ l) (hb : b ∈ l) (hda : d ∈ f a) (hdb : d ∈ f b) :
    a = b := by
  induction l with
  | nil => simp at ha
  | cons h0 t ih =>
    simp only [List.flatMap_cons, List.count_append] at h
    have hc0 := List.count_pos_iff.mpr hda
    have hc1 := List.count_pos_iff.mpr hdb
    rcases List.mem_cons.mp ha with rfl | hat <;> rcases List.mem_cons.mp hb with rfl | hbt
    · rfl
    · have := List.count_pos_iff.mpr (List.mem_flatMap.mpr ⟨b, hbt, hdb⟩)
      omega
    · have := List.count_pos_iff.mpr (List.mem_flatMap.mpr ⟨a, hat, hda⟩)
      omega
    · have := List.count_pos_iff.mpr (List.mem_flatMap.mpr ⟨a, hat, hda⟩)
      have h2 : (t.flatMap f).count d = 1 := by omega
      exact ih h2 hat hbt

theorem regrouped_mem {mp : Map} {xd yd : List String} {g : Regroup} (h : g ∈ mp.regrouped xd yd) :
    g ∈ mp.regroups ∧ g.fits xd yd = true ∧ (∀ d ∈ g.inputs, ∀ f ∈ mp.features, f.inDim ≠ d) ∧
      (∀ d ∈ g.inputs, (mp.regroups.flatMap (·.inputs)).count d = 1) ∧
      (∀ d ∈ g.outputs, ∀ f ∈ mp.features, f.outDim ≠ d) ∧
      (∀ d ∈ g.outputs, (mp.regroups.flatMap (·.outputs)).count d = 1) := by
  unfold Map.regrouped at h
  obtain ⟨hm, hp⟩ := List.mem_filter.mp h
  simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true', beq_iff_eq] at hp
  obtain ⟨⟨hf, hi⟩, ho⟩ := hp
  refine ⟨hm, hf, fun d hd f hf' => ?_, fun d hd => (hi d hd).2, fun d hd f hf' => ?_, fun d hd => (ho d hd).2⟩
  · intro he
    have := (hi d hd).1
    simp only [List.any_eq_false, beq_iff_eq] at this
    exact this f hf' he
  · intro he
    have := (ho d hd).1
    simp only [List.any_eq_false, beq_iff_eq] at this
    exact this f hf' he

theorem fits_spec {g : Regroup} {xd yd : List String} (h : g.fits xd yd = true) :
    0 < g.cells ∧ g.major ≠ g.minor ∧ (∀ d ∈ g.inputs, xd.count d = 1 ∧ yd.count d = 0) ∧
      (∀ d ∈ g.outputs, yd.count d = 1 ∧ xd.count d = 0) := by
  unfold Regroup.fits at h
  cases hs : g.split <;> simp [hs, Regroup.inputs, Regroup.outputs] at h ⊢ <;> tauto


theorem links_congr {g : Regroup} {x y y' : String → Rat} (h : ∀ d ∈ g.inputs, y' d = y d) :
    g.Links x y' ↔ g.Links x y := by
  unfold Regroup.Links Regroup.inputs at *
  cases hs : g.split <;> simp only [hs, Bool.false_eq_true, ite_false, ite_true, List.mem_cons,
    forall_eq_or_imp, forall_eq, List.not_mem_nil, or_false] at h ⊢
  · rw [h.1, h.2]
  · rw [h]

theorem feature_links_congr {f : Feature} {p : Nat} {x y y' : String → Rat} (h : y' f.inDim = y f.inDim) :
    f.Links p x y' ↔ f.Links p x y := by
  unfold Feature.Links
  rw [h]

theorem inputs_disjoint {mp : Map} {xd yd : List String} {g g' : Regroup} (hg : g ∈ mp.regrouped xd yd)
    (hg' : g' ∈ mp.regrouped xd yd) (hne : g' ≠ g) {d : String} (hd : d ∈ g.inputs) : d ∉ g'.inputs := by
  intro hd'
  obtain ⟨m1, -, -, c1, -, -⟩ := regrouped_mem hg
  obtain ⟨m2, -, -, -, -, -⟩ := regrouped_mem hg'
  exact hne (count_flatMap_unique (c1 d hd) m2 m1 hd' hd)

/-- One regroup's input point added to a related point: the features' relation stays, and the other regroups'. -/
theorem regroup_step {mp : Map} {xd yd : List String} {p : Nat} {x y : String → Rat} {c : Regroup → Nat}
    (hx : ∀ d ∈ yd, 0 ≤ x d ∧ x d < 1) (hy : ∀ d ∈ xd, 0 ≤ y d ∧ y d < 1) (hf : mp.Feat xd yd p x y)
    {g : Regroup} (hg : g ∈ mp.regrouped xd yd) (hc : 0 < c g) :
    ∃ y' : String → Rat, (∀ d ∈ xd, 0 ≤ y' d ∧ y' d < 1) ∧ mp.Feat xd yd p x y' ∧
      ({ g with cells := c g } : Regroup).Links x y' ∧
      ∀ g' ∈ mp.regrouped xd yd, g' ≠ g → (({ g' with cells := c g' } : Regroup).Links x y →
        ({ g' with cells := c g' } : Regroup).Links x y') := by
  classical
  obtain ⟨hm, hfit, hnf, -, -, -⟩ := regrouped_mem hg
  obtain ⟨-, hmm, hin, hout⟩ := fits_spec hfit
  have key : ∃ y' : String → Rat, (∀ d, d ∉ g.inputs → y' d = y d) ∧ (∀ d ∈ g.inputs, 0 ≤ y' d ∧ y' d < 1) ∧
      ({ g with cells := c g } : Regroup).Links x y' := by
    by_cases hs : g.split = false
    · have hj := hx g.joint (dim_of_count (hout g.joint (by simp [Regroup.outputs, hs])).1)
      obtain ⟨a, b, ha, hb, hl⟩ := merge_exists (g := g) (c := c g) hs hc hj
      refine ⟨fun d => if d = g.major then a else if d = g.minor then b else y d, ?_, ?_, ?_⟩
      · intro d hd
        simp only [Regroup.inputs, hs, Bool.false_eq_true, ite_false, List.mem_cons,
          List.not_mem_nil, or_false, not_or] at hd
        simp [hd.1, hd.2]
      · intro d hd
        simp only [Regroup.inputs, hs, Bool.false_eq_true, ite_false, List.mem_cons,
          List.not_mem_nil, or_false] at hd
        rcases hd with rfl | rfl
        · simpa using ha
        · simp [hmm.symm, hb]
      · refine hl _ ?_ ?_ <;> simp [hmm.symm]
    · have hs : g.split = true := by simpa using hs
      have ha := hx g.major (dim_of_count (hout g.major (by simp [Regroup.outputs, hs])).1)
      have hb := hx g.minor (dim_of_count (hout g.minor (by simp [Regroup.outputs, hs])).1)
      obtain ⟨m, hm0, hl⟩ := split_exists (g := g) (c := c g) hs hc ha hb
      refine ⟨fun d => if d = g.joint then m else y d, ?_, ?_, ?_⟩
      · intro d hd
        simp only [Regroup.inputs, hs, ite_true, List.mem_singleton] at hd
        simp [hd]
      · intro d hd
        simp only [Regroup.inputs, hs, ite_true, List.mem_singleton] at hd
        subst hd
        simpa using hm0
      · refine hl _ ?_
        simp
  obtain ⟨y', h1, h2, h3⟩ := key
  refine ⟨y', ?_, ?_, h3, ?_⟩
  · intro d hd
    by_cases h : d ∈ g.inputs
    · exact h2 d h
    · rw [h1 d h]; exact hy d hd
  · refine ⟨fun f hf' => ?_, fun d hd => ?_⟩
    · have hfi : f.inDim ∉ g.inputs := fun h => hnf f.inDim h f (active_counts hf').1 rfl
      exact (feature_links_congr (h1 _ hfi)).mpr (hf.1 f hf')
    · have hnin : d ∉ g.inputs := fun h => by
        have := (hin d h).2
        have := hd.2.2.1
        omega
      rw [h1 d hnin]
      exact hf.2 d hd
  · intro g' hg' hne hL
    refine (links_congr (g := ({ g' with cells := c g' } : Regroup)) (y := y) (fun d hd => h1 d ?_)).mpr hL
    intro hdg
    exact inputs_disjoint hg hg' hne hdg hd


/-- An output point in range (and in the place of each placing feature) reads some input point through the
    features and every regroup, regroup `g` at `c g` cells. -/
theorem exists_related_full {mp : Map} {xd yd : List String} {p : Nat} {x : String → Rat} {c : Regroup → Nat}
    (hw : mp.WF) (hx : ∀ d ∈ yd, 0 ≤ x d ∧ x d < 1)
    (hplace : ∀ f ∈ mp.active xd yd, f.kind = "place" → f.lo ≤ x f.outDim ∧ x f.outDim < f.hi)
    (hc : ∀ g ∈ mp.regrouped xd yd, 0 < c g) :
    ∃ y, (∀ d ∈ xd, 0 ≤ y d ∧ y d < 1) ∧ mp.Feat xd yd p x y ∧ mp.Regrouped xd yd c x y := by
  obtain ⟨y0, hy0, hf0⟩ := exists_related (p := p) hw hx hplace
  have key : ∀ L : List Regroup, (∀ g ∈ L, g ∈ mp.regrouped xd yd) →
      ∃ y, (∀ d ∈ xd, 0 ≤ y d ∧ y d < 1) ∧ mp.Feat xd yd p x y ∧
        ∀ g ∈ L, ({ g with cells := c g } : Regroup).Links x y := by
    intro L
    induction L with
    | nil => intro _; exact ⟨y0, hy0, hf0, by simp⟩
    | cons g L ih =>
      intro hL
      obtain ⟨y, hyu, hyf, hyl⟩ := ih fun g' hg' => hL g' (List.mem_cons_of_mem _ hg')
      have hg := hL g List.mem_cons_self
      obtain ⟨y', hu', hf', hl', hpres⟩ := regroup_step hx hyu hyf hg (hc g hg)
      refine ⟨y', hu', hf', ?_⟩
      intro g' hg'
      rcases List.mem_cons.mp hg' with rfl | hg'
      · exact hl'
      · by_cases he : g' = g
        · subst he; exact hl'
        · exact hpres g' (hL g' (List.mem_cons_of_mem _ hg')) he (hyl g' hg')
  obtain ⟨y, hu, hf, hl⟩ := key (mp.regrouped xd yd) fun g hg => hg
  exact ⟨y, hu, hf, fun g hg => hl g hg⟩


/-! ### Output points -/

theorem links_congr_out {g : Regroup} {x x' y : String → Rat} (h : ∀ d ∈ g.outputs, x' d = x d) :
    g.Links x' y ↔ g.Links x y := by
  unfold Regroup.Links Regroup.outputs at *
  cases hs : g.split <;> simp only [hs, Bool.false_eq_true, ite_false, ite_true, List.mem_cons,
    forall_eq_or_imp, forall_eq, List.not_mem_nil, or_false] at h ⊢
  · rw [h]
  · rw [h.1, h.2]

theorem outputs_disjoint {mp : Map} {xd yd : List String} {g g' : Regroup} (hg : g ∈ mp.regrouped xd yd)
    (hg' : g' ∈ mp.regrouped xd yd) (hne : g' ≠ g) {d : String} (hd : d ∈ g.outputs) : d ∉ g'.outputs := by
  intro hd'
  obtain ⟨m1, -, -, -, -, c1⟩ := regrouped_mem hg
  obtain ⟨m2, -, -, -, -, -⟩ := regrouped_mem hg'
  exact hne (count_flatMap_unique (c1 d hd) m2 m1 hd' hd)

theorem feat_congr_out {mp : Map} {xd yd : List String} {p : Nat} {x x' y : String → Rat}
    (hF : ∀ f ∈ mp.active xd yd, x' f.outDim = x f.outDim) (hS : ∀ d, mp.Shared xd yd d → x' d = x d) :
    mp.Feat xd yd p x y → mp.Feat xd yd p x' y := by
  rintro ⟨h1, h2⟩
  refine ⟨fun f hf => ?_, fun d hd => ?_⟩
  · have := h1 f hf
    unfold Feature.Links at this ⊢
    rw [hF f hf]
    exact this
  · rw [h2 d hd, hS d hd]

/-- Setting one coordinate of a point in out's box to a value in that dim's parts keeps it in the box. -/
theorem box_update {out : Flat} {yd : List String} {x : String → Rat} {d : String} {v : Rat}
    (hkeys : (out.features.map (·.1)).Nodup) (hx : out.InBox yd x) (hd : d ∈ yd)
    (hv : inParts (outFeatureParts out d) v) : out.InBox yd (Function.update x d v) := by
  classical
  obtain ⟨hv', hu0, hu1⟩ : inParts (outFeatureParts out d) v ∧ 0 ≤ v ∧ v < 1 := by
    have := (clip_parts_iff (ps := ((featDict out.features).lookup d).getD [(0, 1)]) (v := v)).mp
    exact ⟨hv, by
      have h := this (by simpa [outFeatureParts] using hv)
      exact ⟨h.2.1, h.2.2⟩⟩
  refine ⟨fun e he => ?_, fun dp hdp => ?_⟩
  · by_cases h : e = d
    · subst h; simpa using ⟨hu0, hu1⟩
    · simpa [Function.update_of_ne h] using hx.1 e he
  · by_cases h : dp.1 = d
    · have hl := lookup_featDict_of_mem hkeys hdp
      have hh := (clip_parts_iff (ps := ((featDict out.features).lookup d).getD [(0, 1)]) (v := v)).mp
        (by simpa [outFeatureParts] using hv)
      rw [h] at hl ⊢
      simp only [hl, Option.getD_some] at hh
      simpa using ⟨hh.1, hu0, hu1⟩
    · simpa [Function.update_of_ne h] using hx.2 dp hdp


/-- The rotation's position-0 condition on the output position. -/
def RotOk (mp : Map) (out : Flat) (p : Nat) : Prop :=
  rotatedMay out = true → mp.features.any (·.kind == "rotate") = true → p ≠ 0

/-- One regroup's output point set from an input point `y`, the features' relation and the other regroups' kept. -/
theorem regroup_step_out {mp : Map} {out : Flat} {xd yd : List String} {x y : String → Rat} {c : Regroup → Nat}
    (hkeys : (out.features.map (·.1)).Nodup) (hx : out.InBox yd x) (hF : ∀ p, RotOk mp out p → mp.Feat xd yd p x y)
    {g : Regroup} (hg : g ∈ mp.regrouped xd yd) (hc : 0 < c g ∧ g.cells ∣ c g ∧ (g.scaled = false → c g = g.cells))
    (hex : (g.read out).2 = true) (hP : ∀ dp ∈ (g.read out).1, inParts dp.2 (y dp.1))
    (hy : g.split = false → 0 ≤ y g.minor ∧ y g.minor < 1) :
    ∃ x' : String → Rat, out.InBox yd x' ∧ (∀ p, RotOk mp out p → mp.Feat xd yd p x' y) ∧
      ({ g with cells := c g } : Regroup).Links x' y ∧
      ∀ g' ∈ mp.regrouped xd yd, g' ≠ g → (({ g' with cells := c g' } : Regroup).Links x y →
        ({ g' with cells := c g' } : Regroup).Links x' y) := by
  classical
  obtain ⟨hm, hfit, hnf, -, hno, -⟩ := regrouped_mem hg
  obtain ⟨hcn, hmm, hin, hout⟩ := fits_spec hfit
  obtain ⟨hc0, hcd, hcs⟩ := hc
  have key : ∃ x' : String → Rat, (∀ d, d ∉ g.outputs → x' d = x d) ∧ out.InBox yd x' ∧
      ({ g with cells := c g } : Regroup).Links x' y := by
    by_cases hs : g.split = false
    · obtain ⟨cc, hcc, hl⟩ := read_merge_lower hs hcn hcd hc0 hcs (hy hs) hex hP
      have hjd : g.joint ∈ yd := dim_of_count (hout g.joint (by simp [Regroup.outputs, hs])).1
      refine ⟨Function.update x g.joint cc, ?_, box_update hkeys hx hjd (inParts_rparts.mp hcc), ?_⟩
      · intro d hd
        have : d ≠ g.joint := fun h => hd (by simp [Regroup.outputs, hs, h])
        exact Function.update_of_ne this _ _
      · refine hl _ ?_; simp
    · have hs : g.split = true := by simpa using hs
      obtain ⟨a, b, ha, hb, hl⟩ := read_split_lower hs hcn hcd hc0 hcs hex hP
      have hMd : g.major ∈ yd := dim_of_count (hout g.major (by simp [Regroup.outputs, hs])).1
      have hmd : g.minor ∈ yd := dim_of_count (hout g.minor (by simp [Regroup.outputs, hs])).1
      have hx1 := box_update (v := a) hkeys hx hMd (inParts_rparts.mp ha)
      refine ⟨Function.update (Function.update x g.major a) g.minor b, ?_,
        box_update hkeys hx1 hmd (inParts_rparts.mp hb), ?_⟩
      · intro d hd
        have h1 : d ≠ g.minor := fun h => hd (by simp [Regroup.outputs, hs, h])
        have h2 : d ≠ g.major := fun h => hd (by simp [Regroup.outputs, hs, h])
        rw [Function.update_of_ne h1, Function.update_of_ne h2]
      · apply hl
        · rw [Function.update_of_ne hmm, Function.update_self]
        · rw [Function.update_self]
  obtain ⟨x', h1, h2, h3⟩ := key
  refine ⟨x', h2, fun p hp => ?_, h3, fun g' hg' hne hL => ?_⟩
  · refine feat_congr_out (fun f hf => h1 _ ?_) (fun d hd => h1 d ?_) (hF p hp)
    · exact fun h => hno _ h f (active_counts hf).1 rfl
    · intro hdo
      have := (hout d hdo).2
      have := hd.2.1
      omega
  · refine (links_congr_out (g := ({ g' with cells := c g' } : Regroup)) (x := x) (fun d hd => h1 d ?_)).mpr hL
    intro hdg
    exact outputs_disjoint hg hg' hne hdg hd


/-- Every input point in a read's feature box (the features' and the regroups' parts, the regroups exact) is read
    by some output point in `out`'s box. -/
theorem exists_source {mp : Map} {out r : Flat} {xd yd : List String} {y : String → Rat} {c : Regroup → Nat}
    (hw : mp.WF) (hkeys : (out.features.map (·.1)).Nodup) (hv : out.void = false)
    (hcross : ∀ f ∈ mp.active xd yd, ¬ mp.Shared xd yd f.outDim)
    (hc : ∀ g ∈ mp.regrouped xd yd, 0 < c g ∧ g.cells ∣ c g ∧ (g.scaled = false → c g = g.cells))
    (hr : r.features = features mp out xd yd ++ (mp.regrouped xd yd).flatMap fun (g : Regroup) => (g.read out).1)
    (hex : ∀ g ∈ mp.regrouped xd yd, (g.read out).2 = true) (hy : r.InBox xd y) :
    ∃ x, out.InBox yd x ∧ ∀ p, RotOk mp out p →
      mp.Feat xd yd p x y ∧ mp.Regrouped xd yd c x y := by
  have hy1 : ({ r with features := features mp out xd yd } : Flat).InBox xd y := by
    refine ⟨hy.1, fun dp hdp => hy.2 dp ?_⟩
    rw [hr]; exact List.mem_append_left _ hdp
  obtain ⟨x0, hx0, hF0⟩ := features_lower (r := { r with features := features mp out xd yd }) rfl hw hkeys hv hcross hy1
  have key : ∀ L : List Regroup, (∀ g ∈ L, g ∈ mp.regrouped xd yd) →
      ∃ x, out.InBox yd x ∧ (∀ p, RotOk mp out p → mp.Feat xd yd p x y) ∧
        ∀ g ∈ L, ({ g with cells := c g } : Regroup).Links x y := by
    intro L
    induction L with
    | nil => intro _; exact ⟨x0, hx0, hF0, by simp⟩
    | cons g L ih =>
      intro hL
      obtain ⟨x, hxb, hxf, hxl⟩ := ih fun g' hg' => hL g' (List.mem_cons_of_mem _ hg')
      have hg := hL g List.mem_cons_self
      obtain ⟨hm, hfit, -⟩ := regrouped_mem hg
      obtain ⟨-, -, hin, -⟩ := fits_spec hfit
      have hP : ∀ dp ∈ (g.read out).1, inParts dp.2 (y dp.1) := by
        intro dp hdp
        have : dp ∈ r.features := by
          rw [hr]; exact List.mem_append_right _ (List.mem_flatMap.mpr ⟨g, hg, hdp⟩)
        exact (hy.2 dp this).1
      have hym : g.split = false → 0 ≤ y g.minor ∧ y g.minor < 1 := by
        intro hs
        exact hy.1 g.minor (dim_of_count (hin g.minor (by simp [Regroup.inputs, hs])).1)
      obtain ⟨x', hb', hf', hl', hpres⟩ := regroup_step_out hkeys hxb hxf hg (hc g hg) (hex g hg) hP hym
      refine ⟨x', hb', hf', ?_⟩
      intro g' hg'
      rcases List.mem_cons.mp hg' with rfl | hg'
      · exact hl'
      · by_cases he : g' = g
        · subst he; exact hl'
        · exact hpres g' (hL g' (List.mem_cons_of_mem _ hg')) he (hxl g' hg')
  obtain ⟨x, hb, hf, hl⟩ := key (mp.regrouped xd yd) fun g hg => hg
  exact ⟨x, hb, fun p hp => ⟨hf p hp, fun g hg => hl g hg⟩⟩


theorem read_dims (g : Regroup) (out : Flat) : ∀ dp ∈ (g.read out).1, dp.1 ∈ g.inputs := by
  intro dp hdp
  unfold Regroup.read at hdp
  split at hdp
  · unfold Regroup.pullScaled at hdp
    cases hs : g.split <;> simp only [hs, Bool.false_eq_true, ite_false, ite_true] at hdp
    · split at hdp <;> simp at hdp <;> simp [hdp, Regroup.inputs, hs]
    · simp at hdp; simp [hdp, Regroup.inputs, hs]
  · unfold Regroup.pull at hdp
    cases hs : g.split <;> simp only [hs, Bool.false_eq_true, ite_false, ite_true] at hdp
    · split at hdp
      · simp at hdp; simp [hdp, Regroup.inputs, hs]
      · split at hdp
        · simp at hdp; rcases hdp with rfl | rfl <;> simp [Regroup.inputs, hs]
        · simp at hdp; simp [hdp, Regroup.inputs, hs]
    · split at hdp
      · simp at hdp; simp [hdp, Regroup.inputs, hs]
      · split at hdp <;> simp at hdp <;> simp [hdp, Regroup.inputs, hs]

/-- Related input points lie in the read's feature box. -/
theorem box_upper {mp : Map} {out r : Flat} {xd yd : List String} {x y : String → Rat} {n p : Nat}
    {c : Regroup → Nat} (hw : mp.WF)
    (hc : ∀ g ∈ mp.regrouped xd yd, 0 < c g ∧ g.cells ∣ c g ∧ (g.scaled = false → c g = g.cells))
    (hr : r.features = features mp out xd yd ++ (mp.regrouped xd yd).flatMap fun (g : Regroup) => (g.read out).1)
    (hp : out.Possible n p) (hx : out.InBox yd x) (hy : ∀ d ∈ xd, 0 ≤ y d ∧ y d < 1)
    (hf : mp.Feat xd yd p x y) (hl : mp.Regrouped xd yd c x y) : r.InBox xd y := by
  have h1 := features_upper (r := { r with features := features mp out xd yd }) rfl hw hp hx hy hf
  refine ⟨hy, fun dp hdp => ?_⟩
  rw [hr] at hdp
  rcases List.mem_append.mp hdp with hd | hd
  · exact h1.2 dp hd
  · obtain ⟨g, hg, hdg⟩ := List.mem_flatMap.mp hd
    obtain ⟨hm, hfit, -⟩ := regrouped_mem hg
    obtain ⟨hcn, -, hin, hout⟩ := fits_spec hfit
    obtain ⟨hc0, hcd, hcs⟩ := hc g hg
    have hmem (d : String) (hd : d ∈ g.outputs) : inParts (rparts out d) (x d) :=
      inParts_rparts.mpr (outFeatureParts_of_box hx (dim_of_count (hout d hd).1))
    have := read_upper hcn hcd hc0 hcs
      (hM := fun hs => ⟨hmem g.major (by simp [Regroup.outputs, hs]), hmem g.minor (by simp [Regroup.outputs, hs])⟩)
      (hJ := fun hs => hmem g.joint (by simp [Regroup.outputs, hs])) (hl g hg) dp hdg
    have hdm : dp.1 ∈ xd := dim_of_count (hin dp.1 (read_dims g out dp hdg)).1
    exact ⟨this, hy dp.1 hdm⟩


/-! ### Output points in a place's range -/

theorem outFeatureParts_bounds (out : Flat) (d : String) : ∀ p ∈ outFeatureParts out d, 0 ≤ p.1 ∧ p.2 ≤ 1 := by
  intro p hp
  obtain ⟨⟨q1, hq1, e1⟩, ⟨q2, hq2, e2⟩⟩ := merged_ends p hp
  obtain ⟨r1, -, rfl⟩ := List.mem_map.mp hq1
  obtain ⟨r2, -, rfl⟩ := List.mem_map.mp hq2
  exact ⟨e1 ▸ le_max_right _ _, e2 ▸ min_le_right _ _⟩

/-- A placing feature whose projected parts are not empty has an output point in the place and in `out`'s parts. -/
theorem place_point {out : Flat} {f : Feature} (hk : f.kind = "place") {rot : Bool}
    (h : projectedParts f rot (outFeatureParts out f.outDim) ≠ []) :
    ∃ v, inParts (outFeatureParts out f.outDim) v ∧ f.lo ≤ v ∧ v < f.hi := by
  unfold projectedParts at h
  simp only [hk] at h
  have hne : projectPlace f (outFeatureParts out f.outDim) ≠ [] := by
    intro he; apply h; rw [he]; simp [merged]
  obtain ⟨q, hq⟩ := List.exists_mem_of_ne_nil _ hne
  obtain ⟨⟨a, b⟩, hab, hh⟩ := List.mem_filterMap.mp hq
  change (if min b f.hi > max a f.lo then some _ else none) = some q at hh
  split at hh
  · rename_i hlt
    obtain ⟨ha0, hb1⟩ := outFeatureParts_bounds out f.outDim (a, b) hab
    have h1 : max a f.lo < b := lt_of_lt_of_le hlt (min_le_left _ _)
    have h2 : max a f.lo < f.hi := lt_of_lt_of_le hlt (min_le_right _ _)
    exact ⟨max a f.lo, ⟨(a, b), hab, le_max_left _ _, h1⟩, le_max_right _ _, h2⟩
  · contradiction

/-- Output points of `out`'s box, in the place of every placing feature. -/
theorem exists_place_point {mp : Map} {out : Flat} {xd yd : List String} (hw : mp.WF)
    (hkeys : (out.features.map (·.1)).Nodup) (hv : out.void = false)
    (hne : ∀ f ∈ mp.active xd yd, f.kind = "place" →
      projectedParts f (rotatedMay out) (outFeatureParts out f.outDim) ≠ []) :
    ∃ x, out.InBox yd x ∧ ∀ f ∈ mp.active xd yd, f.kind = "place" → f.lo ≤ x f.outDim ∧ x f.outDim < f.hi := by
  classical
  have one (d : String) : ∃ v, inParts (outFeatureParts out d) v ∧
      ∀ f ∈ mp.active xd yd, f.kind = "place" → f.outDim = d → f.lo ≤ v ∧ v < f.hi := by
    by_cases h : ∃ f ∈ mp.active xd yd, f.kind = "place" ∧ f.outDim = d
    · obtain ⟨f, hf, hk, rfl⟩ := h
      obtain ⟨v, hv1, hv2, hv3⟩ := place_point hk (hne f hf hk)
      refine ⟨v, hv1, fun g hg hgk he => ?_⟩
      have : g = f := nodup_key_unique hw.2.2.1 (active_counts hg).1 (active_counts hf).1 he
      subst this
      exact ⟨hv2, hv3⟩
    · obtain ⟨v, hv'⟩ := outFeatureParts_exists hv d
      exact ⟨v, hv', fun g hg hgk he => (h ⟨g, hg, hgk, he⟩).elim⟩
  refine ⟨fun d => Classical.choose (one d), box_of_outFeatureParts hkeys fun d => (Classical.choose_spec (one d)).1,
    fun f hf hk => ?_⟩
  exact (Classical.choose_spec (one f.outDim)).2 f hf hk rfl

/-- Without a feature part left unread, a placing feature's projected parts are not empty. -/
theorem projected_ne {mp : Map} {out r : Flat} {xd yd : List String} {f : Feature} (hf : f ∈ mp.active xd yd)
    (hr : r.features = features mp out xd yd ++ (mp.regrouped xd yd).flatMap fun (g : Regroup) => (g.read out).1)
    (hu : r.unread = false) : projectedParts f (rotatedMay out) (outFeatureParts out f.outDim) ≠ [] := by
  have hmem : (f.inDim, projectedParts f (rotatedMay out) (outFeatureParts out f.outDim)) ∈ r.features := by
    rw [hr]; exact List.mem_append_left _ (active_projected hf)
  intro he
  have : r.unread = true := by
    simp only [Flat.unread, Bool.or_eq_true]
    refine Or.inr (List.any_eq_true.mpr ⟨_, hmem, ?_⟩)
    simp [he]
  simp [hu] at this


/-- A located read of a SOMEWHERE output keeps every point of `out`'s box in each place. -/
theorem place_in_range {mp : Map} {out : Flat} {xd yd : List String} {x : String → Rat}
    (hl : mp.unlocated out xd yd = false) (hev : out.every = false) (hx : out.InBox yd x) :
    ∀ f ∈ mp.active xd yd, f.kind = "place" → f.lo ≤ x f.outDim ∧ x f.outDim < f.hi := by
  intro f hf hk
  obtain ⟨hm, hxc, hyc⟩ := active_counts hf
  have hu := hx.1 f.outDim (dim_of_count hyc)
  by_cases hfull : f.lo = 0 ∧ f.hi = 1
  · rw [hfull.1, hfull.2]; exact hu
  · have hall := (List.any_eq_false.mp hl) f hm
    have hfb : (f.lo == 0 && f.hi == 1) = false := by
      simp only [Bool.and_eq_false_iff, beq_eq_false_iff_ne, ne_eq]
      by_cases h0 : f.lo = 0
      · exact Or.inr fun h1 => hfull ⟨h0, h1⟩
      · exact Or.inl h0
    have hp : (List.all (partsOf out.features f.outDim)
        fun x => decide (f.lo ≤ max x.1 0) && decide (min x.2 1 ≤ f.hi)) = true := by
      by_contra hcon
      apply hall
      have hcon' : (List.all (partsOf out.features f.outDim)
          fun x => decide (f.lo ≤ max x.1 0) && decide (min x.2 1 ≤ f.hi)) = false := Bool.eq_false_iff.mpr hcon
      simp only [hk, hfb, hxc, hyc, hev, hcon', beq_self_eq_true]
      rfl
    have hin := outFeatureParts_of_box hx (dim_of_count hyc)
    rw [outFeatureParts, clip_parts_iff] at hin
    have hin' : inParts (partsOf out.features f.outDim) (x f.outDim) := by
      rw [partsOf, inParts_merged]; exact hin.1
    obtain ⟨⟨a, b⟩, hab, ha, hb⟩ := hin'
    have := List.all_eq_true.mp hp _ hab
    simp only [Bool.and_eq_true, decide_eq_true_eq] at this
    simp only at ha hb
    have h1 : f.lo ≤ x f.outDim := le_trans this.1 (max_le ha hu.1)
    exact ⟨h1, lt_of_lt_of_le (lt_min hb hu.2) this.2⟩


/-! ### The positions of one input -/

theorem proven_fields (C : Cmp Id) (r : Flat) (l : Option CExpr) :
    (proven C r l).may = r.may ∧ (proven C r l).must = r.must ∧ (proven C r l).missing = r.missing ∧
      (proven C r l).features = r.features ∧ (proven C r l).every = r.every ∧
      ((proven C r l).anyRead = true → r.anyRead = true) := by
  unfold proven
  simp only [bind, pure]
  split
  · split
    · exact ⟨rfl, rfl, rfl, rfl, rfl, id⟩
    · exact ⟨rfl, rfl, rfl, rfl, rfl, fun h => by simp at h⟩
  · exact ⟨rfl, rfl, rfl, rfl, rfl, id⟩

theorem pullPositions_unread (C : Cmp Id) (x : Input) (outSpan : Span) (out : Flat) (parts : List Span) (alone : Bool)
    (hu : (lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span).unread = true) :
    pullPositions C x outSpan out parts alone =
      proven C (lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span) x.floor := by
  unfold pullPositions
  simp [Id.run, bind, hu]

/-- The positions an input's read has, for a covered set of output positions `ps`. -/
theorem pullPositions_pack {C : Cmp Id} {x : Input} {outSpan : Span} {out : Flat} {parts : List Span} {alone : Bool}
    {R : Nat → Nat → Prop} {ps : Set Nat} {n : Nat} (hOut : out.unread = false)
    (hraw : PosReady (positions C x.map out x.span outSpan parts alone) n (posPull R ps))
    (hcp : ∀ c, C.atLeast x.span.bound c = true → c ≤ (n : Int))
    (hcf : ∀ c, C.atLeast (x.floor.getD (.const 1)) c = true → c ≤ (n : Int)) :
    let P := pullPositions C x outSpan out parts alone
    let s := posPull (lagRel x.map R) ps
    let flag := x.map.features.any (·.kind == "rotate") && rotatedMay out
    (∀ q ∈ s, P.Possible n q) ∧ (∀ q, P.Certain n q → q ∈ s ∧ (flag = true → 1 ≤ q)) ∧
      (P.anyRead = true → P.unread = false → ∃ q ∈ s, flag = true → 1 ≤ q) := by
  intro P s flag
  by_cases hl : (lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span).unread = false
  · have hr : (positions C x.map out x.span outSpan parts alone).unread = false := by
      by_contra hc
      have hc' : (positions C x.map out x.span outSpan parts alone).unread = true := by simpa using hc
      have : lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span =
          positions C x.map out x.span outSpan parts alone := by simp [lagged, hc', pure]
      rw [this] at hl; rw [hl] at hc'; exact absurd hc' (by simp)
    have hlag := lagged_section_ready (mp := x.map) hraw hr hcp
    obtain ⟨hup, hcov⟩ := pullPositions_cover hl hlag hcp hcf
    refine ⟨hup, fun q hq => ?_, fun ha hu => ?_⟩
    · exact hcov.lower q hq
    · obtain ⟨q, hq⟩ := hcov.nonempty ha hu
      exact ⟨q, hq.1, hq.2⟩
  · have hl' : (lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span).unread = true := by
      simpa using hl
    have hP : P = proven C (lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span) x.floor :=
      pullPositions_unread C x outSpan out parts alone hl'
    have hsub := List.Subset.trans (lagged_features_subset C (positions C x.map out x.span outSpan parts alone)
      x.map.lag x.span) (positions_features_subset C x.map out x.span outSpan parts alone)
    have hmay : (lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span).may = some [] :=
      (not_unread_features hsub hOut).mp hl'
    have hdead : (∀ q ∈ s, False) ∧ (∀ q, ¬ P.Certain n q) := by
      by_cases hr : (positions C x.map out x.span outSpan parts alone).unread = false
      · have hlag := lagged_section_ready (mp := x.map) hraw hr hcp
        have hs0 (q : Nat) (hq : q ∈ s) : False := by
          obtain ⟨k, hk, -⟩ := (hlag.upper q hq).2 [] hmay
          exact List.not_mem_nil hk
        refine ⟨hs0, fun q hc => ?_⟩
        rw [hP] at hc
        have hf := proven_fields C (lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span)
          x.floor
        exact hs0 q (hlag.lower q ⟨hc.1, by simpa [Flat.Certain, hf.2.1, hf.2.2.1] using hc.2⟩)
      · have hr' : (positions C x.map out x.span outSpan parts alone).unread = true := by simpa using hr
        have hlr : lagged C (positions C x.map out x.span outSpan parts alone) x.map.lag x.span =
            positions C x.map out x.span outSpan parts alone := by simp [lagged, hr', pure]
        rw [hlr] at hmay
        have hs0 (q : Nat) (hq : q ∈ posPull R ps) : False := by
          obtain ⟨k, hk, -⟩ := (hraw.upper q hq).2 [] hmay
          exact List.not_mem_nil hk
        refine ⟨fun q ⟨p, hp, hR, _⟩ => hs0 q ⟨p, hp, hR⟩, fun q hc => ?_⟩
        rw [hP, hlr] at hc
        have hf := proven_fields C (positions C x.map out x.span outSpan parts alone) x.floor
        exact hs0 q (hraw.lower q ⟨hc.1, by simpa [Flat.Certain, hf.2.1, hf.2.2.1] using hc.2⟩)
    refine ⟨fun q hq => (hdead.1 q hq).elim, fun q hc => (hdead.2 q hc).elim, fun _ hu => ?_⟩
    rw [hP, proven_unread] at hu
    rw [hl'] at hu
    exact absurd hu (by simp)


/-! ### The stages after the positions -/

/-- `pullFlat`'s crossing step: an output dim both mapped by a feature and passed leaves no product box. -/
def crossedStep (mp : Map) (xd yd : List String) (r : Flat) : Flat :=
  if crossedMap mp xd yd && !r.unread then { r with must := some [], anyRead := false, missing := [] } else r

/-- `pullFlat`'s moving step: a moved read is at some related position, none certain. -/
def movesStep (mp : Map) (r : Flat) : Flat :=
  if mp.moves && !r.unread then { r with must := some [], missing := [], anyRead := r.anyRead && mp.lag == 0 } else r

/-- What `pullFlat` computes for one input. -/
def pullOne (C : Cmp Id) (x : Input) (outSpan : Span) (yd : List String) (out : Flat) (parts : List Span)
    (alone : Bool) : Flat :=
  leveled x.map out (movesStep x.map (crossedStep x.map x.dims yd (pullPositions C x outSpan out parts alone)))
    x.dims yd

/-- `pullFlat`'s per-input block, verbatim. -/
def pullBlock (C : Cmp Id) (x : Input) (outSpan : Span) (yDims : List String) (out : Flat) (parts : List Span)
    (alone : Bool) : Flat := Id.run do
  let mp := x.map
  let mut reads ← lagged C (← positions C mp out x.span outSpan parts alone) mp.lag x.span
  if mp.unsure && !reads.unread then reads := ⟨some [], reads.may, false, [], [], true⟩
  let rotated := match out.may with | none => true | some ks => ks.any (· != 0)
  if !reads.unread && mp.features.any (·.kind == "rotate") && rotated then
    let l ← lagged C reads 1 x.span
    reads := { reads with must := l.must, anyRead := l.anyRead, missing := l.missing }
  reads ← proven C reads x.floor
  let crossed := mp.passes && (mp.active x.dims yDims).any fun f =>
    x.dims.count f.outDim == 1 && yDims.count f.outDim == 1 && !mp.features.any (·.inDim == f.outDim)
  if crossed && !reads.unread then reads := { reads with must := some [], anyRead := false, missing := [] }
  if mp.moves && !reads.unread then
    reads := { reads with must := some [], missing := [], anyRead := reads.anyRead && mp.lag == 0 }
  return leveled mp out reads x.dims yDims

/-- Exposing the match on `out.may` makes the rotation guards identical, so each branch of the
    mutable block reduces to the corresponding composition of stages. -/
theorem pullBlock_eq (C : Cmp Id) (x : Input) (outSpan : Span) (yd : List String) (out : Flat) (parts : List Span)
    (alone : Bool) : pullBlock C x outSpan yd out parts alone = pullOne C x outSpan yd out parts alone := by
  cases hm : out.may <;>
    simp only [pullBlock, pullOne, pullPositions, Id.run, bind, pure, rotatedMay, hm, movesStep,
      crossedStep, crossedMap]
  all_goals repeat' split
  all_goals rfl

theorem pullFlat_getD_one (C : Cmp Id) (ins : List Input) (outSpan : Span) (yd : List String) (out : Flat)
    (hn : out.repeats = false) (hv : out.void = false) (j : Nat) (hj : j < ins.length) :
    (pullFlat C ins outSpan yd out).getD j NONE =
      pullOne C ins[j] outSpan yd out (ins.map (·.span)) ((ins.filter (·.span != .free)).length == 1) := by
  let f (x : Input) := pullBlock C x outSpan yd out (ins.map (·.span)) ((ins.filter (·.span != .free)).length == 1)
  have he : pullFlat C ins outSpan yd out = (ins.map f : List Flat) := by
    simp only [pullFlat, hn, hv, Bool.false_eq_true, ite_false, id_mapM_eq_map, bind, pure]
    rfl
  rw [he]
  change (ins.map f).getD j NONE = _
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hj]
  exact pullBlock_eq _ _ _ _ _ _ _

end TensorEngine.Core.Reads
