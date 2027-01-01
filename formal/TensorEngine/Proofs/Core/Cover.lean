/- Soundness of `foldCovers` (`Core/Cover.lean`): in the row-major model of a reshape (an input entry and an output
   entry are the same element where their flat indices agree), every input entry has an output entry such that each
   output entry agreeing with it on the seen axes is the reshape of an input entry agreeing with the first on the seen
   axes. This gives the `PointCovers` premise `Map.covers` states given two unproved encodings: the op is a row-major
   reshape of its recorded layouts (so their totals agree, `htot`, which `headKept` does not check), and
   `index_maps.fold_covers`'s seen axes are the read analysis' visible coordinates. -/
import Mathlib.Tactic.Linarith
import TensorEngine.Core.Cover
import TensorEngine.Proofs.Core.ReadsPull

namespace TensorEngine.Core.Reads

/-- An axis list's extents at the shape `ρ`. -/
def extents (ρ : String → Int) (axes : List Axis) : List Int := axes.map (·.extent.valueWith ρ)

/-- The row-major flat index of the multi-index `is` in the extents `es`. -/
def flat : List Int → List Nat → Int
  | _ :: es, i :: is => i * es.prod + flat es is
  | _, _ => 0

/-- `is` is a multi-index of the extents `es`. -/
def Valid (is : List Nat) (es : List Int) : Prop := List.Forall₂ (fun (i : Nat) (e : Int) => (i : Int) < e) is es

/-- The multi-indices `is` and `js` agree on the seen axes of `axes`. -/
def Agree : List Axis → List Nat → List Nat → Prop
  | a :: as, i :: is, j :: js => (a.seen = true → i = j) ∧ Agree as is js
  | [], [], [] => True
  | _, _, _ => False

/-! ### Extent products -/

private theorem foldl_mul (l : List Int) (a : Int) : l.foldl (· * ·) a = a * l.prod := by
  induction l generalizing a with
  | nil => simp
  | cons b l ih => simp [ih, mul_assoc]

private theorem factorsOf_value (ρ : String → Int) (e : CExpr) :
    (factorsOf e).1 * ((factorsOf e).2.map (CExpr.valueWith ρ)).prod = e.valueWith ρ := by
  induction e using (measure (fun a : CExpr => sizeOf a)).wf.induction with
  | h e ih =>
    cases e with
    | const n => simp [factorsOf, CExpr.valueWith]
    | dim i n => simp [factorsOf, CExpr.valueWith]
    | mul as =>
      have hl : ∀ bs : List CExpr, (∀ b ∈ bs, sizeOf b < sizeOf (CExpr.mul as)) →
          (factorsOf.factorsList bs).1 * ((factorsOf.factorsList bs).2.map (CExpr.valueWith ρ)).prod =
            (bs.map (CExpr.valueWith ρ)).prod := by
        intro bs hbs
        induction bs with
        | nil => simp [factorsOf.factorsList]
        | cons b bs ihb =>
          have hb := ih b (hbs b List.mem_cons_self)
          have hr := ihb (fun c hc => hbs c (List.mem_cons_of_mem _ hc))
          simp only [factorsOf.factorsList, List.map_append, List.prod_append, List.map_cons, List.prod_cons]
          rw [← hb, ← hr]
          ring
      simp only [factorsOf, CExpr.valueWith, foldl_mul, one_mul]
      exact hl as fun b hb => by have := List.sizeOf_lt_of_mem hb; simp_wf; omega
    | leaf i => simp [factorsOf]
    | add as => simp [factorsOf]
    | floordiv a b => simp [factorsOf]
    | slice e a b c => simp [factorsOf]
    | max as => simp [factorsOf]
    | min as => simp [factorsOf]
    | other k v as => simp [factorsOf]

private theorem extentOf_value (ρ : String → Int) (axes : List Axis) :
    (extentOf axes).1 * ((extentOf axes).2.map (CExpr.valueWith ρ)).prod = (extents ρ axes).prod := by
  induction axes with
  | nil => simp [extentOf, extents]
  | cons a as ih =>
    have ha := factorsOf_value ρ a.extent
    simp only [extentOf, List.foldr_cons] at ih ⊢
    simp only [extents, List.map_cons, List.prod_cons, List.map_append, List.prod_append] at ih ⊢
    rw [← ha, ← ih]
    ring

private theorem erase1_perm {e : CExpr} : ∀ {bs r : List CExpr}, erase1 e bs = some r → bs.Perm (e :: r)
  | [], r, h => by simp [erase1] at h
  | b :: bs, r, h => by
    by_cases hb : e.beq b = true
    · simp only [erase1, hb, ite_true, Option.some.injEq] at h
      subst h
      rw [CExpr.beq_eq e b hb]
    · simp only [erase1, hb, Bool.false_eq_true, ite_false, Option.map_eq_some_iff] at h
      obtain ⟨r0, h0, rfl⟩ := h
      exact ((erase1_perm h0).cons b).trans (List.Perm.swap e b r0)

private theorem minus_perm : ∀ {as bs r : List CExpr}, minus as bs = some r → bs.Perm (as ++ r)
  | [], bs, r, h => by simp [minus] at h; simp [h]
  | a :: as, bs, r, h => by
    simp only [minus, Option.bind_eq_some_iff] at h
    obtain ⟨r1, h1, h2⟩ := h
    exact (erase1_perm h1).trans ((minus_perm h2).cons a)

/-- `same` extents have equal products at every shape. -/
theorem same_prod (ρ : String → Int) {xs ys : List Axis} (h : same (extentOf xs) (extentOf ys) = true) :
    (extents ρ xs).prod = (extents ρ ys).prod := by
  simp only [same, Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨hc, hm⟩ := h
  split at hm
  · rename_i hs
    rw [← extentOf_value, ← extentOf_value, hc, ((minus_perm hs).map _).prod_eq]
    simp
  · simp at hm

/-! ### The grouping -/

/-- `groups` splits both axis lists, after its open groups, into consecutive groups that are `same`. -/
theorem groups_sound (xs ys gx gy : List Axis) {gs : List (List Axis × List Axis)}
    (h : groups xs ys gx gy = some gs) :
    (gs.map (·.1)).flatten = gx ++ xs ∧ (gs.map (·.2)).flatten = gy ++ ys ∧
      ∀ g ∈ gs, same (extentOf g.1) (extentOf g.2) = true := by
  fun_induction groups xs ys gx gy generalizing gs with
  | case1 gx gy he =>
    simp only [Option.some.injEq] at h
    subst h
    simp only [Bool.and_eq_true, List.isEmpty_iff] at he
    simp [he.1, he.2]
  | case2 | case7 | case8 => simp at h
  | case3 gx gy x xs' ys _ gx' hs ih =>
    obtain ⟨rest, hr, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨h1, h2, h3⟩ := ih hr
    exact ⟨by simp [h1, gx'], by simpa using h2, List.forall_mem_cons.mpr ⟨hs, h3⟩⟩
  | case4 gx gy x xs' ys _ gx' _ ih =>
    obtain ⟨h1, h2, h3⟩ := ih h
    exact ⟨by simp [h1, gx'], h2, h3⟩
  | case5 gx gy x xs' _ y ys' _ gy' hs ih =>
    obtain ⟨rest, hr, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨h1, h2, h3⟩ := ih hr
    exact ⟨by simpa using h1, by simp [h2, gy'], List.forall_mem_cons.mpr ⟨hs, h3⟩⟩
  | case6 gx gy x xs' _ y ys' _ gy' _ ih =>
    obtain ⟨h1, h2, h3⟩ := ih h
    exact ⟨h1, by simp [h2, gy'], h3⟩
  | case9 gx gy y ys' gy' hs ih =>
    obtain ⟨rest, hr, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨h1, h2, h3⟩ := ih hr
    exact ⟨by simpa using h1, by simp [h2, gy'], List.forall_mem_cons.mpr ⟨hs, h3⟩⟩
  | case10 gx gy y ys' gy' _ ih =>
    obtain ⟨h1, h2, h3⟩ := ih h
    exact ⟨h1, by simp [h2, gy'], h3⟩

/-! ### Row-major indices -/

private theorem flat_cons (e : Int) (es : List Int) (i : Nat) (is : List Nat) :
    flat (e :: es) (i :: is) = i * es.prod + flat es is := rfl

private theorem valid_length {is : List Nat} {es : List Int} (h : Valid is es) : is.length = es.length :=
  List.Forall₂.length_eq h

private theorem flat_bounds : ∀ {is : List Nat} {es : List Int}, Valid is es → 0 ≤ flat es is ∧ flat es is < es.prod
  | [], [], _ => by simp [flat]
  | i :: is, e :: es, h => by
    obtain ⟨hi, hr⟩ := List.forall₂_cons.mp h
    obtain ⟨h0, h1⟩ := flat_bounds hr
    rw [flat_cons, List.prod_cons]
    have hq : 0 < es.prod := by omega
    constructor
    · exact add_nonneg (mul_nonneg (by positivity) hq.le) h0
    · nlinarith
  | [], _ :: _, h => by cases h
  | _ :: _, [], h => by cases h

private theorem flat_append : ∀ {is : List Nat} {es : List Int} (js : List Nat) (fs : List Int),
    is.length = es.length → flat (es ++ fs) (is ++ js) = flat es is * fs.prod + flat fs js
  | [], [], js, fs, _ => by simp [flat]
  | i :: is, e :: es, js, fs, h => by
    simp only [List.cons_append, flat_cons, List.prod_append]
    rw [flat_append js fs (by simpa using h)]
    ring
  | [], _ :: _, _, _, h => by simp at h
  | _ :: _, [], _, _, h => by simp at h

private theorem flat_surj : ∀ (es : List Int) (n : Int), (∀ e ∈ es, 0 < e) → 0 ≤ n → n < es.prod →
    ∃ is, Valid is es ∧ flat es is = n
  | [], n, _, h0, h1 => ⟨[], List.Forall₂.nil, by simp [flat] at h1 ⊢; omega⟩
  | e :: es, n, hp, h0, h1 => by
    have he : 0 < e := hp e List.mem_cons_self
    have hq : 0 < es.prod := List.prod_pos fun a ha => hp a (List.mem_cons_of_mem _ ha)
    obtain ⟨is, hv, hf⟩ := flat_surj es (n % es.prod) (fun a ha => hp a (List.mem_cons_of_mem _ ha))
      (Int.emod_nonneg _ hq.ne') (Int.emod_lt_of_pos _ hq)
    have hd0 : 0 ≤ n / es.prod := Int.ediv_nonneg h0 hq.le
    have hd1 : n / es.prod < e := by
      rw [Int.ediv_lt_iff_lt_mul hq]
      simpa [List.prod_cons, mul_comm] using h1
    refine ⟨(n / es.prod).toNat :: is, List.Forall₂.cons (by omega) hv, ?_⟩
    rw [flat_cons, hf, Int.toNat_of_nonneg hd0, mul_comm]
    exact Int.mul_ediv_add_emod n es.prod

private theorem valid_append {is js : List Nat} {es fs : List Int} (h1 : Valid is es) (h2 : Valid js fs) :
    Valid (is ++ js) (es ++ fs) := List.rel_append h1 h2

private theorem valid_split : ∀ {is : List Nat} {es fs : List Int}, Valid is (es ++ fs) →
    ∃ i1 i2, is = i1 ++ i2 ∧ Valid i1 es ∧ Valid i2 fs
  | is, [], fs, h => ⟨[], is, rfl, List.Forall₂.nil, h⟩
  | i :: is, e :: es, fs, h => by
    obtain ⟨hi, hr⟩ := List.forall₂_cons.mp h
    obtain ⟨i1, i2, rfl, h1, h2⟩ := valid_split hr
    exact ⟨i :: i1, i2, rfl, List.Forall₂.cons hi h1, h2⟩
  | [], _ :: _, _, h => by cases h

private theorem valid_pos : ∀ {is : List Nat} {es : List Int}, Valid is es → ∀ e ∈ es, 0 < e
  | _, _, List.Forall₂.nil => by simp
  | _, _, List.Forall₂.cons hi hr => by
    intro e he
    rcases List.mem_cons.mp he with rfl | he
    · omega
    · exact valid_pos hr e he

private theorem agree_append : ∀ {as bs : List Axis} {i1 i2 j1 j2 : List Nat},
    i1.length = as.length → j1.length = as.length →
    (Agree (as ++ bs) (i1 ++ i2) (j1 ++ j2) ↔ Agree as i1 j1 ∧ Agree bs i2 j2)
  | [], bs, [], i2, [], j2, _, _ => by simp [Agree]
  | a :: as, bs, i :: i1, i2, j :: j1, j2, h1, h2 => by
    simp only [List.cons_append, Agree]
    rw [agree_append (by simpa using h1) (by simpa using h2), and_assoc]
  | [], _, _ :: _, _, _, _, h, _ => by simp at h
  | [], _, [], _, _ :: _, _, _, h => by simp at h
  | _ :: _, _, [], _, _, _, h, _ => by simp at h
  | _ :: _, _, _ :: _, _, [], _, _, h => by simp at h

private theorem agree_blind : ∀ {as : List Axis} {is js : List Nat}, is.length = as.length →
    js.length = as.length → (∀ a ∈ as, a.seen = false) → Agree as is js
  | [], [], [], _, _, _ => trivial
  | a :: as, i :: is, j :: js, h1, h2, hs => by
    refine ⟨fun h => by simp [hs a List.mem_cons_self] at h, ?_⟩
    exact agree_blind (by simpa using h1) (by simpa using h2) fun b hb => hs b (List.mem_cons_of_mem _ hb)
  | [], _ :: _, _, h, _, _ => by simp at h
  | [], [], _ :: _, _, h, _ => by simp at h
  | _ :: _, [], _, h, _, _ => by simp at h
  | _ :: _, _ :: _, [], _, h, _ => by simp at h

private theorem agree_seen : ∀ {as : List Axis} {is js : List Nat}, is.length = as.length →
    js.length = as.length → (∀ a ∈ as, a.seen = true) → Agree as is js → is = js
  | [], [], [], _, _, _, _ => rfl
  | a :: as, i :: is, j :: js, h1, h2, hs, ⟨hh, hr⟩ => by
    rw [hh (hs a List.mem_cons_self),
      agree_seen (by simpa using h1) (by simpa using h2) (fun b hb => hs b (List.mem_cons_of_mem _ hb)) hr]
  | [], _ :: _, _, h, _, _, _ => by simp at h
  | [], [], _ :: _, _, h, _, _ => by simp at h
  | _ :: _, [], _, h, _, _, _ => by simp at h
  | _ :: _, _ :: _, [], _, h, _, _ => by simp at h

private theorem agree_refl : ∀ {as : List Axis} {is : List Nat}, is.length = as.length → Agree as is is
  | [], [], _ => trivial
  | _ :: _, _ :: _, h => ⟨fun _ => rfl, agree_refl (by simpa using h)⟩
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h

/-! ### Cover -/

private theorem groups_cover (ρ : String → Int) : ∀ (gs : List (List Axis × List Axis)),
    (∀ g ∈ gs, (extents ρ g.1).prod = (extents ρ g.2).prod) →
    (∀ g ∈ gs, (!g.1.any (·.seen) || g.2.all (·.seen)) = true) →
    let X := (gs.map (·.1)).flatten
    let Y := (gs.map (·.2)).flatten
    (∀ e ∈ extents ρ Y, 0 < e) →
    (extents ρ X).prod = (extents ρ Y).prod ∧
    ∀ i, Valid i (extents ρ X) → ∃ j, Valid j (extents ρ Y) ∧ flat (extents ρ Y) j = flat (extents ρ X) i ∧
      ∀ j', Valid j' (extents ρ Y) → Agree Y j j' →
        ∃ i', Valid i' (extents ρ X) ∧ flat (extents ρ X) i' = flat (extents ρ Y) j' ∧ Agree X i i'
  | [], _, _, _ => by
    refine ⟨by simp, fun i hi => ⟨[], List.Forall₂.nil, ?_, fun j' _ _ => ⟨i, hi, ?_, ?_⟩⟩⟩ <;>
      cases hi <;> simp [flat, Agree, extents]
  | (a, b) :: rest, hp, hc, hpos => by
    have hY0 : extents ρ ((((a, b) :: rest).map (·.2)).flatten) =
        extents ρ b ++ extents ρ (rest.map (·.2)).flatten := by simp [extents]
    rw [hY0] at hpos
    obtain ⟨hr, ih⟩ := groups_cover ρ rest (fun g hg => hp g (List.mem_cons_of_mem _ hg))
      (fun g hg => hc g (List.mem_cons_of_mem _ hg)) (fun e he => hpos e (List.mem_append_right _ he))
    set X := (((a, b) :: rest).map (·.1)).flatten with hXd
    set Y := (((a, b) :: rest).map (·.2)).flatten with hYd
    have hab : (extents ρ a).prod = (extents ρ b).prod := hp (a, b) List.mem_cons_self
    have hX : extents ρ X = extents ρ a ++ extents ρ (rest.map (·.1)).flatten := by simp [hXd, extents]
    have hY : extents ρ Y = extents ρ b ++ extents ρ (rest.map (·.2)).flatten := by simp [hYd, extents]
    have hXa : X = a ++ (rest.map (·.1)).flatten := by simp [hXd]
    have hYb : Y = b ++ (rest.map (·.2)).flatten := by simp [hYd]
    refine ⟨by rw [hX, hY, List.prod_append, List.prod_append, hab, hr], ?_⟩
    intro i hi
    rw [hX] at hi
    obtain ⟨i1, i2, rfl, hi1, hi2⟩ := valid_split hi
    have hla : i1.length = a.length := by simpa [extents] using valid_length hi1
    obtain ⟨b0, b1⟩ := flat_bounds hi1
    have hbpos : ∀ e ∈ extents ρ b, 0 < e := fun e he => hpos e (List.mem_append_left _ he)
    obtain ⟨j1, hj1, hf1⟩ := flat_surj (extents ρ b) (flat (extents ρ a) i1) hbpos b0 (hab ▸ b1)
    obtain ⟨j2, hj2, hf2, hback⟩ := ih i2 hi2
    have hlb : j1.length = b.length := by simpa [extents] using valid_length hj1
    refine ⟨j1 ++ j2, hY ▸ valid_append hj1 hj2, ?_, ?_⟩
    · rw [hX, hY, flat_append _ _ (valid_length hi1), flat_append _ _ (valid_length hj1), hf1, hf2, hr]
    intro j' hj' hag
    rw [hY] at hj'
    obtain ⟨j1', j2', rfl, hj1', hj2'⟩ := valid_split hj'
    have hlb' : j1'.length = b.length := by simpa [extents] using valid_length hj1'
    rw [hYb, agree_append hlb hlb'] at hag
    obtain ⟨i2', hi2', hg2, ha2⟩ := hback j2' hj2' hag.2
    -- this group: fixed where an input axis is seen, else any input entry of the same offset
    obtain ⟨i1', hi1', hg1, ha1⟩ : ∃ i1', Valid i1' (extents ρ a) ∧ flat (extents ρ a) i1' = flat (extents ρ b) j1' ∧
        Agree a i1 i1' := by
      have hcov := hc (a, b) List.mem_cons_self
      by_cases hs : a.any (·.seen) = true
      · have hall : ∀ y ∈ b, y.seen = true := by simpa [hs] using hcov
        rw [← agree_seen hlb hlb' hall hag.1]
        exact ⟨i1, hi1, hf1.symm, agree_refl hla⟩
      · obtain ⟨c0, c1⟩ := flat_bounds hj1'
        obtain ⟨i1', hv, hf⟩ := flat_surj (extents ρ a) (flat (extents ρ b) j1') (valid_pos hi1) c0 (hab ▸ c1)
        refine ⟨i1', hv, hf, agree_blind hla (by simpa [extents] using valid_length hv) ?_⟩
        simpa using hs
    refine ⟨i1' ++ i2', hX ▸ valid_append hi1' hi2', ?_, ?_⟩
    · rw [hX, hY, flat_append _ _ (valid_length hi1'), flat_append _ _ (valid_length hj1'), hg1, hg2, hr]
    · rw [hXa, agree_append hla (by simpa [extents] using valid_length hi1')]
      exact ⟨ha1, ha2⟩

/-- The fold keeps its first axis and sees every other output axis: it covers, at equal totals. -/
theorem headKept_cover (ρ : String → Int) {xs ys : List Axis} (h : headKept xs ys = true)
    (htot : (extents ρ xs).prod = (extents ρ ys).prod) (hpos : ∀ e ∈ extents ρ ys, 0 < e) :
    ∀ i, Valid i (extents ρ xs) → ∃ j, Valid j (extents ρ ys) ∧ flat (extents ρ ys) j = flat (extents ρ xs) i ∧
      ∀ j', Valid j' (extents ρ ys) → Agree ys j j' →
        ∃ i', Valid i' (extents ρ xs) ∧ flat (extents ρ xs) i' = flat (extents ρ ys) j' ∧ Agree xs i i' := by
  match xs, ys, h with
  | x :: xs', y :: ys', h =>
    simp only [headKept, Bool.and_eq_true, List.all_eq_true] at h
    obtain ⟨⟨hxy, hs⟩, hall⟩ := h
    have he : x.extent.valueWith ρ = y.extent.valueWith ρ := by rw [CExpr.beq_eq _ _ hxy]
    have hy : 0 < y.extent.valueWith ρ := hpos _ (by simp [extents])
    have hpos' : ∀ e ∈ extents ρ ys', 0 < e := fun e he' => hpos e (List.mem_cons_of_mem _ he')
    have htail : (extents ρ xs').prod = (extents ρ ys').prod := by
      simp only [extents, List.map_cons, List.prod_cons] at htot
      rw [he] at htot
      exact Int.eq_of_mul_eq_mul_left hy.ne' htot
    have hlt : ∀ c : Nat, (c : Int) < x.extent.valueWith ρ → (c : Int) < y.extent.valueWith ρ := fun c hc => he ▸ hc
    simp only [extents] at htail
    intro i hi
    obtain ⟨a, i', rfl, ha, hi'⟩ : ∃ a i', i = a :: i' ∧ (a : Int) < x.extent.valueWith ρ ∧
        Valid i' (extents ρ xs') := by
      cases hi with
      | cons ha hr => exact ⟨_, _, rfl, ha, hr⟩
    obtain ⟨b0, b1⟩ := flat_bounds hi'
    obtain ⟨j', hj', hf⟩ := flat_surj (extents ρ ys') (flat (extents ρ xs') i') hpos' b0 (htail ▸ b1)
    refine ⟨a :: j', List.Forall₂.cons (hlt a ha) hj', ?_, ?_⟩
    · simp only [extents, List.map_cons, flat_cons] at hf ⊢
      rw [hf, htail]
    intro k hk hag
    cases hk with
    | cons hb hk' =>
      rename_i b k'
      obtain ⟨hab, hag'⟩ := hag
      have hk : j' = k' := agree_seen (by simpa [extents] using valid_length hj')
        (by simpa [extents] using valid_length hk') (fun z hz => by simpa using hall z hz) hag'
      subst hk
      refine ⟨b :: i', List.Forall₂.cons (he ▸ hb : (b : Int) < x.extent.valueWith ρ) hi', ?_, ?_⟩
      · simp only [extents, List.map_cons, flat_cons] at hf ⊢
        rw [hf, htail]
      · refine ⟨fun hx => hab ?_, agree_refl (by simpa [extents] using valid_length hi')⟩
        simpa [hx] using hs
  | [], _, h => simp [headKept] at h
  | _ :: _, [], h => simp [headKept] at h

/-- `foldCovers` is sound: where it holds of a row-major fold of the axes `xs` into `ys` of equal totals (output
    extents positive at the shape `ρ`), every input entry `i` has an output entry `j` (its image) such that every
    output entry `j'` agreeing with `j` on the seen output axes is the image of an input entry agreeing with `i` on the
    seen input axes. -/
theorem foldCovers_sound (ρ : String → Int) {xs ys : List Axis} (h : foldCovers xs ys = true)
    (htot : (extents ρ xs).prod = (extents ρ ys).prod) (hpos : ∀ e ∈ extents ρ ys, 0 < e) :
    ∀ i, Valid i (extents ρ xs) → ∃ j, Valid j (extents ρ ys) ∧ flat (extents ρ ys) j = flat (extents ρ xs) i ∧
      ∀ j', Valid j' (extents ρ ys) → Agree ys j j' →
        ∃ i', Valid i' (extents ρ xs) ∧ flat (extents ρ xs) i' = flat (extents ρ ys) j' ∧ Agree xs i i' := by
  unfold foldCovers at h
  by_cases hk : headKept xs ys = true
  · exact headKept_cover ρ hk htot hpos
  simp only [hk, Bool.false_or] at h
  split at h
  · rename_i gs hg
    obtain ⟨h1, h2, h3⟩ := groups_sound xs ys [] [] hg
    simp only [List.nil_append] at h1 h2
    rw [← h1, ← h2]
    exact (groups_cover ρ gs (fun g hg => same_prod ρ (h3 g hg)) (List.all_eq_true.mp h)
      (by rw [h2]; exact hpos)).2
  · simp at h

end TensorEngine.Core.Reads
