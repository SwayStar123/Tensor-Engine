/- Soundness of AX's axis typing (`Core/Axes.lean`): the merge-join is a commutative, associative join with `U` neutral;
   reshape typing invents no sort; the typing agrees with `Ix.outExts` on extents. -/
import TensorEngine.Core.Axes

namespace TensorEngine.Core.Axes

open TensorEngine.Core.Ext TensorEngine.Core.Ix

/-! ### The join -/

theorem tag_join_comm (a b : Tag) : a.join b = b.join a := by
  obtain ⟨sa, fa⟩ := a
  obtain ⟨sb, fb⟩ := b
  cases sa <;> cases sb <;> cases fa <;> cases fb <;> rfl

theorem tag_join_assoc (a b c : Tag) : (a.join b).bind (·.join c) = (b.join c).bind (a.join ·) := by
  obtain ⟨sa, fa⟩ := a
  obtain ⟨sb, fb⟩ := b
  obtain ⟨sc, fc⟩ := c
  cases sa <;> cases sb <;> cases sc <;> cases fa <;> cases fb <;> cases fc <;> rfl

theorem tag_join_u_left (t : Tag) : Tag.join (AxSort.U, true) t = some t := by
  obtain ⟨s, f⟩ := t
  cases s <;> cases f <;> rfl

theorem tag_join_u_right (t : Tag) : Tag.join t (AxSort.U, true) = some t := by
  rw [tag_join_comm]
  exact tag_join_u_left t

theorem joinTags_u (acc : Tag) (l₁ l₂ : List Tag) :
    joinTags acc (l₁ ++ (AxSort.U, true) :: l₂) = joinTags acc (l₁ ++ l₂) := by
  induction l₁ generalizing acc with
  | nil => simp [joinTags, tag_join_u_right]
  | cons t ts ih =>
    simp only [List.cons_append, joinTags]
    cases h : acc.join t with
    | none => rfl
    | some a => exact ih a

theorem joinSort_nil : joinSort [] = some .U := rfl

theorem joinSort_single (a : Atom) : joinSort [a] = some a.sort := by
  obtain ⟨s, e, o⟩ := a
  cases s <;> rfl

/-! ### Reshape segments -/

theorem take1_append {α : Type} (b : Bool) (cur l c' l' : List α) (h : take1 b cur l = some (c', l')) :
    c' ++ l' = cur ++ l := by
  cases l <;> cases b <;> simp [take1] at h <;> (obtain ⟨rfl, rfl⟩ := h; simp)

/-- The segments partition the input atoms and the outputs in order, and each has equal products at every build. -/
theorem segments_spec (builds : List (String → Int)) : ∀ (fuel : Nat) (ca : List Atom) (co : List Out)
    (ins : List Atom) (outs : List Out) (r : List (List Atom × List Out)),
    segments builds fuel ca co ins outs = some r →
    r.flatMap (·.1) = ca ++ ins ∧ r.flatMap (·.2) = co ++ outs ∧ ∀ s ∈ r, eqP builds s.1 s.2 = true := by
  intro fuel
  induction fuel with
  | zero => intro ca co ins outs r h; simp [segments] at h
  | succ n ih =>
    intro ca co ins outs r h
    unfold segments at h
    dsimp only at h
    split at h
    · rename_i hc
      obtain ⟨r', hr', rfl⟩ := Option.map_eq_some_iff.mp h
      obtain ⟨h1, h2, h3⟩ := ih _ _ _ _ _ hr'
      simp only [Bool.and_eq_true] at hc
      refine ⟨by simp [h1], by simp [h2], ?_⟩
      intro s hs
      rcases List.mem_cons.mp hs with rfl | hs
      · exact hc.2
      · exact h3 s hs
    · split at h
      · rename_i hn hd
        cases h
        simp only [Bool.and_eq_true, Bool.not_eq_true'] at hd
        simp_all
      · cases hp : pick builds (!ca.isEmpty || !co.isEmpty) ca co ins outs with
        | none => simp [hp] at h
        | some p =>
          obtain ⟨ti, to⟩ := p
          cases h1 : take1 ti ca ins with
          | none => simp [hp, h1] at h
          | some q =>
            obtain ⟨ca', ins'⟩ := q
            cases h2 : take1 to co outs with
            | none => simp [hp, h1, h2] at h
            | some q' =>
              obtain ⟨co', outs'⟩ := q'
              simp [hp, h1, h2] at h
              obtain ⟨a1, a2, a3⟩ := ih _ _ _ _ _ h
              have e1 := take1_append _ _ _ _ _ h1
              have e2 := take1_append _ _ _ _ _ h2
              exact ⟨by rw [a1, e1], by rw [a2, e2], a3⟩

/-! ### Reshape typing -/

theorem eval_extProd (ρ : String → Int) : ∀ es : List Ext, (extProd es).eval ρ = (es.map (·.eval ρ)).foldr (· * ·) 1
  | [] => rfl
  | [e] => by simp [extProd]
  | e :: e' :: es => by
    have := eval_extProd ρ (e' :: es)
    simp only [extProd, Ext.eval, this, List.map_cons, List.foldr_cons]

theorem eval_slotExt (ρ : String → Int) (σ : Slot) : (slotExt σ).eval ρ = prodA ρ σ := by
  simp [slotExt, eval_extProd, prodA, List.map_map, Function.comp_def]

theorem slotExt_single (a : Atom) : slotExt [a] = a.ext := rfl

theorem freshSlots_sort (site : Nat) (s : AxSort) (as : List Atom) (os : List Out) :
    ∀ (l : List Out) (k : Nat) (res : List Slot), freshSlots site s as os k l = some res →
      ∀ σ ∈ res, ∀ o ∈ σ, o.sort = s := by
  intro l
  induction l with
  | nil => intro k res h; simp [freshSlots] at h; subst h; simp
  | cons o r ih =>
    intro k res h
    simp only [freshSlots] at h
    cases he : outExt as os o.ext with
    | none => simp [he] at h
    | some e =>
      cases hr : freshSlots site s as os (k + 1) r with
      | none => simp [he, hr] at h
      | some rest =>
        simp [he, hr] at h
        subst h
        intro σ hσ a ha
        rcases List.mem_cons.mp hσ with rfl | hσ
        · simp at ha; subst ha; rfl
        · exact ih _ _ hr σ hσ a ha

theorem freshSlots_ext (site : Nat) (s : AxSort) (as : List Atom) (os : List Out) :
    ∀ (l : List Out) (k : Nat) (res : List Slot), freshSlots site s as os k l = some res →
      (∀ o ∈ l, o.ext ≠ .lit (-1)) → res.map slotExt = l.map (·.ext) := by
  intro l
  induction l with
  | nil => intro k res h; simp [freshSlots] at h; subst h; simp
  | cons o r ih =>
    intro k res h hne
    simp only [freshSlots] at h
    have ho : o.ext ≠ .lit (-1) := hne o (by simp)
    cases hr : freshSlots site s as os (k + 1) r with
    | none => simp [outExt, ho, hr] at h
    | some rest =>
      simp [outExt, ho, hr] at h
      subst h
      simp [slotExt_single, ih _ _ hr (fun o' ho' => hne o' (by simp [ho']))]

theorem eqP_at {builds : List (String → Int)} {as : List Atom} {os : List Out} (h : eqP builds as os = true)
    {ρ : String → Int} (hρ : ρ ∈ builds) : prodA ρ as = prodO ρ os := by
  simp only [eqP, List.all_eq_true, beq_iff_eq] at h
  exact h ρ hρ

/-- No sort is invented by a segment: every atom's sort is the join of some of the segment's input atoms (one for a
    merge or split, the segment's for a carry, none for a fresh unit). -/
theorem segSlots_sorts {site k : Nat} {as : List Atom} {os : List Out} {s : List Slot}
    (h : segSlots site k as os = some s) :
    ∀ σ ∈ s, ∀ o ∈ σ, ∃ S, S.Sublist as ∧ joinSort S = some o.sort := by
  unfold segSlots at h
  split at h
  · by_cases he : as.isEmpty = true
    · simp only [he, ite_true] at h
      obtain ⟨e, -, rfl⟩ := Option.map_eq_some_iff.mp h
      intro σ hσ o ho
      simp at hσ
      subst hσ
      simp at ho
      subst ho
      exact ⟨[], List.nil_sublist _, rfl⟩
    · simp only [he] at h
      simp at h
      subst h
      intro σ hσ o ho
      simp at hσ
      subst hσ
      exact ⟨[o], List.singleton_sublist.mpr ho, joinSort_single o⟩
  · cases hj : joinSort as with
    | none => simp [hj] at h
    | some s0 =>
      simp only [hj, Option.bind_some] at h
      intro σ hσ o ho
      exact ⟨as, List.Sublist.refl _, by rw [hj, freshSlots_sort _ _ _ _ _ _ _ h σ hσ o ho]⟩

theorem segSlots_ext {builds : List (String → Int)} {site k : Nat} {as : List Atom} {os : List Out} {s : List Slot}
    (h : segSlots site k as os = some s) (hos : ∀ o ∈ os, o.ext ≠ .lit (-1) ∧ o.val = o.ext.eval)
    (he : eqP builds as os = true) :
    ∀ ρ ∈ builds, (s.map slotExt).map (·.eval ρ) = os.map (·.ext.eval ρ) := by
  intro ρ hρ
  unfold segSlots at h
  split at h
  · rename_i o
    obtain ⟨hne, hv⟩ := hos o (by simp)
    by_cases hemp : as.isEmpty = true
    · simp only [hemp, ite_true] at h
      obtain ⟨e, he', rfl⟩ := Option.map_eq_some_iff.mp h
      simp [outExt, hne] at he'
      subst he'
      simp [slotExt_single]
    · simp only [hemp] at h
      simp at h
      subst h
      have := eqP_at he hρ
      simp [prodO, hv] at this
      simp [eval_slotExt, this]
  · cases hj : joinSort as with
    | none => simp [hj] at h
    | some s0 =>
      simp only [hj, Option.bind_some] at h
      rw [freshSlots_ext _ _ _ _ _ _ _ h (fun o ho => (hos o ho).1)]
      simp

theorem segTys_sorts {site : Nat} : ∀ (segs : List (List Atom × List Out)) (k : Nat) (τ : Ty),
    segTys site k segs = some τ →
    ∀ σ ∈ τ, ∀ o ∈ σ, ∃ S, S.Sublist (segs.flatMap (·.1)) ∧ joinSort S = some o.sort := by
  intro segs
  induction segs with
  | nil => intro k τ h; simp [segTys] at h; subst h; simp
  | cons seg rest ih =>
    intro k τ h
    obtain ⟨as, os⟩ := seg
    simp only [segTys] at h
    cases hs : segSlots site k as os with
    | none => simp [hs] at h
    | some sl =>
      cases hr : segTys site (k + os.length) rest with
      | none => simp [hs, hr] at h
      | some rs =>
        simp [hs, hr] at h
        subst h
        intro σ hσ o ho
        rcases List.mem_append.mp hσ with hσ | hσ
        · obtain ⟨S, hS, hj⟩ := segSlots_sorts hs σ hσ o ho
          exact ⟨S, by simpa using hS.trans (List.sublist_append_left _ _), hj⟩
        · obtain ⟨S, hS, hj⟩ := ih _ _ hr σ hσ o ho
          exact ⟨S, by simpa using hS.trans (List.sublist_append_right _ _), hj⟩

theorem segTys_ext {builds : List (String → Int)} {site : Nat} :
    ∀ (segs : List (List Atom × List Out)) (k : Nat) (τ : Ty), segTys site k segs = some τ →
    (∀ seg ∈ segs, (∀ o ∈ seg.2, o.ext ≠ .lit (-1) ∧ o.val = o.ext.eval) ∧ eqP builds seg.1 seg.2 = true) →
    ∀ ρ ∈ builds, (τ.map slotExt).map (·.eval ρ) = (segs.flatMap (·.2)).map (·.ext.eval ρ) := by
  intro segs
  induction segs with
  | nil => intro k τ h; simp [segTys] at h; subst h; simp
  | cons seg rest ih =>
    intro k τ h hseg ρ hρ
    obtain ⟨as, os⟩ := seg
    simp only [segTys] at h
    cases hs : segSlots site k as os with
    | none => simp [hs] at h
    | some sl =>
      cases hr : segTys site (k + os.length) rest with
      | none => simp [hs, hr] at h
      | some rs =>
        simp [hs, hr] at h
        subst h
        have h1 := hseg (as, os) (by simp)
        have := segSlots_ext hs h1.1 h1.2 ρ hρ
        have h2 := ih _ _ hr (fun seg hs' => hseg seg (by simp [hs'])) ρ hρ
        simp only [List.map_append, List.flatMap_cons] at *
        rw [this, h2]

theorem mkOuts_exts {builds : List (String → Int)} {ins : List Atom} {outs : List Ext} {os : List Out}
    (h : mkOuts builds ins outs = some os) (hn : Ext.lit (-1) ∉ outs) :
    os.map (·.ext) = outs ∧ ∀ o ∈ os, o.ext ≠ .lit (-1) ∧ o.val = o.ext.eval := by
  unfold mkOuts at h
  dsimp only at h
  split at h
  · cases h
    have hne : ∀ e ∈ outs, (e == Ext.lit (-1)) = false := by
      intro e he
      cases hb : (e == Ext.lit (-1)) with
      | false => rfl
      | true =>
        have hc : e = Ext.lit (-1) := by simpa using hb
        subst hc
        exact absurd he hn
    refine ⟨?_, ?_⟩
    · rw [List.map_map]
      refine (List.map_congr_left fun e he => ?_).trans (List.map_id outs)
      simp [Function.comp, hne e he]
    · intro o ho
      obtain ⟨e, he, rfl⟩ := List.mem_map.mp ho
      simp [hne e he]
      intro h; exact hn (h ▸ he)
  · cases h

/-- A reshape invents no sort: each output atom's sort is the join of some of the input atoms' sorts. -/
theorem reshape_sorts {site : Nat} {builds : List (String → Int)} {σs : List Slot} {outs : List Ext} {τ : Ty}
    (h : reshape site builds σs outs = some τ) :
    ∀ σ ∈ τ, ∀ o ∈ σ, ∃ S, S.Sublist σs.flatten ∧ joinSort S = some o.sort := by
  cases hm : mkOuts builds σs.flatten outs with
  | none => simp [reshape, hm] at h
  | some os =>
    cases hg : segments builds (2 * (σs.flatten.length + os.length) + 2) [] [] σs.flatten os with
    | none => simp only [reshape, hm, hg, Option.bind_some, Option.bind_none] at h; cases h
    | some segs =>
      simp only [reshape, hm, hg, Option.bind_some] at h
      have := (segments_spec _ _ _ _ _ _ _ hg).1
      intro σ hσ o ho
      obtain ⟨S, hS, hj⟩ := segTys_sorts segs 0 τ h σ hσ o ho
      exact ⟨S, by simpa [this] using hS, hj⟩

/-- A reshape's output slots have the requested extents at every build (an inferred `.lit (-1)` excluded). -/
theorem reshape_ext {site : Nat} {builds : List (String → Int)} {σs : List Slot} {outs : List Ext} {τ : Ty}
    (h : reshape site builds σs outs = some τ) (hn : Ext.lit (-1) ∉ outs) :
    ∀ ρ ∈ builds, (τ.map slotExt).map (·.eval ρ) = outs.map (·.eval ρ) := by
  cases hm : mkOuts builds σs.flatten outs with
  | none => simp [reshape, hm] at h
  | some os =>
    cases hg : segments builds (2 * (σs.flatten.length + os.length) + 2) [] [] σs.flatten os with
    | none => simp only [reshape, hm, hg, Option.bind_some, Option.bind_none] at h; cases h
    | some segs =>
      simp only [reshape, hm, hg, Option.bind_some] at h
      obtain ⟨-, h2, h3⟩ := segments_spec _ _ _ _ _ _ _ hg
      obtain ⟨he, hw⟩ := mkOuts_exts hm hn
      intro ρ hρ
      rw [segTys_ext segs 0 τ h ?_ ρ hρ, h2, ← he]
      · simp
      · intro seg hseg
        refine ⟨fun o ho => hw o ?_, h3 seg hseg⟩
        have : o ∈ segs.flatMap (·.2) := List.mem_flatMap.mpr ⟨seg, hseg, ho⟩
        simpa [h2] using this

theorem map_insertIdx {α β : Type} (f : α → β) : ∀ (l : List α) (i : Nat) (a : α),
    (l.insertIdx i a).map f = (l.map f).insertIdx i (f a)
  | [], 0, a => by simp
  | [], i + 1, a => by simp
  | x :: l, 0, a => by simp
  | x :: l, i + 1, a => by simp [map_insertIdx f l i a]

theorem map_eraseIdx {α β : Type} (f : α → β) : ∀ (l : List α) (i : Nat),
    (l.eraseIdx i).map f = (l.map f).eraseIdx i
  | [], i => by simp
  | x :: l, 0 => by simp
  | x :: l, i + 1 => by simp [map_eraseIdx f l i]

theorem slotExt_nil : slotExt [] = .lit 1 := rfl

theorem map_slotExt_getD (τ : Ty) (i : Nat) : (τ.map slotExt).getD i (.lit 1) = slotExt (τ.getD i []) := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map]
  cases τ[i]? <;> rfl

theorem type_perm {site builds π} {x τ : Ty} (h : Ix.type site builds (.perm π) [x] = some τ) :
    Ix.outExts (.perm π) [x.map slotExt] = some (τ.map slotExt) := by
  simp only [Ix.type] at h
  split at h
  · cases h
    simp_all [Ix.outExts, Function.comp_def]
    intro a _
    cases x[a]? <;> rfl
  · cases h

theorem type_bc {site builds a e} {x τ : Ty} (h : Ix.type site builds (.bc a e) [x] = some τ) :
    Ix.outExts (.bc a e) [x.map slotExt] = some (τ.map slotExt) := by
  simp only [Ix.type] at h
  split at h
  · cases h
    simp_all [Ix.outExts, map_insertIdx, slotExt_single]
  · cases h

theorem type_drop {site builds a} {x τ : Ty} (h : Ix.type site builds (.drop a) [x] = some τ) :
    Ix.outExts (.drop a) [x.map slotExt] = some (τ.map slotExt) := by
  simp only [Ix.type] at h
  cases hx : x[a]? with
  | none => simp [hx] at h
  | some σ =>
    simp only [hx] at h
    split at h
    · cases h
      rename_i he
      simp [Ix.outExts, hx, he, map_eraseIdx]
    · cases h

/-! ### Unification and the other instructions -/

theorem unifyAtom_ext {a b x : Atom} (h : a.unify b = some x) : b.ext = a.ext ∧ x.ext = a.ext := by
  unfold Atom.unify at h
  split at h
  · rename_i he
    obtain ⟨t, -, rfl⟩ := Option.map_eq_some_iff.mp h
    exact ⟨he.symm, rfl⟩
  · cases h

theorem unify_ext : ∀ (s t u : Slot), unify s t = some u → t.map (·.ext) = s.map (·.ext) ∧ u.map (·.ext) = s.map (·.ext)
  | [], [], u, h => by simp [unify] at h; subst h; simp
  | [], _ :: _, u, h => by simp [unify] at h
  | _ :: _, [], u, h => by simp [unify] at h
  | a :: s, b :: t, u, h => by
    simp only [unify] at h
    cases ha : a.unify b with
    | none => simp [ha] at h
    | some x =>
      cases hr : unify s t with
      | none => simp [ha, hr] at h
      | some r =>
        simp [ha, hr] at h
        subst h
        obtain ⟨h1, h2⟩ := unifyAtom_ext ha
        obtain ⟨h3, h4⟩ := unify_ext s t r hr
        simp [h1, h2, h3, h4]

theorem unifyTy_ext : ∀ (s t u : Ty), unifyTy s t = some u →
    t.map (·.map (·.ext)) = s.map (·.map (·.ext)) ∧ u.map (·.map (·.ext)) = s.map (·.map (·.ext))
  | [], [], u, h => by simp [unifyTy] at h; subst h; simp
  | [], _ :: _, u, h => by simp [unifyTy] at h
  | _ :: _, [], u, h => by simp [unifyTy] at h
  | a :: s, b :: t, u, h => by
    simp only [unifyTy] at h
    cases ha : unify a b with
    | none => simp [ha] at h
    | some x =>
      cases hr : unifyTy s t with
      | none => simp [ha, hr] at h
      | some r =>
        simp [ha, hr] at h
        subst h
        obtain ⟨h1, h2⟩ := unify_ext _ _ _ ha
        obtain ⟨h3, h4⟩ := unifyTy_ext s t r hr
        simp [h1, h2, h3, h4]

theorem unifyTys_ext : ∀ (ts : List Ty) (s u : Ty), unifyTys s ts = some u →
    (∀ t ∈ ts, t.map (·.map (·.ext)) = s.map (·.map (·.ext))) ∧ u.map (·.map (·.ext)) = s.map (·.map (·.ext))
  | [], s, u, h => by simp [unifyTys] at h; subst h; simp
  | t :: ts, s, u, h => by
    simp only [unifyTys] at h
    cases hu : unifyTy s t with
    | none => simp [hu] at h
    | some v =>
      simp only [hu, Option.bind_some] at h
      obtain ⟨h1, h2⟩ := unifyTy_ext _ _ _ hu
      obtain ⟨h3, h4⟩ := unifyTys_ext ts v u h
      refine ⟨fun t' ht' => ?_, by rw [h4, h2]⟩
      rcases List.mem_cons.mp ht' with rfl | ht'
      · exact h1
      · rw [h3 t' ht', h2]

theorem type_aff {site builds a w} {x τ : Ty} (h : Ix.type site builds (.aff a w) [x] = some τ) :
    Ix.outExts (.aff a w) [x.map slotExt] = some (τ.map slotExt) := by
  simp only [Ix.type] at h
  cases hx : x[a]? with
  | none => simp [hx] at h
  | some σ =>
    simp only [hx] at h
    split at h
    · rename_i hw
      cases hj : joinSort σ with
      | none => simp [hj] at h
      | some s =>
        simp [hj] at h
        subst h
        simp [Ix.outExts, hx, hw, slotExt_single]
    · cases h

theorem set_case {site a n} {x τ : Ty}
    (h : (match x[a]? with
      | some σ => (joinSort σ).map fun s => x.set a [⟨s, n, .fresh site 0⟩]
      | none => none) = some τ) :
    a < x.length ∧ τ.map slotExt = (x.map slotExt).set a n := by
  cases hx : x[a]? with
  | none => simp [hx] at h
  | some σ =>
    simp only [hx] at h
    cases hj : joinSort σ with
    | none => simp [hj] at h
    | some s =>
      simp [hj] at h
      subst h
      exact ⟨(List.getElem?_eq_some_iff.mp hx).1, by simp [slotExt_single]⟩

theorem type_mod {site builds a n sh} {x τ : Ty} (h : Ix.type site builds (.mod a n sh) [x] = some τ) :
    Ix.outExts (.mod a n sh) [x.map slotExt] = some (τ.map slotExt) := by
  obtain ⟨ha, he⟩ := set_case h
  simp [Ix.outExts, ha, he]

theorem type_gat {site builds a n} {x τ : Ty} (h : Ix.type site builds (.gat a n) [x] = some τ) :
    Ix.outExts (.gat a n) [x.map slotExt] = some (τ.map slotExt) := by
  obtain ⟨ha, he⟩ := set_case h
  simp [Ix.outExts, ha, he]

theorem getD_map_slotExt (z : Ty) (a : Nat) (d : Ext) (h : a < z.length) :
    (z.map slotExt).getD a d = slotExt (z.getD a []) := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem h]

theorem slotExt_congr {σ σ' : Slot} (h : σ.map (·.ext) = σ'.map (·.ext)) : slotExt σ = slotExt σ' := by
  simp only [slotExt, h]

theorem map_slotExt (z : Ty) : z.map slotExt = (z.map (·.map (·.ext))).map extProd := by
  simp [slotExt, List.map_map, Function.comp_def]

theorem type_cat {site builds a} {x : Ty} {xs : List Ty} {τ : Ty}
    (h : Ix.type site builds (.cat a) (x :: xs) = some τ) :
    Ix.outExts (.cat a) ((x :: xs).map (·.map slotExt)) = some (τ.map slotExt) := by
  simp only [Ix.type] at h
  split at h
  · rename_i hc
    simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, beq_iff_eq] at hc
    obtain ⟨ha, hl⟩ := hc
    cases hj : joinSort ((x :: xs).flatMap (·.getD a [])) with
    | none => simp only [hj, Bind.bind, Option.bind] at h; cases h
    | some s =>
      cases hu : unifyTys (x.set a []) (xs.map (·.set a [])) with
      | none => simp only [hj, hu, Bind.bind, Option.bind] at h; cases h
      | some rest =>
        simp only [hj, hu, Bind.bind, Option.bind, Option.some.injEq] at h
        subst h
        obtain ⟨h1, h2⟩ := unifyTys_ext _ _ _ hu
        have hset : ∀ y : Ty, y ∈ x :: xs →
            (y.map slotExt).set a (.lit 0) = (x.map slotExt).set a (.lit 0) := by
          intro y hmem
          have e : (y.set a []).map slotExt = (x.set a []).map slotExt := by
            rcases List.mem_cons.mp hmem with rfl | hm
            · rfl
            · rw [map_slotExt, map_slotExt, h1 (y.set a []) (List.mem_map.mpr ⟨y, hm, rfl⟩)]
          simp only [List.map_set, slotExt_nil] at e
          have := congrArg (·.set a (Ext.lit 0)) e
          simpa [List.set_set] using this
        have hr : rest.map slotExt = (x.map slotExt).set a (.lit 1) := by
          rw [map_slotExt, h2, ← map_slotExt]
          simp [List.map_set, slotExt_nil]
        have hsum : ((x :: xs).map (·.map slotExt)).map (fun y => y.getD a (.lit 0)) =
            (x :: xs).map fun y => slotExt (y.getD a []) := by
          rw [List.map_map]
          exact List.map_congr_left fun y hy => by
            simp only [Function.comp_def]
            exact getD_map_slotExt y a _ (by rw [hl y hy]; exact ha)
        simp only [List.map_cons] at hsum
        simp only [List.map_cons, Ix.outExts]
        split
        · rw [Option.some.injEq, List.map_set, hr, slotExt_single, List.set_set]
          simp only [Ext.sum] at *
          rw [← hsum]
        · rename_i hcnd
          exfalso
          apply hcnd
          simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, beq_iff_eq, List.mem_cons,
            List.mem_map, forall_eq_or_imp, forall_exists_index, and_imp, forall_apply_eq_imp_iff₂]
          refine ⟨by simpa using ha, ⟨trivial, trivial⟩, fun y hy => ⟨?_, hset y (List.mem_cons_of_mem _ hy)⟩⟩
          simp [hl y (List.mem_cons_of_mem _ hy)]
  · cases h

/-- Every instruction's typing agrees with `Ix.outExts` on the slot extents: syntactically except a reshape, which
    agrees at every build by its certificate (an inferred `.lit (-1)` output excluded). -/
theorem type_outExts {site : Nat} {builds : List (String → Int)} {i : Ix} {τs : List Ty} {τ : Ty}
    (h : Ix.type site builds i τs = some τ) (hn : ∀ outs, i = .radix outs → Ext.lit (-1) ∉ outs) :
    ∃ es, Ix.outExts i (τs.map (·.map slotExt)) = some es ∧
      ∀ ρ ∈ builds, (τ.map slotExt).map (·.eval ρ) = es.map (·.eval ρ) := by
  have syn : ∀ {es : List Ext}, Ix.outExts i (τs.map (·.map slotExt)) = some es → es = τ.map slotExt →
      ∃ es, Ix.outExts i (τs.map (·.map slotExt)) = some es ∧
        ∀ ρ ∈ builds, (τ.map slotExt).map (·.eval ρ) = es.map (·.eval ρ) :=
    fun he hs => ⟨_, he, fun ρ _ => by rw [hs]⟩
  cases i with
  | cat a =>
    rcases τs with _ | ⟨x, xs⟩
    · simp [Ix.type] at h
    · exact syn (type_cat h) rfl
  | radix outs =>
    rcases τs with _ | ⟨x, _ | ⟨y, r⟩⟩
    all_goals try (simp [Ix.type] at h; done)
    exact ⟨outs, rfl, reshape_ext h (hn outs rfl)⟩
  | perm π =>
    rcases τs with _ | ⟨x, _ | ⟨y, r⟩⟩
    all_goals try (simp [Ix.type] at h; done)
    exact syn (type_perm h) rfl
  | bc a e =>
    rcases τs with _ | ⟨x, _ | ⟨y, r⟩⟩
    all_goals try (simp [Ix.type] at h; done)
    exact syn (type_bc h) rfl
  | drop a =>
    rcases τs with _ | ⟨x, _ | ⟨y, r⟩⟩
    all_goals try (simp [Ix.type] at h; done)
    exact syn (type_drop h) rfl
  | aff a w =>
    rcases τs with _ | ⟨x, _ | ⟨y, r⟩⟩
    all_goals try (simp [Ix.type] at h; done)
    exact syn (type_aff h) rfl
  | mod a n sh =>
    rcases τs with _ | ⟨x, _ | ⟨y, r⟩⟩
    all_goals try (simp [Ix.type] at h; done)
    exact syn (type_mod h) rfl
  | gat a n =>
    rcases τs with _ | ⟨x, _ | ⟨y, r⟩⟩
    all_goals try (simp [Ix.type] at h; done)
    exact syn (type_gat h) rfl

/-- Reshape typing invents no sort. -/
theorem radix_sorts {site : Nat} {builds : List (String → Int)} {outs : List Ext} {x τ : Ty}
    (h : Ix.type site builds (.radix outs) [x] = some τ) :
    ∀ σ ∈ τ, ∀ o ∈ σ, ∃ S, S.Sublist x.flatten ∧ joinSort S = some o.sort :=
  reshape_sorts h

/-- A `U` atom never changes a join. -/
theorem joinSort_u (S₁ S₂ : List Atom) (a : Atom) (ha : a.sort = .U) :
    joinSort (S₁ ++ a :: S₂) = joinSort (S₁ ++ S₂) := by
  have : a.tag = (.U, true) := by simp [Atom.tag, ha]
  simp only [joinSort, List.map_append, List.map_cons, this]
  rw [joinTags_u]

end TensorEngine.Core.Axes
