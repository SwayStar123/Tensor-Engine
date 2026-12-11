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

end TensorEngine.Core.Axes
