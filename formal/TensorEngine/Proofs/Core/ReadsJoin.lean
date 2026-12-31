/- Two readers' reads joined, the two runs' records combined, a loss input's seed (`Proofs/Core/Reads.lean`). -/
import Mathlib.Data.List.Nodup
import Mathlib.Tactic.Linarith
import TensorEngine.Proofs.Core.ReadsCount

namespace TensorEngine.Core.Reads

/-! ### Joins and seeds -/

/-! ### Feature intervals and boxes -/

private theorem inParts_cons (p : Rat × Rat) (ps : Parts) (v : Rat) :
    inParts (p :: ps) v ↔ (p.1 ≤ v ∧ v < p.2) ∨ inParts ps v := by
  simp only [inParts, List.mem_cons]
  constructor
  · rintro ⟨q, rfl | hq, hv⟩
    · exact Or.inl hv
    · exact Or.inr ⟨q, hq, hv⟩
  · rintro (hv | ⟨q, hq, hv⟩)
    · exact ⟨p, Or.inl rfl, hv⟩
    · exact ⟨q, Or.inr hq, hv⟩

private abbrev mergeStep (out : Parts) (p : Rat × Rat) : Parts :=
  match out with
  | (a, b) :: rest =>
    if p.1 ≤ b then (a, max b p.2) :: rest else if p.2 > p.1 then p :: out else out
  | [] => if p.2 > p.1 then [p] else []

private theorem mergeStep_inParts (out : Parts) (p : Rat × Rat) (v : Rat)
    (h : ∀ q ∈ out, q.1 ≤ p.1) :
    inParts (mergeStep out p) v ↔ inParts out v ∨ (p.1 ≤ v ∧ v < p.2) := by
  cases out with
  | nil =>
    simp only [mergeStep]
    split
    · simp [inParts]
    · simp only [inParts, List.not_mem_nil, false_and, exists_false, false_or, false_iff]
      intro hv
      linarith [hv.1, hv.2]
  | cons q qs =>
    obtain ⟨a, b⟩ := q
    have hab := h (a, b) List.mem_cons_self
    simp only [mergeStep]
    split
    · simp only [inParts_cons, lt_max_iff]
      constructor
      · rintro (⟨ha, hb | hp⟩ | hqs)
        · exact Or.inl (Or.inl ⟨ha, hb⟩)
        · by_cases hv : p.1 ≤ v
          · exact Or.inr ⟨hv, hp⟩
          · exact Or.inl (Or.inl ⟨ha, by linarith⟩)
        · exact Or.inl (Or.inr hqs)
      · rintro ((⟨ha, hb⟩ | hqs) | ⟨hp, hv⟩)
        · exact Or.inl ⟨ha, Or.inl hb⟩
        · exact Or.inr hqs
        · exact Or.inl ⟨hab.trans hp, Or.inr hv⟩
    · split
      · rw [inParts_cons, or_comm]
      · have : ¬ (p.1 ≤ v ∧ v < p.2) := by
          intro hv
          linarith [hv.1, hv.2]
        simp [this]

private theorem mergeStep_keys {out : Parts} {p q : Rat × Rat} (h : q ∈ mergeStep out p)
    (hp : ∀ r ∈ out, r.1 ≤ p.1) : q.1 ≤ p.1 := by
  cases out with
  | nil =>
    simp only [mergeStep] at h
    split at h <;> simp_all
  | cons r rs =>
    obtain ⟨a, b⟩ := r
    simp only [mergeStep] at h
    split at h
    · rcases List.mem_cons.mp h with rfl | hq
      · exact hp (a, b) List.mem_cons_self
      · exact hp q (List.mem_cons_of_mem _ hq)
    · split at h
      · rcases List.mem_cons.mp h with rfl | hq
        · exact le_rfl
        · exact hp q hq
      · exact hp q h

private theorem fold_merge_inParts (ps out : Parts) (v : Rat)
    (hs : ps.Pairwise fun p q => p.1 ≤ q.1)
    (ho : ∀ p ∈ out, ∀ q ∈ ps, p.1 ≤ q.1) :
    inParts (ps.foldl mergeStep out) v ↔ inParts out v ∨ inParts ps v := by
  induction ps generalizing out with
  | nil => simp [inParts]
  | cons p ps ih =>
    rw [List.pairwise_cons] at hs
    have hp : ∀ r ∈ out, r.1 ≤ p.1 := fun r hr => ho r hr p List.mem_cons_self
    have hnext : ∀ r ∈ mergeStep out p, ∀ q ∈ ps, r.1 ≤ q.1 :=
      fun r hr q hq => (mergeStep_keys hr hp).trans (hs.1 q hq)
    rw [List.foldl_cons, ih _ hs.2 hnext, mergeStep_inParts _ _ _ hp, inParts_cons, or_assoc]

private theorem inParts_merged (ps : Parts) (v : Rat) : inParts (merged ps) v ↔ inParts ps v := by
  let leP : (Rat × Rat) → (Rat × Rat) → Bool :=
    fun p q => p.1 < q.1 || (p.1 == q.1 && p.2 ≤ q.2)
  change inParts ((ps.mergeSort leP).foldl mergeStep []).reverse v ↔ inParts ps v
  have cmp (p q : Rat × Rat) : leP p q = true ↔ p.1 < q.1 ∨ (p.1 = q.1 ∧ p.2 ≤ q.2) := by
    simp [leP]
  have hsort : (ps.mergeSort leP).Pairwise fun p q => leP p q = true := by
    apply List.pairwise_mergeSort
    · intro a b c hab hbc
      rw [cmp] at hab hbc ⊢
      rcases hab with hab | ⟨he, hle⟩ <;> rcases hbc with hbc | ⟨he', hle'⟩
      · exact Or.inl (hab.trans hbc)
      · exact Or.inl (he' ▸ hab)
      · exact Or.inl (he.symm ▸ hbc)
      · exact Or.inr ⟨he.trans he', hle.trans hle'⟩
    · intro a b
      simp only [Bool.or_eq_true, cmp]
      rcases lt_trichotomy a.1 b.1 with h | h | h
      · exact Or.inl (Or.inl h)
      · rcases le_total a.2 b.2 with h' | h'
        · exact Or.inl (Or.inr ⟨h, h'⟩)
        · exact Or.inr (Or.inr ⟨h.symm, h'⟩)
      · exact Or.inr (Or.inl h)
  have hlo : (ps.mergeSort leP).Pairwise fun p q => p.1 ≤ q.1 :=
    hsort.imp (fun h => (cmp _ _).mp h |>.elim le_of_lt (fun h => le_of_eq h.1))
  have hrev : ∀ l : Parts, inParts l.reverse v ↔ inParts l v := by
    simp [inParts]
  rw [hrev, fold_merge_inParts _ _ _ hlo (by simp)]
  simp [inParts, List.mem_mergeSort]

private theorem lookup_featDict (fs : List (String × Parts)) (d : String) :
    (featDict fs).lookup d = (fs.reverse.find? (·.1 == d)).map (·.2) := by
  let ds := (fs.map (·.1)).eraseDups
  let last := fun k : String => ((fs.reverse.find? (·.1 == k)).map (·.2)).getD []
  change (ds.map fun k => (k, last k)).lookup d = _
  have lookup_map (ks : List String) :
      (ks.map fun k => (k, last k)).lookup d = if d ∈ ks then some (last d) else none := by
    induction ks with
    | nil => simp
    | cons k ks ih =>
      by_cases h : d = k
      · simp [h]
      · have hb : (d == k) = false := by simp [h]
        simp [h, hb, List.lookup_cons, ih]
  rw [lookup_map]
  split
  · rename_i h
    obtain ⟨p, hp, hpd⟩ : ∃ p ∈ fs, p.1 = d := by
      simpa [ds] using h
    have hex : (fs.reverse.find? (·.1 == d)).isSome := by
      exact List.find?_isSome.mpr ⟨p, by simpa using hp, by simp [hpd]⟩
    cases hf : fs.reverse.find? (·.1 == d) with
    | none => simp [hf] at hex
    | some q => simp [last, hf]
  · rename_i h
    cases hf : fs.reverse.find? (·.1 == d) with
    | none => rfl
    | some q =>
      have hq : q ∈ fs := by simpa using List.mem_of_find?_eq_some hf
      have hk : q.1 = d := by simpa using List.find?_some hf
      apply (h _).elim
      exact List.mem_eraseDups.mpr (List.mem_map.mpr ⟨q, hq, hk⟩)

private theorem lookup_featDict_mem {fs : List (String × Parts)} {d : String} {ps : Parts}
    (h : (featDict fs).lookup d = some ps) : (d, ps) ∈ fs := by
  rw [lookup_featDict] at h
  cases hf : fs.reverse.find? (·.1 == d) with
  | none => simp [hf] at h
  | some q =>
    have hq : q ∈ fs := by simpa using List.mem_of_find?_eq_some hf
    have hk : q.1 = d := by simpa using List.find?_some hf
    have hv : q.2 = ps := by simpa [hf] using h
    simpa [← hk, ← hv] using hq

private theorem lookup_nodup_of_mem {fs : List (String × Parts)} {d : String} {ps : Parts}
    (hn : (fs.map Prod.fst).Nodup) (h : (d, ps) ∈ fs) : fs.lookup d = some ps := by
  induction fs with
  | nil => simp at h
  | cons p fs ih =>
    obtain ⟨k, vs⟩ := p
    have ⟨hnot, ht⟩ := List.nodup_cons.mp hn
    rcases List.mem_cons.mp h with he | hm
    · cases he
      simp
    · have hne : d ≠ k := fun he => hnot (List.mem_map.mpr ⟨(d, ps), hm, he⟩)
      simp [List.lookup_cons, show (d == k) = false by simp [hne], ih ht hm]

private theorem lookup_featDict_of_mem {fs : List (String × Parts)} {d : String} {ps : Parts}
    (hn : (fs.map (·.1)).Nodup) (h : (d, ps) ∈ fs) : (featDict fs).lookup d = some ps := by
  rw [lookup_featDict]
  have hex : (fs.reverse.find? (·.1 == d)).isSome :=
    List.find?_isSome.mpr ⟨(d, ps), by simpa using h, by simp⟩
  cases hf : fs.reverse.find? (·.1 == d) with
  | none => simp [hf] at hex
  | some q =>
    have hq : q ∈ fs := by simpa using List.mem_of_find?_eq_some hf
    have hk : q.1 = d := by simpa using List.find?_some hf
    obtain ⟨k, qs⟩ := q
    change k = d at hk
    subst k
    have hqs : qs = ps := Option.some.inj
      ((lookup_nodup_of_mem hn hq).symm.trans (lookup_nodup_of_mem hn h))
    simp [hqs]

private theorem nodup_eraseDups {α : Type} [BEq α] [LawfulBEq α] (l : List α) :
    l.eraseDups.Nodup := by
  induction hl : l.length using Nat.strong_induction_on generalizing l with
  | h k ih =>
    cases l with
    | nil => simp
    | cons a l =>
      rw [List.eraseDups_cons, List.nodup_cons]
      refine ⟨by simp, ih _ ?_ _ rfl⟩
      have := List.length_filter_le (fun b => !(b == a)) l
      simp only [List.length_cons] at hl
      omega

private theorem dict_keys (fs : List (String × Parts)) :
    (featDict fs).map Prod.fst = (fs.map Prod.fst).eraseDups := by
  simp [featDict, List.map_map, Function.comp_def]

private theorem dict_nodup (fs : List (String × Parts)) : ((featDict fs).map Prod.fst).Nodup := by
  rw [dict_keys]
  exact nodup_eraseDups _

private theorem lookup_mem {fs : List (String × Parts)} {d : String} {ps : Parts}
    (h : fs.lookup d = some ps) : (d, ps) ∈ fs := by
  obtain ⟨l, r, hr, _⟩ := List.lookup_eq_some_iff.mp h
  simp [hr]

private abbrev keysOK (f : Flat) := (f.features.map Prod.fst).Nodup
private abbrev coord (f : Flat) (d : String) (v : Rat) : Prop :=
  ∀ ps, (featDict f.features).lookup d = some ps → inParts ps v ∧ 0 ≤ v ∧ v < 1

private theorem box_of_coord {f : Flat} {dims : List String} {y : String → Rat}
    (hn : keysOK f) (hy : ∀ d ∈ dims, 0 ≤ y d ∧ y d < 1)
    (hc : ∀ d, coord f d (y d)) : f.InBox dims y :=
  ⟨hy, fun ⟨d, ps⟩ hm => hc d ps (lookup_featDict_of_mem hn hm)⟩

private theorem box_coord {f : Flat} {dims : List String} {y : String → Rat}
    (h : f.InBox dims y) (d : String) : coord f d (y d) :=
  fun ps hp => h.2 (d, ps) (lookup_featDict_mem hp)

private theorem inParts_append {a b : Parts} {v : Rat} :
    inParts (a ++ b) v ↔ inParts a v ∨ inParts b v := by
  simp only [inParts, List.mem_append]
  aesop

private theorem joined_mem {a b : Flat} {d : String} {ps : Parts} :
    (d, ps) ∈ featuresJoined a b ↔
      ∃ as bs, (featDict a.features).lookup d = some as ∧
        (featDict b.features).lookup d = some bs ∧ ps = merged (as ++ bs) := by
  unfold featuresJoined
  rw [List.mem_filterMap]
  constructor
  · rintro ⟨⟨k, as⟩, hm, he⟩
    cases hb : (featDict b.features).lookup k with
    | none => simp [hb] at he
    | some bs =>
      have he' : (k, merged (as ++ bs)) = (d, ps) := by simpa [hb] using he
      cases he'
      exact ⟨as, bs, lookup_nodup_of_mem (dict_nodup _) hm, hb, rfl⟩
  · rintro ⟨as, bs, ha, hb, rfl⟩
    exact ⟨(d, as), lookup_mem ha, by simp [hb]⟩

private theorem joined_keys (a b : Flat) : ((featuresJoined a b).map Prod.fst).Nodup := by
  rw [List.Nodup, List.pairwise_map]
  apply List.Pairwise.filterMap _ _ (List.pairwise_map.mp (dict_nodup a.features))
  rintro ⟨d, as⟩ ⟨e, bs⟩ h ⟨d', as'⟩ ha ⟨e', bs'⟩ hb
  cases h₁ : (featDict b.features).lookup d <;> cases h₂ : (featDict b.features).lookup e <;>
    simp_all

private theorem box_joined {a b f : Flat} {dims : List String} {y : String → Rat}
    (hf : f.features = featuresJoined a b) (h : a.InBox dims y ∨ b.InBox dims y) : f.InBox dims y := by
  refine ⟨h.elim And.left And.left, ?_⟩
  rintro ⟨d, ps⟩ hm
  rw [hf] at hm
  obtain ⟨as, bs, ha, hb, rfl⟩ := joined_mem.mp hm
  rw [inParts_merged, inParts_append]
  rcases h with ha' | hb'
  · obtain ⟨hp, hlo, hhi⟩ := box_coord ha' d _ ha
    exact ⟨Or.inl hp, hlo, hhi⟩
  · obtain ⟨hp, hlo, hhi⟩ := box_coord hb' d _ hb
    exact ⟨Or.inr hp, hlo, hhi⟩

private theorem joined_coord {a b f : Flat} {dims : List String} {y : String → Rat}
    (hf : f.features = featuresJoined a b) (h : f.InBox dims y) (d : String) :
    coord a d (y d) ∨ coord b d (y d) := by
  cases ha : (featDict a.features).lookup d with
  | none => exact Or.inl (by simp [coord, ha])
  | some as =>
    cases hb : (featDict b.features).lookup d with
    | none => exact Or.inr (by simp [coord, hb])
    | some bs =>
      have hm : (d, merged (as ++ bs)) ∈ f.features := by rw [hf]; exact joined_mem.mpr ⟨as, bs, ha, hb, rfl⟩
      obtain ⟨hh, hlo, hhi⟩ := h.2 _ hm
      rw [inParts_merged, inParts_append] at hh
      exact hh.imp (fun hp ps he => ⟨Option.some.inj (ha.symm.trans he) ▸ hp, hlo, hhi⟩)
        (fun hp ps he => ⟨Option.some.inj (hb.symm.trans he) ▸ hp, hlo, hhi⟩)

private theorem featEq_dict_perm {a b : Flat} (he : featEq a.features b.features = true) :
    (featDict a.features).Perm (featDict b.features) := by
  simp only [featEq, Bool.and_eq_true, beq_iff_eq] at he
  refine (List.subperm_of_subset ((dict_nodup _).of_map _) ?_).perm_of_length_le he.1.ge
  rintro ⟨d, ps⟩ hm
  exact lookup_mem (by simpa using List.all_eq_true.mp he.2 _ hm)

private theorem box_featEq {a b f : Flat} {dims : List String} {y : String → Rat}
    (ka : keysOK a) (kb : keysOK b) (he : featEq a.features b.features = true)
    (hf : f.features = featuresJoined a b) (h : f.InBox dims y) :
    a.InBox dims y ∧ b.InBox dims y := by
  have hp := featEq_dict_perm he
  have both (d : String) (ps : Parts)
      (hm : (d, ps) ∈ featDict a.features) : inParts ps (y d) ∧ 0 ≤ y d ∧ y d < 1 := by
    have h₁ := lookup_nodup_of_mem (dict_nodup _) hm
    have h₂ := lookup_nodup_of_mem (dict_nodup _) (hp.mem_iff.mp hm)
    have hmem : (d, merged (ps ++ ps)) ∈ f.features := by
      rw [hf]
      exact joined_mem.mpr ⟨ps, ps, h₁, h₂, rfl⟩
    simpa [inParts_merged, inParts_append] using h.2 _ hmem
  exact ⟨box_of_coord ka h.1 (fun d ps hl => both d ps (lookup_mem hl)),
    box_of_coord kb h.1 (fun d ps hl => both d ps (hp.mem_iff.mpr (lookup_mem hl)))⟩

private abbrev differentAt (a b : Flat) (d : String) : Bool :=
  (a.features.any (·.1 == d)) != (b.features.any (·.1 == d)) || partsOf a.features d != partsOf b.features d

private theorem any_key {f : Flat} {d : String} :
    f.features.any (·.1 == d) = ((featDict f.features).lookup d).isSome := by
  apply Bool.eq_iff_iff.mpr
  rw [List.any_eq_true, List.lookup_isSome_iff]
  constructor
  · rintro ⟨p, hp, hk⟩
    have hm : d ∈ (featDict f.features).map Prod.fst := by
      rw [dict_keys, List.mem_eraseDups]
      exact List.mem_map.mpr ⟨p, hp, by simpa using hk⟩
    obtain ⟨q, hq, hqd⟩ := List.mem_map.mp hm
    exact ⟨q, hq, beq_iff_eq.mpr hqd.symm⟩
  · rintro ⟨p, hp, hk⟩
    have hm : d ∈ f.features.map Prod.fst := by
      rw [← List.mem_eraseDups, ← dict_keys]
      exact List.mem_map.mpr ⟨p, hp, (beq_iff_eq.mp hk).symm⟩
    obtain ⟨q, hq, hqd⟩ := List.mem_map.mp hm
    exact ⟨q, hq, beq_iff_eq.mpr hqd⟩

private theorem coord_same {a b : Flat} {d : String} {v : Rat}
    (h : differentAt a b d = false) : coord a d v ↔ coord b d v := by
  have ⟨hk, hp⟩ := Bool.or_eq_false_iff.mp h
  simp only [bne_eq_false_iff_eq, any_key] at hk
  simp only [bne_eq_false_iff_eq, partsOf] at hp
  cases ha : (featDict a.features).lookup d <;> cases hb : (featDict b.features).lookup d
  · simp [coord, ha, hb]
  · simp [ha, hb] at hk
  · simp [ha, hb] at hk
  · have he : inParts (merged _) v ↔ inParts (merged _) v :=
      Iff.of_eq (congrArg (fun ps => inParts ps v) hp)
    simp only [inParts_merged, ha, hb, Option.getD_some] at he
    simp [coord, ha, hb, he]

private theorem different_mem {a b : Flat} {d : String} (h : differentAt a b d = true) :
    d ∈ (((featDict a.features).map Prod.fst ++ (featDict b.features).map Prod.fst).eraseDups.filter
      (differentAt a b)) := by
  rw [List.mem_filter, List.mem_eraseDups, List.mem_append]
  refine ⟨?_, h⟩
  cases ha : (featDict a.features).lookup d with
  | some ps => exact Or.inl (List.mem_map.mpr ⟨(d, ps), lookup_mem ha, rfl⟩)
  | none =>
    cases hb : (featDict b.features).lookup d with
    | some ps => exact Or.inr (List.mem_map.mpr ⟨(d, ps), lookup_mem hb, rfl⟩)
    | none => simp [differentAt, any_key, partsOf, ha, hb] at h

private theorem box_differing {a b f : Flat} {dims : List String} {y : String → Rat}
    (ka : keysOK a) (kb : keysOK b) (hd : differing a b ≤ 1)
    (hf : f.features = featuresJoined a b) (h : f.InBox dims y) :
    a.InBox dims y ∨ b.InBox dims y := by
  classical
  by_cases ha : ∀ d, coord a d (y d)
  · exact Or.inl (box_of_coord ka h.1 ha)
  · right
    push Not at ha
    obtain ⟨d, hd'⟩ := ha
    apply box_of_coord kb h.1
    intro e
    by_contra he
    have hb' := (joined_coord hf h d).resolve_left hd'
    have ha' := (joined_coord hf h e).resolve_right he
    have diff {k : String} (bad : ¬ (coord a k (y k) ↔ coord b k (y k))) :
        differentAt a b k = true := by
      cases h' : differentAt a b k
      · exact (bad (coord_same h')).elim
      · rfl
    have hm₁ := different_mem (diff fun hi => hd' (hi.mpr hb'))
    have hm₂ := different_mem (diff fun hi => he (hi.mp ha'))
    change (((featDict a.features).map Prod.fst ++ (featDict b.features).map Prod.fst).eraseDups.filter
      (differentAt a b)).length ≤ 1 at hd
    generalize (((featDict a.features).map Prod.fst ++ (featDict b.features).map Prod.fst).eraseDups.filter
      (differentAt a b)) = ds at hm₁ hm₂ hd
    have eq : d = e := by
      cases ds with
      | nil => simp at hm₁
      | cons k ks =>
        cases ks with
        | nil => simpa using (List.eq_of_mem_singleton hm₁).trans (List.eq_of_mem_singleton hm₂).symm
        | cons l ls => simp at hd
    exact he (eq ▸ hb')

/-! ### Flat joins -/

private theorem mem_norm {k : Int} {ks : List Int} : k ∈ norm ks ↔ k ∈ ks := by
  simp [norm, List.mem_mergeSort]

private theorem mem_normNat {q : Nat} {qs : List Nat} : q ∈ normNat qs ↔ q ∈ qs := by
  simp [normNat, List.mem_mergeSort]

private theorem anchor_nonneg {n q : Nat} {k : Int} (hk : 0 ≤ k) (h : anchor n k = some q) :
    k = (q : Int) := by
  unfold anchor at h
  simp only [ite_eq_left hk] at h
  split at h
  · have hh := Option.some.inj h
    omega
  · contradiction

private theorem anchor_of_nat {n q : Nat} (h : q < n) : anchor n (q : Int) = some q := by
  unfold anchor
  simp [h]

private theorem product_may (a b : Flat) : (product a b).may = unionPos a.may b.may := by
  cases ha : a.must <;> cases hb : b.must <;> simp [product, ha, hb]
private theorem product_box (a b : Flat) : (product a b).features = featuresJoined a b := by
  cases ha : a.must <;> cases hb : b.must <;> simp [product, ha, hb]
private theorem product_any (a b : Flat) : (product a b).anyRead = (a.anyRead || b.anyRead) := by
  cases ha : a.must <;> cases hb : b.must <;> simp [product, ha, hb]

private theorem common_may (a b : Flat) : (common a b).may = unionPos a.may b.may := by
  unfold common
  split
  · rfl
  · split <;> rfl
private theorem common_box (a b : Flat) : (common a b).features = featuresJoined a b := by
  unfold common
  split
  · rfl
  · split <;> rfl

private theorem possible_joined {a b f : Flat} {n q : Nat}
    (hf : f.may = unionPos a.may b.may) (h : a.Possible n q ∨ b.Possible n q) : f.Possible n q := by
  refine ⟨h.elim And.left And.left, ?_⟩
  intro ks hks
  rw [hf] at hks
  cases ha : a.may <;> cases hb : b.may <;> simp [unionPos, ha, hb] at hks
  subst ks
  rcases h with h | h
  · obtain ⟨k, hk, hq⟩ := h.2 _ ha
    exact ⟨k, mem_norm.mpr (List.mem_append_left _ hk), hq⟩
  · obtain ⟨k, hk, hq⟩ := h.2 _ hb
    exact ⟨k, mem_norm.mpr (List.mem_append_right _ hk), hq⟩

private theorem contains_false {α : Type} [BEq α] [LawfulBEq α] {l : List α} {x : α} :
    l.contains x = false ↔ x ∉ l := by
  simp only [Bool.eq_false_iff, ne_eq, List.contains_iff_mem]

private theorem product_certain {a b : Flat} {n q : Nat} (h : (product a b).Certain n q) :
    a.Certain n q ∨ b.Certain n q := by
  have hn := h.1
  cases ha : a.must <;> cases hb : b.must
  · simp only [Flat.Certain, product, ha, hb, List.mem_filter, List.contains_iff_mem] at h ⊢
    tauto
  · simp only [Flat.Certain, product, ha, hb, List.mem_filter, Bool.not_eq_true', contains_false] at h ⊢
    by_cases hm : q ∈ a.missing
    · exact Or.inr ⟨hn, (q : Int), by tauto, anchor_of_nat hn⟩
    · exact Or.inl ⟨hn, hm⟩
  · simp only [Flat.Certain, product, ha, hb, List.mem_filter, Bool.not_eq_true', contains_false] at h ⊢
    by_cases hm : q ∈ b.missing
    · exact Or.inl ⟨hn, (q : Int), by tauto, anchor_of_nat hn⟩
    · exact Or.inr ⟨hn, hm⟩
  · simp only [Flat.Certain, product, ha, hb, mem_norm, List.mem_append] at h ⊢
    obtain ⟨k, hk, he⟩ := h.2
    exact hk.imp (fun hk => ⟨hn, k, hk, he⟩) (fun hk => ⟨hn, k, hk, he⟩)

private theorem common_certain {a b : Flat} {n q : Nat} (h : (common a b).Certain n q) :
    differing a b ≤ 1 ∧ a.Certain n q ∧ b.Certain n q := by
  unfold common at h
  split at h
  · simp [Flat.Certain] at h
  · rename_i hd
    refine ⟨by omega, ?_⟩
    have hn := h.1
    cases ha : a.must <;> cases hb : b.must
    · simp [Flat.Certain, ha, hb, mem_normNat, List.mem_append] at h ⊢
      tauto
    · simp only [ha, hb, Flat.Certain, List.mem_filter, Bool.and_eq_true, decide_eq_true_eq,
        Bool.not_eq_true', contains_false] at h ⊢
      obtain ⟨k, ⟨hk, hnon, hm⟩, hq⟩ := h.2
      have he := anchor_nonneg hnon hq
      exact ⟨⟨hn, by simpa [he] using hm⟩, ⟨hn, k, hk, hq⟩⟩
    · simp only [ha, hb, Flat.Certain, List.mem_filter, Bool.and_eq_true, decide_eq_true_eq,
        Bool.not_eq_true', contains_false] at h ⊢
      obtain ⟨k, ⟨hk, hnon, hm⟩, hq⟩ := h.2
      have he := anchor_nonneg hnon hq
      exact ⟨⟨hn, k, hk, hq⟩, ⟨hn, by simpa [he] using hm⟩⟩
    · simp only [ha, hb, Flat.Certain, List.mem_filter, List.contains_iff_mem] at h ⊢
      obtain ⟨k, ⟨ha', hb'⟩, hk⟩ := h.2
      exact ⟨⟨hn, k, ha', hk⟩, ⟨hn, k, hb', hk⟩⟩

private theorem common_any {a b : Flat} (h : (common a b).anyRead = true) :
    differing a b ≤ 1 ∧ a.anyRead = true ∧ b.anyRead = true := by
  unfold common at h
  split at h
  · contradiction
  · rename_i hd
    refine ⟨by omega, ?_⟩
    cases ha : a.must <;> cases hb : b.must <;> exact Bool.and_eq_true_iff.mp (by simpa [ha, hb] using h)

private theorem certain_eq {a b : Flat} (h : a.certain = b.certain) {n q : Nat} :
    (a.Certain n q ↔ b.Certain n q) ∧ a.anyRead = b.anyRead := by
  have hm := congrArg Prod.fst h
  have hmiss := congrArg (Prod.fst ∘ Prod.snd) h
  have ha := congrArg (Prod.snd ∘ Prod.snd) h
  change a.must = b.must at hm
  change a.missing = b.missing at hmiss
  exact ⟨by simp only [Flat.Certain, hm, hmiss], ha⟩

/-- A block has distinct keys and a box point, and its existence flag is not masked. -/
private def Good (dims : List String) (f : Flat) : Prop :=
  keysOK f ∧ f.unread = false ∧ ∃ y, f.InBox dims y

private theorem good_of_guards {f : Flat} {dims : List String}
    (hr : f.repeats = false) (hv : f.void = false) : Good dims f := by
  classical
  have hn : keysOK f := by simpa [Flat.repeats, keysOK] using hr
  have ⟨hu, hf⟩ := Bool.or_eq_false_iff.mp hv
  refine ⟨hn, hu, ?_⟩
  have point (d : String) : ∃ v, (0 ≤ v ∧ v < 1) ∧ coord f d v := by
    cases hl : (featDict f.features).lookup d with
    | none => exact ⟨0, by norm_num, by simp [coord, hl]⟩
    | some ps =>
      have hm := lookup_featDict_mem hl
      have hh : (ps.all fun (lo, hi) => !(lo < hi && lo < 1 && 0 < hi)) = false := by
        cases hh : (ps.all fun (lo, hi) => !(lo < hi && lo < 1 && 0 < hi))
        · rfl
        · exact Bool.noConfusion (hf.symm.trans (List.any_eq_true.mpr ⟨(d, ps), hm, hh⟩))
      have hex : ∃ p ∈ ps, p.1 < p.2 ∧ p.1 < 1 ∧ 0 < p.2 := by
        by_contra hb
        push Not at hb
        have hbad : (ps.all fun (lo, hi) => !(lo < hi && lo < 1 && 0 < hi)) = true := by
          apply List.all_eq_true.mpr
          rintro ⟨lo, hi⟩ hp
          have hh := hb (lo, hi) hp
          simp only [Bool.not_eq_true', Bool.and_eq_false_iff, decide_eq_false_iff_not]
          by_cases hlt : lo < hi
          · by_cases h₁ : lo < 1
            · exact Or.inr (not_lt_of_ge (hh hlt h₁))
            · exact Or.inl (Or.inr h₁)
          · exact Or.inl (Or.inl hlt)
        exact Bool.noConfusion (hbad.symm.trans hh)
      obtain ⟨⟨lo, hi⟩, hp, hlt, h₁, h₀⟩ := hex
      have hunit : 0 ≤ max lo 0 ∧ max lo 0 < 1 :=
        ⟨le_max_right _ _, max_lt h₁ (by norm_num)⟩
      refine ⟨max lo 0, hunit, ?_⟩
      intro vs he
      simp only [hl, Option.some.injEq] at he
      exact ⟨⟨(lo, hi), he ▸ hp, le_max_left _ _, max_lt hlt h₀⟩, hunit⟩
  choose y hy using point
  exact ⟨y, box_of_coord hn (fun d _ => (hy d).1) (fun d => (hy d).2)⟩

private theorem good_joined {a b f : Flat} {dims : List String}
    (hm : f.may = unionPos a.may b.may) (hb : f.features = featuresJoined a b)
    (ha : Good dims a) : Good dims f := by
  have ⟨y, hy⟩ := ha.2.2
  have hbox := box_joined hb (Or.inl hy)
  refine ⟨by simpa only [keysOK, hb] using joined_keys a b, ?_, y, hbox⟩
  unfold Flat.unread
  apply Bool.or_eq_false_iff.mpr
  constructor
  · have hnot : a.may ≠ some [] := by
      have h := (Bool.or_eq_false_iff.mp ha.2.1).1
      simpa using h
    rw [hm]
    apply Bool.eq_false_iff.mpr
    intro h
    have he := beq_iff_eq.mp h
    cases ha : a.may <;> cases hb : b.may <;> simp [unionPos, ha, hb] at he
    rename_i as bs
    apply hnot
    rw [ha]
    congr 1
    cases as with
    | nil => rfl
    | cons k ks =>
      have hmem : k ∈ norm ((k :: ks) ++ bs) := mem_norm.mpr (by simp)
      change k ∈ norm ((k :: ks) ++ bs) at hmem
      rw [he] at hmem
      exact (List.not_mem_nil hmem).elim
  · cases hh : f.features.any (·.2.isEmpty)
    · rfl
    · obtain ⟨⟨d, ps⟩, hp, hempty⟩ := List.any_eq_true.mp hh
      have h := hbox.2 _ hp
      have hnil : ps = [] := List.isEmpty_iff.mp hempty
      simp [hnil, inParts] at h

private theorem meets_joined {a b f : Flat} {α : Type} {dims : List String} {n : Nat} {v : View α dims n}
    {A B : Set α} (hm : f.may = unionPos a.may b.may) (hf : f.features = featuresJoined a b)
    (ha : a.Meets v A) (hb : b.Meets v B) : f.Meets v (A ∪ B) := by
  rintro x (hx | hx)
  · obtain ⟨e, he, hp, hbx⟩ := ha x hx
    exact ⟨e, he, possible_joined hm (Or.inl hp), box_joined hf (Or.inl hbx)⟩
  · obtain ⟨e, he, hp, hbx⟩ := hb x hx
    exact ⟨e, he, possible_joined hm (Or.inr hp), box_joined hf (Or.inr hbx)⟩

private theorem readAt_mono {α : Type} {dims : List String} {n : Nat} {v : View α dims n} {A B : Set α}
    {q : Nat} {y : String → Rat} (h : v.ReadAt A q y) (hle : A ⊆ B) : v.ReadAt B q y :=
  let ⟨a, ha, y', hy, hV⟩ := h
  ⟨a, hle ha, y', hy, hV⟩

private theorem product_every (a b : Flat) : (product a b).every = (a.every && b.every) := by
  unfold product
  split <;> rfl

private theorem common_every (a b : Flat) : (common a b).every = (a.every && b.every) := by
  unfold common
  split
  · rfl
  · split <;> rfl

/-- A read in a box with a point, EVERY or not, reads each certain position somewhere. -/
private theorem holds_somewhere {f : Flat} {α : Type} {dims : List String} {n : Nat} {v : View α dims n}
    {A : Set α} (g : Good dims f) (h : f.Holds v A) : f.Somewhere v A := by
  by_cases hev : f.every = true
  · have hl := h.2
    simp only [hev, ite_true] at hl
    obtain ⟨y, hy⟩ := g.2.2
    refine ⟨fun q hq => ?_, fun hr hu => ?_⟩
    · obtain ⟨a, ha, y', _, hV⟩ := hl.1 q hq y hy
      exact ⟨a, ha, (v.at_pos a _ hV).symm⟩
    · obtain ⟨q, a, ha, _⟩ := hl.2 hr hu y hy
      exact ⟨a, ha⟩
  · have hl := h.2
    have hev' : f.every = false := by simpa using hev
    simp only [hev', Bool.false_eq_true, ↓reduceIte] at hl
    exact hl

private theorem product_holds {a b : Flat} {α : Type} {dims : List String} {n : Nat} {v : View α dims n}
    {A B : Set α} (ga : Good dims a) (gb : Good dims b) (ha : a.Holds v A) (hb : b.Holds v B)
    (hm : featEq a.features b.features ||
      (a.certain == b.certain && differing a b ≤ 1)) :
    (product a b).Holds v (A ∪ B) := by
  refine ⟨meets_joined (product_may a b) (product_box a b) ha.1 hb.1, ?_⟩
  by_cases hE : (product a b).every = true
  · obtain ⟨hea, heb⟩ := Bool.and_eq_true_iff.mp ((product_every a b).symm.trans hE)
    have hla := ha.2
    have hlb := hb.2
    simp only [hea, ite_true] at hla
    simp only [heb, ite_true] at hlb
    simp only [hE, ite_true]
    have hcert (q : Nat) (hq : (product a b).Certain n q) (y : String → Rat)
        (hy : (product a b).InBox dims y) :
        (a.Certain n q ∧ a.InBox dims y) ∨ (b.Certain n q ∧ b.InBox dims y) := by
      rcases Bool.or_eq_true_iff.mp hm with he | he
      · have hbox := box_featEq ga.1 gb.1 he (product_box a b) hy
        exact (product_certain hq).imp (fun h => ⟨h, hbox.1⟩) (fun h => ⟨h, hbox.2⟩)
      · obtain ⟨heq, hd⟩ := Bool.and_eq_true_iff.mp he
        have hi := (certain_eq (n := n) (q := q) (beq_iff_eq.mp heq)).1
        have hq' := (product_certain hq).elim id hi.mpr
        exact (box_differing ga.1 gb.1 (of_decide_eq_true hd) (product_box a b) hy).imp
          (fun h => ⟨hq', h⟩) (fun h => ⟨hi.mp hq', h⟩)
    have hany (hr : (product a b).anyRead = true) (y : String → Rat)
        (hy : (product a b).InBox dims y) :
        (a.anyRead = true ∧ a.InBox dims y) ∨ (b.anyRead = true ∧ b.InBox dims y) := by
      rw [product_any] at hr
      rcases Bool.or_eq_true_iff.mp hm with he | he
      · have hbox := box_featEq ga.1 gb.1 he (product_box a b) hy
        exact (Bool.or_eq_true_iff.mp hr).imp (fun h => ⟨h, hbox.1⟩) (fun h => ⟨h, hbox.2⟩)
      · obtain ⟨heq, hd⟩ := Bool.and_eq_true_iff.mp he
        have heq' := (certain_eq (n := n) (q := 0) (beq_iff_eq.mp heq)).2
        have h : a.anyRead = true := (Bool.or_eq_true_iff.mp hr).elim id (fun h => heq'.trans h)
        exact (box_differing ga.1 gb.1 (of_decide_eq_true hd) (product_box a b) hy).imp
          (fun hbox => ⟨h, hbox⟩) (fun hbox => ⟨heq'.symm.trans h, hbox⟩)
    refine ⟨fun q hq y hy => ?_, fun hr _ y hy => ?_⟩
    · rcases hcert q hq y hy with ⟨h, hbox⟩ | ⟨h, hbox⟩
      · exact readAt_mono (hla.1 q h y hbox) Set.subset_union_left
      · exact readAt_mono (hlb.1 q h y hbox) Set.subset_union_right
    · rcases hany hr y hy with ⟨h, hbox⟩ | ⟨h, hbox⟩
      · obtain ⟨q, hq⟩ := hla.2 h ga.2.1 y hbox
        exact ⟨q, readAt_mono hq Set.subset_union_left⟩
      · obtain ⟨q, hq⟩ := hlb.2 h gb.2.1 y hbox
        exact ⟨q, readAt_mono hq Set.subset_union_right⟩
  · simp only [hE]
    have sa := holds_somewhere ga ha
    have sb := holds_somewhere gb hb
    refine ⟨fun q hq => ?_, fun hr _ => ?_⟩
    · rcases product_certain hq with h | h
      · obtain ⟨x, hx, hp⟩ := sa.1 q h
        exact ⟨x, Or.inl hx, hp⟩
      · obtain ⟨x, hx, hp⟩ := sb.1 q h
        exact ⟨x, Or.inr hx, hp⟩
    · rw [product_any] at hr
      rcases Bool.or_eq_true_iff.mp hr with hr | hr
      · exact (sa.2 hr ga.2.1).mono Set.subset_union_left
      · exact (sb.2 hr gb.2.1).mono Set.subset_union_right

private theorem common_holds {a b : Flat} {α : Type} {dims : List String} {n : Nat} {v : View α dims n}
    {A B : Set α} (ga : Good dims a) (gb : Good dims b) (ha : a.Holds v A) (hb : b.Holds v B) :
    (common a b).Holds v (A ∪ B) := by
  refine ⟨meets_joined (common_may a b) (common_box a b) ha.1 hb.1, ?_⟩
  by_cases hE : (common a b).every = true
  · obtain ⟨hea, heb⟩ := Bool.and_eq_true_iff.mp ((common_every a b).symm.trans hE)
    have hla := ha.2
    have hlb := hb.2
    simp only [hea, ite_true] at hla
    simp only [heb, ite_true] at hlb
    simp only [hE, ite_true]
    refine ⟨fun q hq y hy => ?_, fun hr _ y hy => ?_⟩
    · obtain ⟨hd, hqa, hqb⟩ := common_certain hq
      rcases box_differing ga.1 gb.1 hd (common_box a b) hy with hbox | hbox
      · exact readAt_mono (hla.1 q hqa y hbox) Set.subset_union_left
      · exact readAt_mono (hlb.1 q hqb y hbox) Set.subset_union_right
    · obtain ⟨hd, hra, hrb⟩ := common_any hr
      rcases box_differing ga.1 gb.1 hd (common_box a b) hy with hbox | hbox
      · obtain ⟨q, hq⟩ := hla.2 hra ga.2.1 y hbox
        exact ⟨q, readAt_mono hq Set.subset_union_left⟩
      · obtain ⟨q, hq⟩ := hlb.2 hrb gb.2.1 y hbox
        exact ⟨q, readAt_mono hq Set.subset_union_right⟩
  · simp only [hE]
    have sa := holds_somewhere ga ha
    have sb := holds_somewhere gb hb
    refine ⟨fun q hq => ?_, fun hr _ => ?_⟩
    · obtain ⟨_, hqa, hqb⟩ := common_certain hq
      obtain ⟨x, hx, hp⟩ := sa.1 q hqa
      exact ⟨x, Or.inl hx, hp⟩
    · obtain ⟨_, hra, hrb⟩ := common_any hr
      exact (sa.2 hra ga.2.1).mono Set.subset_union_left

/-- A read's own fields as the projections of its blocks. -/
private abbrev Projection {α : Type} {dims : List String} {n : Nat} (v : View α dims n) (f : Flat) (A : Set α) :=
  f.Meets v A ∧ f.Somewhere v A

private theorem product_projection {a b : Flat} {α : Type} {dims : List String} {n : Nat} {v : View α dims n}
    {A B : Set α} (ga : Good dims a) (gb : Good dims b) (ha : Projection v a A) (hb : Projection v b B) :
    Projection v (product a b) (A ∪ B) := by
  refine ⟨meets_joined (product_may a b) (product_box a b) ha.1 hb.1, ?_, ?_⟩
  · intro q hq
    rcases product_certain hq with h | h
    · obtain ⟨x, hx, hp⟩ := ha.2.1 q h
      exact ⟨x, Or.inl hx, hp⟩
    · obtain ⟨x, hx, hp⟩ := hb.2.1 q h
      exact ⟨x, Or.inr hx, hp⟩
  · intro hr _
    rw [product_any] at hr
    rcases Bool.or_eq_true_iff.mp hr with hr | hr
    · exact (ha.2.2 hr ga.2.1).mono Set.subset_union_left
    · exact (hb.2.2 hr gb.2.1).mono Set.subset_union_right

private theorem meets_unread_empty {f : Flat} {α : Type} {dims : List String} {n : Nat} {v : View α dims n}
    {A : Set α} (hu : f.unread = true) (h : f.Meets v A) : A = ∅ := by
  apply Set.eq_empty_iff_forall_notMem.mpr
  intro x hx
  obtain ⟨e, _, hp, hb⟩ := h x hx
  rcases Bool.or_eq_true_iff.mp hu with hm | hf
  · have ⟨k, hk, _⟩ := hp.2 [] (beq_iff_eq.mp hm)
    exact List.not_mem_nil hk
  · obtain ⟨⟨d, ps⟩, hdp, hps⟩ := List.any_eq_true.mp hf
    obtain ⟨p, hp, _⟩ := (hb.2 _ hdp).1
    exact List.not_mem_nil (List.isEmpty_iff.mp hps ▸ hp)

private theorem holds_meets {r : Reads} {α : Type} {dims : List String} {n : Nat} {v : View α dims n}
    {A : Set α} (h : r.Holds v A) : r.toFlat.Meets v A := by
  unfold Reads.Holds at h
  split at h
  · exact h.1
  · exact h.1.1

private theorem holds_top {α : Type} {dims : List String} {n : Nat} {v : View α dims n} {A : Set α}
    (h : ∀ a ∈ A, ∃ e, v.V a e ∧ e.1 < n ∧ ∀ d ∈ dims, 0 ≤ e.2 d ∧ e.2 d < 1) :
    (Reads.ofFlat TOP).Holds v A := by
  change TOP.Holds v A
  refine ⟨fun a ha => ?_, by simp [TOP, Flat.Certain]⟩
  obtain ⟨e, he, h1, h2⟩ := h a ha
  exact ⟨e, he, ⟨h1, by simp [TOP]⟩, ⟨h2, by simp [TOP]⟩⟩

private theorem holds_none {α : Type} {dims : List String} {n : Nat} {v : View α dims n} :
    (Reads.ofFlat NONE).Holds v ∅ := by
  change NONE.Holds v ∅
  refine ⟨by simp, ?_⟩
  simp [NONE, Flat.Certain]

/-! ### Joining and summarizing lists of blocks -/

private abbrev BlockPair (α : Type) := Flat × Set α

private def gather {α : Type} (ps : List (BlockPair α)) : Set α := {e | ∃ p ∈ ps, e ∈ p.2}

private theorem gather_nil {α : Type} : gather ([] : List (BlockPair α)) = ∅ := by simp [gather]

private theorem gather_cons {α : Type} (p : BlockPair α) (ps : List (BlockPair α)) :
    gather (p :: ps) = p.2 ∪ gather ps := by
  ext e
  simp only [gather, Set.mem_ofPred_eq, List.mem_cons, Set.mem_union]
  aesop

private theorem gather_append {α : Type} (ps qs : List (BlockPair α)) :
    gather (ps ++ qs) = gather ps ∪ gather qs := by
  ext e
  simp only [gather, Set.mem_ofPred_eq, List.mem_append, Set.mem_union]
  aesop

private theorem gather_perm {α : Type} {ps qs : List (BlockPair α)} (h : ps.Perm qs) : gather ps = gather qs := by
  ext e
  simp only [gather, Set.mem_ofPred_eq, h.mem_iff]

private theorem list_from_forall₂ {α : Type} {fs : List Flat} {Es : List (Set α)}
    {R : Flat → Set α → Prop} (h : List.Forall₂ R fs Es) :
    ∃ ps : List (BlockPair α), ps.map Prod.fst = fs ∧ ps.map Prod.snd = Es ∧ ∀ p ∈ ps, R p.1 p.2 := by
  induction h with
  | nil => exact ⟨[], rfl, rfl, by simp⟩
  | @cons f E fs Es hr _ ih =>
    obtain ⟨ps, hf, he, hp⟩ := ih
    refine ⟨(f, E) :: ps, by simp [hf], by simp [he], ?_⟩
    intro p hp'
    rcases List.mem_cons.mp hp' with rfl | hm
    · exact hr
    · exact hp p hm

private theorem list_forall₂ {α : Type} (ps : List (BlockPair α)) {R : Flat → Set α → Prop}
    (h : ∀ p ∈ ps, R p.1 p.2) : List.Forall₂ R (ps.map Prod.fst) (ps.map Prod.snd) := by
  induction ps with
  | nil => exact .nil
  | cons p ps ih =>
    exact .cons (h _ List.mem_cons_self) (ih (fun q hq => h q (List.mem_cons_of_mem _ hq)))

private theorem parts_pairs {r : Reads} {α : Type} {dims : List String} {n : Nat} {v : View α dims n}
    {A : Set α} (h : r.Holds v A) : ∃ ps : List (BlockPair α), ps.map Prod.fst = r.parts ∧
      gather ps = A ∧ ∀ p ∈ ps, p.1.Holds v p.2 := by
  by_cases hb : r.blocks = []
  · refine ⟨[(r.toFlat, A)], by simp [Reads.parts, hb], by simp [gather_cons, gather_nil], ?_⟩
    simpa [Reads.Holds, hb] using h
  · simp only [Reads.Holds, hb, ite_false] at h
    obtain ⟨Es, he, hEs⟩ := h.2
    obtain ⟨ps, hfs, hss, hp⟩ := list_from_forall₂ hEs
    refine ⟨ps, by simpa [Reads.parts, List.isEmpty_iff, hb] using hfs, ?_, hp⟩
    rw [he, ← hss]
    ext e
    simp [gather]
    aesop

private theorem gather_filter {α : Type} {ps : List (BlockPair α)} {p : BlockPair α → Bool}
    (h : ∀ x ∈ ps, p x = false → x.2 = ∅) : gather (ps.filter p) = gather ps := by
  ext e
  constructor
  · rintro ⟨x, hx, he⟩
    exact ⟨x, (List.mem_filter.mp hx).1, he⟩
  · rintro ⟨x, hx, he⟩
    cases hp : p x
    · rw [h x hx hp] at he
      exact he.elim
    · exact ⟨x, List.mem_filter.mpr ⟨hx, hp⟩, he⟩

private abbrev SoundBlock {α : Type} {dims : List String} {n : Nat} (v : View α dims n) (p : BlockPair α) :=
  Good dims p.1 ∧ p.1.Holds v p.2

private theorem filter_pairs {r : Reads} {α : Type} {dims : List String} {n : Nat} {v : View α dims n}
    {A : Set α} (h : r.Holds v A) (hv : ∀ f ∈ r.parts, (f.repeats || (f.void && !f.unread)) = false) :
    ∃ ps : List (BlockPair α), ps.map Prod.fst = r.parts.filter (!·.void) ∧ gather ps = A ∧
      ∀ p ∈ ps, SoundBlock v p := by
  obtain ⟨ps, hf, hE, hs⟩ := parts_pairs h
  let keep (p : BlockPair α) := !p.1.void
  refine ⟨ps.filter keep, ?_, ?_, ?_⟩
  · rw [← hf, List.filter_map]
    rfl
  · rw [gather_filter, hE]
    intro x hx hcut
    have hg := hv x.1 (hf ▸ List.mem_map_of_mem hx)
    have hvoid : x.1.void = true := by simpa [keep] using hcut
    have hu : x.1.unread = true := by
      simpa [hvoid] using (Bool.or_eq_false_iff.mp hg).2
    exact meets_unread_empty hu (hs x hx).1
  · intro x hx
    obtain ⟨hm, hk⟩ := List.mem_filter.mp hx
    have hr := (Bool.or_eq_false_iff.mp (hv x.1 (hf ▸ List.mem_map_of_mem hm))).1
    exact ⟨good_of_guards hr (by simpa [keep] using hk), hs x hm⟩

private theorem map_fst_erase {α : Type} (ps : List (BlockPair α)) (i : Nat) :
    (ps.eraseIdx i).map Prod.fst = (ps.map Prod.fst).eraseIdx i := by
  induction i generalizing ps with
  | zero => cases ps <;> rfl
  | succ i ih => cases ps <;> simp [List.eraseIdx, ih]

private theorem absorb_pairs {α : Type} {dims : List String} {n : Nat} {v : View α dims n} (fuel : Nat)
    (ps : List (BlockPair α)) (p : BlockPair α) (hs : ∀ x ∈ ps, SoundBlock v x)
    (hp : SoundBlock v p) :
    ∃ qs : List (BlockPair α), qs.map Prod.fst = absorb fuel (ps.map Prod.fst) p.1 ∧
      gather qs = gather ps ∪ p.2 ∧ ∀ x ∈ qs, SoundBlock v x := by
  have append_ok (ps : List (BlockPair α)) (p : BlockPair α)
      (hs : ∀ x ∈ ps, SoundBlock v x) (hp : SoundBlock v p)
      (x : BlockPair α) (hx : x ∈ ps ++ [p]) : SoundBlock v x := by
    rcases List.mem_append.mp hx with hx | hx
    · exact hs x hx
    · cases List.eq_of_mem_singleton hx
      exact hp
  induction fuel generalizing ps p with
  | zero => exact ⟨ps ++ [p], by simp [absorb], by simp [gather_append, gather_cons, gather_nil], append_ok ps p hs hp⟩
  | succ fuel ih =>
    rw [absorb]
    split
    · rename_i i hfind
      obtain ⟨hi, hmerge, _⟩ := List.findIdx?_eq_some_iff_getElem.mp hfind
      have hi' : i < ps.length := by simpa using hi
      let x : BlockPair α := ps[i]
      have hix : (ps.map Prod.fst)[i]! = x.1 := by rw [getElem!_pos (ps.map Prod.fst) i hi, List.getElem_map]
      rw [List.getElem_map] at hmerge
      have hx := hs x (List.getElem_mem hi')
      let m : BlockPair α := (product x.1 p.1, x.2 ∪ p.2)
      have hm : SoundBlock v m :=
        ⟨good_joined (product_may _ _) (product_box _ _) hx.1, product_holds hx.1 hp.1 hx.2 hp.2 hmerge⟩
      obtain ⟨qs, hf, he, hqs⟩ := ih (ps.eraseIdx i) m
        (fun z hz => hs z ((List.eraseIdx_sublist _ _).mem hz)) hm
      refine ⟨qs, ?_, ?_, hqs⟩
      · simpa only [map_fst_erase, hix, m] using hf
      · have he' := (gather_perm (List.getElem_cons_eraseIdx_perm hi')).symm
        rw [gather_cons] at he'
        rw [he, he']
        change gather (ps.eraseIdx i) ∪ (x.2 ∪ p.2) = (x.2 ∪ gather (ps.eraseIdx i)) ∪ p.2
        rw [Set.union_assoc, Set.union_left_comm (gather (ps.eraseIdx i)) x.2 p.2]
    · exact ⟨ps ++ [p], by simp, by simp [gather_append, gather_cons, gather_nil], append_ok ps p hs hp⟩

private theorem absorb_fold_pairs {α : Type} {dims : List String} {n : Nat} {v : View α dims n}
    (ps rs : List (BlockPair α)) (hs : ∀ x ∈ ps, SoundBlock v x) (hr : ∀ x ∈ rs, SoundBlock v x) :
    ∃ qs : List (BlockPair α),
      qs.map Prod.fst = (rs.map Prod.fst).foldl (fun bs b => absorb (bs.length + 1) bs b) (ps.map Prod.fst) ∧
      gather qs = gather ps ∪ gather rs ∧ ∀ x ∈ qs, SoundBlock v x := by
  induction rs generalizing ps with
  | nil => exact ⟨ps, rfl, by simp [gather_nil], hs⟩
  | cons r rs ih =>
    obtain ⟨ts, ht, he, hts⟩ := absorb_pairs ((ps.map Prod.fst).length + 1) ps r hs (hr _ List.mem_cons_self)
    obtain ⟨qs, hf, hq, hqs⟩ := ih ts hts (fun p hp => hr p (List.mem_cons_of_mem _ hp))
    refine ⟨qs, ?_, ?_, hqs⟩
    · simpa only [List.map_cons, List.foldl_cons, ht] using hf
    · rw [hq, he, gather_cons, Set.union_assoc]

private theorem fold_pairs {α : Type} {R : Flat → Set α → Prop} (op : Flat → Flat → Flat)
    (hstep : ∀ a b Ea Eb, R a Ea → R b Eb → R (op a b) (Ea ∪ Eb))
    (p : BlockPair α) (ps : List (BlockPair α)) (hp : R p.1 p.2) (hs : ∀ q ∈ ps, R q.1 q.2) :
    R ((ps.map Prod.fst).foldl op p.1) (gather (p :: ps)) := by
  induction ps generalizing p with
  | nil => simpa [gather_cons, gather_nil] using hp
  | cons q qs ih =>
    have h := ih (op p.1 q.1, p.2 ∪ q.2) (hstep _ _ _ _ hp (hs q List.mem_cons_self))
      (fun r hr => hs r (List.mem_cons_of_mem _ hr))
    simpa [gather_cons, Set.union_assoc] using h

private theorem summarize_pairs {α : Type} {dims : List String} {n : Nat} {v : View α dims n}
    (p q : BlockPair α) (ps : List (BlockPair α)) (hs : ∀ x ∈ p :: q :: ps, SoundBlock v x) :
    (if (p :: q :: ps).length > maxBlocks
      then Reads.ofFlat (((q :: ps).map Prod.fst).foldl common p.1)
      else { ((q :: ps).map Prod.fst).foldl product p.1 with blocks := (p :: q :: ps).map Prod.fst, every := false }
    ).Holds v (gather (p :: q :: ps)) := by
  split
  · have step (a b : Flat) (Ea Eb : Set α)
        (ha : Good dims a ∧ a.Holds v Ea) (hb : Good dims b ∧ b.Holds v Eb) :
        Good dims (common a b) ∧ (common a b).Holds v (Ea ∪ Eb) :=
      ⟨good_joined (common_may a b) (common_box a b) ha.1, common_holds ha.1 hb.1 ha.2 hb.2⟩
    exact (fold_pairs (R := fun f E => Good dims f ∧ f.Holds v E) common step p (q :: ps) (hs _ List.mem_cons_self)
      (fun r hr => hs r (List.mem_cons_of_mem _ hr))).2
  · have step (a b : Flat) (Ea Eb : Set α)
        (ha : Good dims a ∧ Projection v a Ea) (hb : Good dims b ∧ Projection v b Eb) :
        Good dims (product a b) ∧ Projection v (product a b) (Ea ∪ Eb) :=
      ⟨good_joined (product_may a b) (product_box a b) ha.1, product_projection ha.1 hb.1 ha.2 hb.2⟩
    have project (r : BlockPair α) (hr : r ∈ p :: q :: ps) :
        Good dims r.1 ∧ Projection v r.1 r.2 :=
      ⟨(hs r hr).1, (hs r hr).2.1, holds_somewhere (hs r hr).1 (hs r hr).2⟩
    have hproj := (fold_pairs (R := fun f E => Good dims f ∧ Projection v f E) product step p (q :: ps)
      (project _ List.mem_cons_self) (fun r hr => project r (List.mem_cons_of_mem _ hr))).2
    refine ⟨?_, (p :: q :: ps).map Prod.snd, ?_, ?_⟩
    · exact ⟨hproj.1, hproj.2⟩
    · ext e
      simp [gather]
      aesop
    · exact list_forall₂ (p :: q :: ps) fun r hr => (hs r hr).2

/-- Two readers' reads of one tensor: the join describes their union. -/
theorem join_holds {a b : Reads} {α : Type} {dims : List String} {n : Nat} {v : View α dims n} {A B : Set α}
    (ha : a.Holds v A) (hb : b.Holds v B) : (join a b).Holds v (A ∪ B) := by
  unfold join
  split
  · rename_i hu
    rw [meets_unread_empty hu (holds_meets ha), Set.empty_union]
    exact hb
  · split
    · rename_i hu
      rw [meets_unread_empty hu (holds_meets hb), Set.union_empty]
      exact ha
    · split
      · apply holds_top
        rintro x (hx | hx)
        · obtain ⟨e, he, hp, hb⟩ := holds_meets ha x hx
          exact ⟨e, he, hp.1, hb.1⟩
        · obtain ⟨e, he, hp, hb⟩ := holds_meets hb x hx
          exact ⟨e, he, hp.1, hb.1⟩
      · rename_i hn
        have hguards (f : Flat) (hf : f ∈ a.parts ++ b.parts) :
            (f.repeats || (f.void && !f.unread)) = false := by
          apply Bool.eq_false_iff.mpr
          intro h
          exact hn (List.any_eq_true.mpr ⟨f, hf, h⟩)
        obtain ⟨ps, hpa, hEa, hp⟩ := filter_pairs ha
          (fun f hf => hguards f (List.mem_append_left _ hf))
        obtain ⟨rs, hrb, hEb, hr⟩ := filter_pairs hb
          (fun f hf => hguards f (List.mem_append_right _ hf))
        obtain ⟨qs, hqs, hE, hsound⟩ := absorb_fold_pairs ps rs hp hr
        rw [hpa, hrb] at hqs
        rw [hEa, hEb] at hE
        rw [← hqs, ← hE]
        cases qs with
        | nil =>
          rw [gather_nil]
          exact holds_none
        | cons p ps =>
          cases ps with
          | nil => simpa [gather_cons, gather_nil, Reads.ofFlat, Reads.Holds] using (hsound p List.mem_cons_self).2
          | cons q ps => simpa only [List.map_cons, List.length_cons, List.length_map] using summarize_pairs p q ps hsound

/-! ### Combining runs and seeds -/

private theorem within_inBox {p c : Flat} {dims : List String} {y : String → Rat}
    (hc : (c.features.map (·.1)).Nodup) (hw : within p c = true)
    (hy : p.InBox dims y) : ∃ z, (∀ d ∈ dims, z d = y d) ∧ c.InBox dims z := by
  let z (d : String) := if d ∈ dims ∨ ((featDict p.features).lookup d).isSome then y d else 0
  have hz : ∀ d ∈ dims, z d = y d := by
    intro d hd
    simp [z, hd]
  refine ⟨z, hz, fun d hd => hz d hd ▸ hy.1 d hd, ?_⟩
  rintro ⟨d, ps⟩ hd
  have hl := lookup_featDict_of_mem hc hd
  have hkey : d ∈ (featDict c.features).map (·.1) := by
    obtain ⟨l₁, l₂, h, _⟩ := List.lookup_eq_some_iff.mp hl
    simp [h]
  have hpart : inParts (partsOf p.features d) (z d) ∧ 0 ≤ z d ∧ z d < 1 := by
    rw [partsOf, inParts_merged]
    cases hp : (featDict p.features).lookup d with
    | none =>
      rw [Option.getD_none]
      have hunit : 0 ≤ z d ∧ z d < 1 := by
        by_cases hd' : d ∈ dims
        · rw [hz d hd']
          exact hy.1 d hd'
        · simp [z, hp, hd']
      exact ⟨⟨(0, 1), by simp, hunit⟩, hunit⟩
    | some qs =>
      simpa [z, hp] using hy.2 (d, qs) (lookup_featDict_mem hp)
  have hcpart : inParts (partsOf c.features d) (z d) := by
    obtain ⟨⟨a, b⟩, hab, ha, hb⟩ := hpart.1
    have hd' : d ∈ (((featDict p.features).map (·.1) ++ (featDict c.features).map (·.1)).eraseDups) := by
      simp [hkey]
    have hseg := List.all_eq_true.mp (List.all_eq_true.mp hw d hd') (a, b) hab
    obtain ⟨⟨u, v⟩, huv, h⟩ := List.any_eq_true.mp hseg
    have ⟨h₁, h₂⟩ : u ≤ a ∧ b ≤ v := by
      simpa only [Bool.and_eq_true, decide_eq_true_eq] using h
    exact ⟨(u, v), huv, h₁.trans ha, hb.trans_le h₂⟩
  exact ⟨by simpa [partsOf, hl, inParts_merged] using hcpart, hpart.2⟩


/-! ### Holds -/

/-- A record that reads everything. -/
private theorem holds_all {α : Type} {dims : List String} {n : Nat} (v : View α dims n) (r : Flat)
    (hm : r.may = none) (hf : r.features = [])
    (hev : r.every = true) (hany : r.anyRead = true → 1 ≤ n) : r.Holds v Set.univ := by
  refine ⟨fun a _ => ?_, ?_⟩
  · obtain ⟨e, he⟩ := v.some_point a
    obtain ⟨h1, h2⟩ := v.in_range a e he
    exact ⟨e, he, ⟨h1, fun ks hks => by simp [hm] at hks⟩, ⟨h2, by simp [hf]⟩⟩
  · simp only [hev, ite_true]
    refine ⟨fun q hq y hy => ?_, fun ha _ y hy => ?_⟩
    · obtain ⟨a, ha⟩ := v.total (q, y) hq.1 hy.1
      exact ⟨a, trivial, y, fun _ _ => rfl, ha⟩
    · obtain ⟨a, ha⟩ := v.total (0, y) (by have := hany ha; omega) hy.1
      exact ⟨0, a, trivial, y, fun _ _ => rfl, ha⟩

/-- A loss input, every entry of which the loss reads. -/
theorem seedAt_holds {fl : Floors} {least : Option CExpr} {sh : Shape} (hF : AtLeast fl sh.ρ) {α : Type}
    {dims : List String} {n : Nat} (v : View α dims n)
    (hl : match least with | some l => (lower l).valueWith sh.ρ ≤ n | none => n = 1) :
    (Reads.ofFlat (seedAt fl least)).Holds v Set.univ := by
  have hleast : (lower (least.getD (.const 1))).valueWith sh.ρ ≤ (n : Int) := by
    cases least with
    | none =>
      change n = 1 at hl
      subst n
      simp [lower, bound, CExpr.inClass, CExpr.valueWith]
    | some l => exact hl
  change Flat.Holds (if Id.run ((floorCmp false fl).atLeast (least.getD (.const 1)) 1) = true then ALL
    else { ALL with anyRead := false }) v Set.univ
  split
  · rename_i h
    have hn : 1 ≤ (n : Int) := (floorCmp_atLeast h hF).trans hleast
    exact holds_all v ALL rfl rfl rfl (fun _ => by omega)
  · exact holds_all v _ rfl rfl rfl (fun h => by cases h)

theorem seedEventually_holds {least : Option CExpr} {sh : Shape}
    (hF : AtLeast (floorsOf (seedEventually least).2) sh.ρ) {α : Type} {dims : List String} {n : Nat}
    (v : View α dims n) (hl : match least with | some l => (lower l).valueWith sh.ρ ≤ n | none => n = 1) :
    (Reads.ofFlat (seedEventually least).1).Holds v Set.univ := by
  cases least <;> exact seedAt_holds hF v hl

/-- The run at every length and the eventual run, both describing the read at a shape both hold at, combine into a
    record describing it. -/
theorem combine_holds {p c : Reads} {α : Type} {dims : List String} {n : Nat} {v : View α dims n} {A : Set α}
    (hp : p.Holds v A) (hc : c.Holds v A) : (combine p c).Holds v A := by
  unfold combine
  split
  · rename_i h
    simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, List.isEmpty_iff] at h
    obtain ⟨⟨⟨⟨hp0, hc0⟩, hcu⟩, hcn⟩, hw⟩ := h
    have hp' : p.toFlat.Holds v A := by simpa [Reads.Holds, hp0] using hp
    have hc' : c.toFlat.Holds v A := by simpa [Reads.Holds, hc0] using hc
    change Flat.Holds ⟨c.must, p.may, c.anyRead, p.features, c.missing, c.every⟩ v A
    refine ⟨fun a ha => ?_, ?_⟩
    · exact hp'.1 a ha
    · cases hev : c.every
      · have hl := hc'.2
        simp only [hev, Bool.false_eq_true, ↓reduceIte] at hl ⊢
        exact ⟨hl.1, fun hany _ => hl.2 hany hcu⟩
      · have hl := hc'.2
        simp only [hev, ite_true] at hl ⊢
        refine ⟨fun q hq y hy => ?_, fun hany _ y hy => ?_⟩
        · obtain ⟨z, hz, hzbox⟩ := within_inBox hcn hw hy
          obtain ⟨a, ha, r, hr, hmem⟩ := hl.1 q hq z hzbox
          exact ⟨a, ha, r, fun d hd => (hr d hd).trans (hz d hd), hmem⟩
        · obtain ⟨z, hz, hzbox⟩ := within_inBox hcn hw hy
          obtain ⟨q, a, ha, r, hr, hmem⟩ := hl.2 hany hcu z hzbox
          exact ⟨q, a, ha, r, fun d hd => (hr d hd).trans (hz d hd), hmem⟩
  · exact hp

end TensorEngine.Core.Reads
