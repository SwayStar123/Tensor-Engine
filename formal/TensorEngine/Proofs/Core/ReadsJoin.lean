/- Two readers' reads joined, the two runs' records combined, a loss input's seed (`Proofs/Core/Reads.lean`). -/
import TensorEngine.Proofs.Core.ReadsCount

namespace TensorEngine.Core.Reads

/-! ### Joins and seeds -/

/-- Two readers' reads of one tensor: the join describes their union. -/
theorem join_sound {a b : Reads} {dims : List String} {n : Nat} {Ea Eb : Set Entry} (ha : a.Covers dims n Ea)
    (hb : b.Covers dims n Eb) : (join a b).Covers dims n (Ea ∪ Eb) := by
  sorry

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

private theorem lookup_featDict_of_mem {fs : List (String × Parts)} {d : String} {ps : Parts}
    (hn : (fs.map (·.1)).Nodup) (h : (d, ps) ∈ fs) : (featDict fs).lookup d = some ps := by
  have unique (l : List (String × Parts)) (hl : (l.map (·.1)).Nodup)
      (p q : String × Parts) (hp : p ∈ l) (hq : q ∈ l) (hk : p.1 = q.1) : p = q := by
    induction l with
    | nil => simp at hp
    | cons r rs ih =>
      have ⟨hnr, hnr'⟩ := List.nodup_cons.mp hl
      rcases List.mem_cons.mp hp with rfl | hp'
      · rcases List.mem_cons.mp hq with rfl | hq'
        · rfl
        · apply (hnr _).elim
          change p.1 ∈ _
          rw [hk]
          exact List.mem_map.mpr ⟨q, hq', rfl⟩
      · rcases List.mem_cons.mp hq with rfl | hq'
        · apply (hnr _).elim
          change q.1 ∈ _
          rw [← hk]
          exact List.mem_map.mpr ⟨p, hp', rfl⟩
        · exact ih hnr' hp' hq'
  rw [lookup_featDict]
  have hex : (fs.reverse.find? (·.1 == d)).isSome :=
    List.find?_isSome.mpr ⟨(d, ps), by simpa using h, by simp⟩
  cases hf : fs.reverse.find? (·.1 == d) with
  | none => simp [hf] at hex
  | some q =>
    have hq : q ∈ fs := by simpa using List.mem_of_find?_eq_some hf
    have hk : q.1 = d := by simpa using List.find?_some hf
    rw [unique fs hn q (d, ps) hq h hk]
    rfl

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
  have hpart : inParts (partsOf p.features d) (z d) := by
    rw [partsOf, inParts_merged]
    cases hp : (featDict p.features).lookup d with
    | none =>
      rw [Option.getD_none]
      refine ⟨(0, 1), by simp, ?_⟩
      by_cases hd' : d ∈ dims
      · rw [hz d hd']
        exact hy.1 d hd'
      · simp [z, hp, hd']
    | some qs =>
      simpa [z, hp] using hy.2 (d, qs) (lookup_featDict_mem hp)
  have hcpart : inParts (partsOf c.features d) (z d) := by
    obtain ⟨⟨a, b⟩, hab, ha, hb⟩ := hpart
    have hd' : d ∈ (((featDict p.features).map (·.1) ++ (featDict c.features).map (·.1)).eraseDups) := by
      simp [hkey]
    have hseg := List.all_eq_true.mp (List.all_eq_true.mp hw d hd') (a, b) hab
    obtain ⟨⟨u, v⟩, huv, h⟩ := List.any_eq_true.mp hseg
    have ⟨h₁, h₂⟩ : u ≤ a ∧ b ≤ v := by
      simpa only [Bool.and_eq_true, decide_eq_true_eq] using h
    exact ⟨(u, v), huv, h₁.trans ha, hb.trans_le h₂⟩
  simpa [partsOf, hl, inParts_merged] using hcpart


/-- `index_maps.reads`'s record: the run at every length and the eventual run, both describing the read at a shape
    both hold at, combine into a record describing it. -/
theorem combine_sound {p c : Reads} {dims : List String} {n : Nat} {E : Set Entry} (hp : p.Covers dims n E)
    (hc : c.Covers dims n E) : (combine p c).Covers dims n E := by
  unfold combine
  split
  · rename_i h
    simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, List.isEmpty_iff] at h
    obtain ⟨⟨⟨⟨hp0, hc0⟩, hcu⟩, hcn⟩, hw⟩ := h
    have hp' : p.toFlat.Covers dims n E := by simpa [Reads.Covers, hp0] using hp
    have hc' : c.toFlat.Covers dims n E := by simpa [Reads.Covers, hc0] using hc
    change Flat.Covers _ dims n E
    refine ⟨hp'.1, ?_, ?_⟩
    · intro q hq y hy
      obtain ⟨z, hz, hzbox⟩ := within_inBox hcn hw hy
      obtain ⟨r, hr, hmem⟩ := hc'.2.1 q hq z hzbox
      exact ⟨r, fun d hd => (hr d hd).trans (hz d hd), hmem⟩
    · intro hany _ y hy
      obtain ⟨z, hz, hzbox⟩ := within_inBox hcn hw hy
      obtain ⟨q, r, hr, hmem⟩ := hc'.2.2 hany hcu z hzbox
      exact ⟨q, r, fun d hd => (hr d hd).trans (hz d hd), hmem⟩
  · exact hp

/-- A loss input, every entry of which the loss reads. -/
theorem seedAt_sound {fl : Floors} {least : Option CExpr} {sh : Shape} (hF : AtLeast fl sh.ρ) {dims : List String}
    {n : Nat} (hl : match least with | some l => (lower l).valueWith sh.ρ ≤ n | none => n = 1) :
    (Reads.ofFlat (seedAt fl least)).Covers dims n {e | e.1 < n ∧ ∀ d ∈ dims, 0 ≤ e.2 d ∧ e.2 d < 1} := by
  have hleast : (lower (least.getD (.const 1))).valueWith sh.ρ ≤ (n : Int) := by
    cases least with
    | none =>
      change n = 1 at hl
      subst n
      simp [lower, bound, CExpr.inClass, CExpr.valueWith]
    | some l => exact hl
  change (if Id.run ((floorCmp false fl).atLeast (least.getD (.const 1)) 1) = true then ALL
    else { ALL with anyRead := false }).Covers dims n _
  split
  · rename_i h
    have hn : 1 ≤ (n : Int) := (floorCmp_atLeast h hF).trans hleast
    refine ⟨?_, ?_, ?_⟩
    · intro e he
      exact ⟨⟨he.1, by simp [ALL]⟩, ⟨he.2, by simp [ALL]⟩⟩
    · intro q hq y hy
      exact ⟨y, fun _ _ => rfl, hq.1, hy.1⟩
    · intro _ _ y hy
      exact ⟨0, y, fun _ _ => rfl, by omega, hy.1⟩
  · refine ⟨?_, ?_, ?_⟩
    · intro e he
      exact ⟨⟨he.1, by simp [ALL]⟩, ⟨he.2, by simp [ALL]⟩⟩
    · intro q hq y hy
      exact ⟨y, fun _ _ => rfl, hq.1, hy.1⟩
    · intro h
      cases h

/-- Proof for the eventual seed, whose public statement is in `ReadsPull`. -/
theorem seedEventually_sound_of_seedAt {least : Option CExpr} {sh : Shape}
    (hF : AtLeast (floorsOf (seedEventually least).2) sh.ρ) {dims : List String} {n : Nat}
    (hl : match least with | some l => (lower l).valueWith sh.ρ ≤ n | none => n = 1) :
    (Reads.ofFlat (seedEventually least).1).Covers dims n {e | e.1 < n ∧ ∀ d ∈ dims, 0 ≤ e.2 d ∧ e.2 d < 1} := by
  cases least <;> exact seedAt_sound hF hl

end TensorEngine.Core.Reads
