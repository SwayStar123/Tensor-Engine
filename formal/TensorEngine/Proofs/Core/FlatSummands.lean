/- Soundness of the flat scales' summands (`Core/FlatNormal.lean`): `summands f g` answers group pairs of which one
   attains `f + g` on each nonnegative ray; no pair exceeds it (`le_sval`: `gval r F + gval r H ≤ sval r f + sval r g`
   for groups of `f` and `g`), so the max over the answered pairs of their groups' sums is exactly `f + g`
   (`summands_sum`). -/
import TensorEngine.Proofs.Core.FlatSearch

namespace TensorEngine.Core.Flat

variable {r : Int → ℝ}

/-- A `filterM` answer is drawn from the input, and keeps each member whose predicate answers true. -/
private theorem answers_filterAuxM {α : Type} {q : α → M Bool} {l acc res : List α}
    (h : Answers (l.filterAuxM q acc) res) :
    (∀ a ∈ res, a ∈ acc ∨ a ∈ l) ∧ (∀ a ∈ acc, a ∈ res) ∧
      ∀ a ∈ l, ∃ b, Answers (q a) b ∧ (b = true → a ∈ res) := by
  induction l generalizing acc with
  | nil =>
    rw [List.filterAuxM] at h
    obtain rfl := h.pure
    exact ⟨fun a ha => .inl ha, fun a ha => ha, by simp⟩
  | cons x t ih =>
    rw [List.filterAuxM] at h
    obtain ⟨b, hb, h⟩ := h.bind
    obtain ⟨hres, hacc, hkeep⟩ := ih h
    refine ⟨fun a ha => ?_, fun a ha => hacc a ?_, fun a ha => ?_⟩
    · rcases hres a ha with ha | ha
      · cases b
        · exact .inl ha
        · rcases List.mem_cons.1 ha with rfl | ha
          · exact .inr List.mem_cons_self
          · exact .inl ha
      · exact .inr (List.mem_cons_of_mem _ ha)
    · cases b
      · exact ha
      · exact List.mem_cons_of_mem _ ha
    · rcases List.mem_cons.1 ha with rfl | ha
      · refine ⟨b, hb, fun e => hacc a ?_⟩
        subst e
        exact List.mem_cons_self
      · exact hkeep a ha

private theorem answers_filterM {α : Type} {q : α → M Bool} {l res : List α}
    (h : Answers (l.filterM q) res) :
    (∀ a ∈ res, a ∈ l) ∧ ∀ a ∈ l, ∃ b, Answers (q a) b ∧ (b = true → a ∈ res) := by
  rw [List.filterM] at h
  obtain ⟨as, has, h⟩ := h.bind
  obtain rfl := h.pure
  obtain ⟨hres, _, hkeep⟩ := answers_filterAuxM has
  refine ⟨fun a ha => ?_, fun a ha => ?_⟩
  · simpa using hres a (List.mem_reverse.1 ha)
  · obtain ⟨b, hb, hk⟩ := hkeep a ha
    exact ⟨b, hb, fun e => List.mem_reverse.2 (hk e)⟩

/-- On a separating ray, the options of a group attaining the max have the strict minimisers `search` needs. -/
private theorem summandOptions_strict {s : Scale} {F : Group} (c : Canonical s) (hF : F ∈ s)
    (hmax : gval r F = sval r s) (hr : ∀ i, 0 ≤ r i)
    (sep : ∀ a ∈ s.flatten, ∀ b ∈ s.flatten, a ≠ b → val r a ≠ val r b) :
    ∀ p ∈ summandOptions s F,
      ((∀ m ∈ p.1, Mono.wf m = true) ∧ ∀ m ∈ p.2, Mono.wf m = true) ∧
        ∃ h ∈ p.2, (∀ m ∈ p.1, m ≠ h → val r h < val r m) ∧ ∀ o ∈ p.2, o ≠ h → val r h < val r o := by
  intro p hp
  obtain ⟨hs, hhs, rfl⟩ := List.mem_map.1 hp
  have hs_mem : hs ∈ s := (List.mem_filter.1 hhs).1
  refine ⟨⟨(c F hF).2, fun m hm => (c hs hs_mem).2 m (List.mem_filter.1 hm).1⟩, ?_⟩
  obtain ⟨h0, h0_mem, h0_min⟩ := exists_gval_eq (r := r) (c hs hs_mem).1
  have below_F : ∀ m ∈ F, val r h0 ≤ val r m := fun m hm => by
    rw [← h0_min]
    exact (le_sval hs_mem).trans (hmax ▸ gval_le hm)
  have strict : ∀ m ∈ F, m ≠ h0 → val r h0 < val r m := fun m hm ne =>
    lt_of_le_of_ne (below_F m hm)
      (sep h0 (List.mem_flatten_of_mem hs_mem h0_mem) m (List.mem_flatten_of_mem hF hm) ne.symm)
  refine ⟨h0, List.mem_filter.2 ⟨h0_mem, ?_⟩, strict, fun o ho ne => ?_⟩
  · rw [Bool.not_eq_true', List.any_eq_false]
    intro m hm hle
    rw [Bool.and_eq_true, bne_iff_ne] at hle
    have := val_le ((c F hF).2 m hm) ((c hs hs_mem).2 h0 h0_mem) hle.1 hr
    exact absurd this (not_le.2 (strict m hm hle.2))
  · have o_mem := (List.mem_filter.1 ho).1
    refine lt_of_le_of_ne (h0_min ▸ gval_le o_mem) ?_
    exact sep h0 (List.mem_flatten_of_mem hs_mem h0_mem) o (List.mem_flatten_of_mem hs_mem o_mem) ne.symm

theorem summands_sound {f g : Scale} {ps : List (Nat × Nat)} (h : Answers (summands f g) ps) (hf : f ≠ [])
    (hg : g ≠ []) (cf : Canonical f) (cg : Canonical g) (hr : ∀ i, 0 ≤ r i) :
    (∀ p ∈ ps, p.1 < f.length ∧ p.2 < g.length) ∧
      ∃ p ∈ ps, gval r f[p.1]! + gval r g[p.2]! = sval r f + sval r g := by
  obtain ⟨sub, keep⟩ := answers_filterM h
  have range : ∀ p : Nat × Nat,
      (p ∈ (List.range f.length).flatMap fun i => (List.range g.length).map fun j => (i, j)) ↔
        p.1 < f.length ∧ p.2 < g.length := by
    rintro ⟨i, j⟩
    simp
  refine ⟨fun p hp => (range p).1 (sub p hp), ?_⟩
  by_contra none
  obtain ⟨F, hF, sF⟩ := exists_sval_eq (r := r) hf
  obtain ⟨H, hH, sH⟩ := exists_sval_eq (r := r) hg
  -- the strict inequalities at `r` to keep
  classical
  let P := (f.flatten.flatMap fun a => g.flatten.flatMap fun b =>
    F.flatMap fun m => H.map fun n => (Mono.add a b, Mono.add m n)).filter fun q => val r q.1 < val r q.2
  have wfS : ∀ m ∈ f.flatten ++ g.flatten, Mono.wf m = true := by
    intro m hm
    rcases List.mem_append.1 hm with hm | hm
    · obtain ⟨G, hG, hm⟩ := List.mem_flatten.1 hm
      exact (cf G hG).2 m hm
    · obtain ⟨G, hG, hm⟩ := List.mem_flatten.1 hm
      exact (cg G hG).2 m hm
  obtain ⟨r', hr', keepP, sep⟩ := exists_generic_near (f.flatten ++ g.flatten) wfS hr P
    (fun q hq => of_decide_eq_true (List.mem_filter.1 hq).2)
  obtain ⟨F', hF', sF'⟩ := exists_sval_eq (r := r') hf
  obtain ⟨H', hH', sH'⟩ := exists_sval_eq (r := r') hg
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hF'
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hH'
  -- the pair of maximal groups at `r'` is answered
  have answered : (i, j) ∈ ps := by
    obtain ⟨b, hb, hk⟩ := keep (i, j) ((range (i, j)).2 ⟨hi, hj⟩)
    obtain ⟨o, ho, hb⟩ := hb.bind
    apply hk
    rw [← hb.pure]
    rw [getElem!_pos f i hi, getElem!_pos g j hj] at ho
    have optf := summandOptions_strict cf hF' sF'.symm hr' fun a ha b hb =>
      sep a (List.mem_append_left _ ha) b (List.mem_append_left _ hb)
    have optg := summandOptions_strict cg hH' sH'.symm hr' fun a ha b hb =>
      sep a (List.mem_append_right _ ha) b (List.mem_append_right _ hb)
    have opt := fun p hp => (List.mem_append.1 hp).elim (optf p) (optg p)
    exact search_some ho (fun p hp => (opt p hp).1) hr' (fun p hp => (opt p hp).2)
  have strict : gval r f[i] + gval r g[j] < sval r f + sval r g := by
    refine lt_of_le_of_ne (add_le_add (le_sval hF') (le_sval hH')) fun e => none ⟨(i, j), answered, ?_⟩
    rw [getElem!_pos f i hi, getElem!_pos g j hj]
    exact e
  obtain ⟨a, ha, ga⟩ := exists_gval_eq (r := r) (cf _ hF').1
  obtain ⟨b, hb, gb⟩ := exists_gval_eq (r := r) (cg _ hH').1
  obtain ⟨m, hm, gm⟩ := exists_gval_eq (r := r') (cf F hF).1
  obtain ⟨n, hn, gn⟩ := exists_gval_eq (r := r') (cg H hH).1
  have wa := (cf _ hF').2 a ha
  have wb := (cg _ hH').2 b hb
  have wm := (cf F hF).2 m hm
  have wn := (cg H hH).2 n hn
  have memP : (Mono.add a b, Mono.add m n) ∈ P := by
    refine List.mem_filter.2 ⟨?_, decide_eq_true ?_⟩
    · simp only [List.mem_flatMap, List.mem_map]
      exact ⟨a, List.mem_flatten_of_mem hF' ha, b, List.mem_flatten_of_mem hH' hb, m, hm, n, hn, rfl⟩
    · have hFm : gval r F ≤ val r m := gval_le hm
      have hHn : gval r H ≤ val r n := gval_le hn
      rw [val_add wa wb, val_add wm wn, ← ga, ← gb]
      rw [sF, sH] at strict
      exact strict.trans_le (add_le_add hFm hHn)
  have lt := keepP _ memP
  rw [val_add wa wb, val_add wm wn] at lt
  have max_le : val r' m + val r' n ≤ gval r' f[i] + gval r' g[j] := by
    rw [← gm, ← gn, ← sF', ← sH']
    exact add_le_add (le_sval hF) (le_sval hH)
  have min_le : gval r' f[i] + gval r' g[j] ≤ val r' a + val r' b := add_le_add (gval_le ha) (gval_le hb)
  exact absurd lt (not_lt.2 (max_le.trans min_le))

/-- The group of pairwise sums, as `Envelope.__add__` builds it from a pair of groups. -/
def sums (G H : Group) : Group := G.flatMap fun a => H.map (Mono.add a)

private theorem mem_sums {G H : Group} {m : Mono} : m ∈ sums G H ↔ ∃ a ∈ G, ∃ b ∈ H, Mono.add a b = m := by
  simp [sums]

private theorem sums_spec {G H : Group} (cG : G ≠ [] ∧ ∀ m ∈ G, Mono.wf m = true)
    (cH : H ≠ [] ∧ ∀ m ∈ H, Mono.wf m = true) :
    (sums G H ≠ [] ∧ ∀ m ∈ sums G H, Mono.wf m = true) ∧ gval r (sums G H) = gval r G + gval r H := by
  obtain ⟨a0, ha0, ea⟩ := exists_gval_eq (r := r) cG.1
  obtain ⟨b0, hb0, eb⟩ := exists_gval_eq (r := r) cH.1
  have mem0 : Mono.add a0 b0 ∈ sums G H := mem_sums.2 ⟨a0, ha0, b0, hb0, rfl⟩
  have ne : sums G H ≠ [] := List.ne_nil_of_mem mem0
  refine ⟨⟨ne, fun m hm => ?_⟩, le_antisymm ?_ ?_⟩
  · obtain ⟨a, ha, b, hb, rfl⟩ := mem_sums.1 hm
    exact wf_add (cG.2 a ha) (cH.2 b hb)
  · rw [ea, eb, ← val_add (cG.2 a0 ha0) (cH.2 b0 hb0)]
    exact gval_le mem0
  · obtain ⟨m, hm, e⟩ := exists_gval_eq (r := r) ne
    obtain ⟨a, ha, b, hb, rfl⟩ := mem_sums.1 hm
    rw [e, val_add (cG.2 a ha) (cH.2 b hb)]
    exact add_le_add (gval_le ha) (gval_le hb)

/-- The max over the answered pairs of their groups' sums is `f + g`, in canonical form. -/
theorem summands_sum {f g : Scale} {ps : List (Nat × Nat)} (h : Answers (summands f g) ps) (hf : f ≠ [])
    (hg : g ≠ []) (cf : Canonical f) (cg : Canonical g) (hr : ∀ i, 0 ≤ r i) :
    ps ≠ [] ∧ Canonical (ps.map fun p => sums f[p.1]! g[p.2]!) ∧
      sval r (ps.map fun p => sums f[p.1]! g[p.2]!) = sval r f + sval r g := by
  obtain ⟨range, q, hq, attains⟩ := summands_sound h hf hg cf cg hr
  have mem : ∀ p ∈ ps, f[p.1]! ∈ f ∧ g[p.2]! ∈ g := fun p hp => by
    obtain ⟨hi, hj⟩ := range p hp
    rw [getElem!_pos f p.1 hi, getElem!_pos g p.2 hj]
    exact ⟨List.getElem_mem hi, List.getElem_mem hj⟩
  have spec := fun p hp => sums_spec (r := r) (cf _ (mem p hp).1) (cg _ (mem p hp).2)
  have ne : (ps.map fun p => sums f[p.1]! g[p.2]!) ≠ [] :=
    List.ne_nil_of_mem (List.mem_map_of_mem hq)
  refine ⟨List.ne_nil_of_mem hq, fun G hG => ?_, le_antisymm ?_ ?_⟩
  · obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hG
    exact (spec p hp).1
  · obtain ⟨G, hG, e⟩ := exists_sval_eq (r := r) ne
    obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hG
    rw [e, (spec p hp).2]
    exact add_le_add (le_sval (mem p hp).1) (le_sval (mem p hp).2)
  · rw [← attains, ← (spec q hq).2]
    exact le_sval (List.mem_map_of_mem (f := fun p => sums f[p.1]! g[p.2]!) hq)

end TensorEngine.Core.Flat
