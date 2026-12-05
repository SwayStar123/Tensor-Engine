/- The per-op transfer's soundness (`Proofs/Core/Reads.lean` gives the model and the meaning of a read). -/
import TensorEngine.Proofs.Core.ReadsJoin

namespace TensorEngine.Core.Reads

/-! ### The transfer -/

private theorem id_mapM_eq_map {α β : Type} (f : α → Id β) (xs : List α) :
    (xs.mapM f : Id (List β)) = xs.map f := by
  exact List.mapM_pure (m := Id) (f := fun x => (f x : β)) (l := xs)

private theorem pullFlat_length (C : Cmp Id) (ins : List Input) (outSpan : Span)
    (yDims : List String) (out : Flat) :
    (pullFlat C ins outSpan yDims out).length = ins.length := by
  unfold pullFlat
  split
  · simp [pure]
  · split <;> simp [pure, id_mapM_eq_map]

theorem pullAt_length (ev : Bool) (fl : Floors) (ins : List Input) (outSpan : Span) (yDims : List String)
    (out : Reads) : (pullAt ev fl ins outSpan yDims out).length = ins.length := by
  unfold pullAt pull
  split
  · simp [Id.run, bind, pure, pullFlat_length]
  · simp [Id.run, bind, pure]


private theorem min_foldl_mem (d : Int) (ds : List Int) : ds.foldl min d ∈ d :: ds := by
  induction ds generalizing d with
  | nil => simp
  | cons a as ih =>
    rw [List.foldl_cons]
    rcases le_total d a with h | h
    · rw [min_eq_left h]
      rcases List.mem_cons.mp (ih d) with hd | hs
      · exact List.mem_cons.mpr (Or.inl hd)
      · exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ hs)
    · rw [min_eq_right h]
      exact List.mem_cons_of_mem _ (ih a)

/-- The comparison in `exists_` certifies the closest listed anchor, on
    either side of the tensor. -/
theorem exists_has_anchor (C : Cmp Id) (extent : Span) (ks : List Int) {n : Nat}
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int))
    (h : exists_ C ks extent = true) :
    ∃ k ∈ ks, ∃ q < n, anchor n k = some q := by
  unfold exists_ at h
  generalize he : ks.map (fun k => if 0 ≤ k then k + 1 else -k) = ds at h
  cases ds with
  | nil => contradiction
  | cons d ds =>
    have hm : ds.foldl min d ∈ ks.map (fun k => if 0 ≤ k then k + 1 else -k) := by
      rw [he]
      exact min_foldl_mem d ds
    obtain ⟨k, hk, hkd⟩ := List.mem_map.mp hm
    have hn := hCmp _ h
    rw [← hkd] at hn
    refine ⟨k, hk, ?_⟩
    by_cases hz : 0 ≤ k
    · simp only [hz, ite_true] at hn
      have hkn : k < (n : Int) := by omega
      exact ⟨k.toNat, by omega, by simp [anchor, hz, hkn]⟩
    · simp only [hz, ite_false] at hn
      have hnk : 0 ≤ (n : Int) + k := by omega
      exact ⟨((n : Int) + k).toNat, by omega, by simp [anchor, hz, hnk]⟩

private theorem run_not_missing (missing : List Nat) (q : Nat) :
    q + run missing q ∉ missing := by
  let candidates := List.range (missing.length + 1)
  let available := fun n => !missing.contains (q + n)
  change q + (candidates.find? available).getD 0 ∉ missing
  cases h : candidates.find? available with
  | some k =>
    have hk := List.find?_some h
    simpa [available] using hk
  | none =>
    have hn := List.find?_eq_none.mp h
    have hsub : candidates.map (q + ·) ⊆ missing := by
      intro i hi
      obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hi
      simpa [available] using hn k hk
    have hd : (candidates.map (q + ·)).Nodup :=
      (List.nodup_map_iff (by intro a b hab; exact Nat.add_left_cancel hab)).mpr List.nodup_range
    have hl := hd.length_le_of_subset hsub
    simp [candidates] at hl

/-- If `proven` retains `anyRead` for a cofinite position list, the count
    test supplies a concrete certain position. -/
theorem proven_has_certain (C : Cmp Id) (least : Option CExpr) {r : Flat} {n : Nat}
    (hCmp : ∀ c, C.atLeast (least.getD (.const 1)) c = true → c ≤ (n : Int))
    (hm : r.must = none) (hAny : (proven C r least).anyRead = true) :
    ∃ q, (proven C r least).Certain n q := by
  cases hFlag : r.anyRead
  · simp [proven, hm, hFlag, pure] at hAny
  · simp only [proven, hm, hFlag, bind, pure] at hAny ⊢
    split at hAny
    next hc =>
      have hn := hCmp _ hc
      refine ⟨run r.missing 0, ?_⟩
      simp only [hc, ite_true, Flat.Certain, hm]
      exact ⟨by omega, by simpa using run_not_missing r.missing 0⟩
    next => contradiction

/-- Clearing the existential certainty flag preserves coverage; the box and both
    position bounds are unchanged. -/
private theorem Flat.Covers.clearAnyRead {r : Flat} {dims : List String} {n : Nat}
    {E : Set Entry} (h : r.Covers dims n E) :
    ({r with anyRead := false} : Flat).Covers dims n E := by
  refine ⟨h.1, h.2.1, ?_⟩
  simp

/-- The final certification check can only discard a lower guarantee. -/
theorem proven_covers (C : Cmp Id) (least : Option CExpr) {r : Flat}
    {dims : List String} {n : Nat} {E : Set Entry} (h : r.Covers dims n E) :
    (proven C r least).Covers dims n E := by
  unfold proven
  split
  · simp only [bind, pure]
    split
    · exact h
    · exact Flat.Covers.clearAnyRead h
  · exact h

/-- Coverage of a set of positions for a fixed choice of output features.
The caller uses this only when the flat's feature box is relevant. -/
structure PosCovers (r : Flat) (n : Nat) (ps : Set Nat) : Prop where
  upper : ∀ p ∈ ps, r.Possible n p
  lower : ∀ p, r.Certain n p → p ∈ ps
  nonempty : r.anyRead = true → r.unread = false → ps.Nonempty

/-- Preimage of a position set through an output-to-input relation. -/
def posPull (R : Nat → Nat → Prop) (ps : Set Nat) : Set Nat :=
  {q | ∃ p ∈ ps, R p q}

private theorem norm_mem {ks : List Int} {k : Int} : k ∈ norm ks ↔ k ∈ ks := by
  simp [norm, List.mem_mergeSort]

private theorem normNat_mem {ks : List Nat} {k : Nat} : k ∈ normNat ks ↔ k ∈ ks := by
  simp [normNat, List.mem_mergeSort]

private theorem anchor_pos {n q : Nat} {k : Int} (hk : 0 ≤ k) :
    anchor n k = some q ↔ q < n ∧ k = (q : Int) := by
  unfold anchor
  simp only [hk, ite_true]
  split <;> simp_all <;> omega

private theorem anchor_neg {n q : Nat} {k : Int} (hk : k < 0) :
    anchor n k = some q ↔ q < n ∧ (n : Int) + k = (q : Int) := by
  have hn : ¬ 0 ≤ k := by omega
  unfold anchor
  simp only [hn, ite_false]
  split <;> simp_all <;> omega

private theorem PosCovers.ofUnread {r : Flat} {n : Nat} {ps : Set Nat}
    (h : PosCovers r n ps) (hu : r.may = some []) : ps = ∅ := by
  apply Set.eq_empty_iff_forall_notMem.mpr
  intro p hp
  obtain ⟨k, hk, _⟩ := (h.upper p hp).2 [] hu
  simp at hk

private theorem posCovers_none (n : Nat) : PosCovers NONE n ∅ := by
  constructor <;> simp [Flat.Certain, NONE]

private theorem posCovers_top {n : Nat} {ps : Set Nat}
    (h : ∀ q ∈ ps, q < n) : PosCovers TOP n ps := by
  refine ⟨fun q hq => ⟨h q hq, ?_⟩, ?_, ?_⟩
  · simp [TOP]
  · simp [TOP, Flat.Certain]
  · simp [TOP]

private theorem posCovers_some {n : Nat} {ps : Set Nat}
    (h : ∀ q ∈ ps, q < n) (he : ps.Nonempty) : PosCovers SOME n ps := by
  refine ⟨fun q hq => ⟨h q hq, ?_⟩, ?_, ?_⟩
  · simp [SOME]
  · simp [SOME, Flat.Certain]
  · exact fun _ _ => he

private theorem posCovers_all {n : Nat} {ps : Set Nat}
    (h : ∀ q, q ∈ ps ↔ q < n) (hn : 0 < n) : PosCovers ALL n ps := by
  refine ⟨fun q hq => ⟨(h q).mp hq, ?_⟩, fun q hq => (h q).mpr hq.1, ?_⟩
  · simp [ALL]
  · exact fun _ _ => ⟨0, (h 0).mpr hn⟩

private theorem posPull_bounded {R : Nat → Nat → Prop} {ps : Set Nat} {n : Nat}
    (hb : ∀ p q, R p q → q < n) : ∀ q ∈ posPull R ps, q < n := by
  rintro q ⟨p, _, hpq⟩
  exact hb p q hpq

private theorem posPull_nonempty {R : Nat → Nat → Prop} {ps : Set Nat}
    (he : ps.Nonempty) (hf : ∀ p ∈ ps, ∃ q, R p q) : (posPull R ps).Nonempty := by
  obtain ⟨p, hp⟩ := he
  obtain ⟨q, hq⟩ := hf p hp
  exact ⟨q, p, hp, hq⟩

private theorem id_filterM_eq_filter {α : Type} (f : α → Id Bool) (xs : List α) :
    (xs.filterM f : Id (List α)) = xs.filter f := by
  have aux (l acc : List α) :
      (List.filterAuxM f l acc : Id (List α)) = (l.filter f).reverse ++ acc := by
    induction l generalizing acc with
    | nil => rfl
    | cons a l ih =>
      rw [List.filterAuxM]
      change List.filterAuxM f l (cond (f a) (a :: acc) acc) = _
      rw [ih]
      cases ha : f a <;> simp [ha]
  simp [List.filterM, bind, pure, aux]

private theorem le_max_foldl_of_mem {xs : List Int} {d k : Int} (hk : k ∈ xs) :
    k ≤ xs.foldl max d := by
  have acc_le (xs : List Int) (d : Int) : d ≤ xs.foldl max d := by
    induction xs generalizing d with
    | nil => exact le_rfl
    | cons a xs ih => exact (le_max_left d a).trans (ih (max d a))
  induction xs generalizing d with
  | nil => simp at hk
  | cons a xs ih =>
    rw [List.foldl_cons]
    rcases List.mem_cons.mp hk with rfl | hk
    · exact (le_max_right d k).trans (acc_le xs (max d k))
    · exact ih hk

private theorem before_possible {r : Flat} {n p q : Nat} (h : r.Possible n p) (hq : q ≤ p) :
    ({r with may := before r.may} : Flat).Possible n q := by
  refine ⟨lt_of_le_of_lt hq h.1, ?_⟩
  intro ks he
  change before r.may = some ks at he
  cases hm : r.may with
  | none => simp [before, hm] at he
  | some xs =>
    obtain ⟨k, hk, ha⟩ := h.2 xs hm
    cases xs with
    | nil => simp at hk
    | cons i is =>
      rw [hm, before.eq_3 _ (by simp)] at he
      split at he
      · contradiction
      · rename_i htest
        simp only [Bool.or_eq_true, decide_eq_true_eq, List.any_eq_true, not_or] at htest
        have h0 : 0 ≤ k := by
          by_contra! hneg
          exact htest.1 ⟨k, hk, hneg⟩
        have htop : (q : Int) ≤ (i :: is).foldl max 0 := by
          have hp := (anchor_pos h0).mp ha
          have hm := le_max_foldl_of_mem (d := 0) hk
          omega
        cases he
        exact ⟨(q : Int), List.mem_map.mpr ⟨q, List.mem_range.mpr (by omega), rfl⟩,
          (anchor_pos (by omega)).mpr ⟨lt_of_le_of_lt hq h.1, rfl⟩⟩

/-- Prefix transfer covers the union of all prefixes of read output positions. -/
theorem caused_positions (C : Cmp Id) (extent : Span) {found : Flat} {n : Nat} {ps : Set Nat}
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int))
    (hf : PosCovers found n ps) (hu : found.unread = false) :
    PosCovers (caused C found extent) n (posPull (fun p q => q ≤ p) ps) := by
  have upper (r : Flat) (hm : r.may = before found.may) :
      ∀ q ∈ posPull (fun p q => q ≤ p) ps, r.Possible n q := by
    rintro q ⟨p, hp, hpq⟩
    simpa only [Flat.Possible, hm] using before_possible (hf.upper p hp) hpq
  have some_read (r : Flat) (ha : r.anyRead = found.anyRead) :
      r.anyRead = true → r.unread = false → (posPull (fun p q => q ≤ p) ps).Nonempty := by
    intro hr _
    obtain ⟨p, hp⟩ := hf.nonempty (ha ▸ hr) hu
    exact ⟨p, p, hp, le_rfl⟩
  unfold caused
  split
  · rename_i h
    simp only [pure]
    refine ⟨upper _ rfl, ?_, some_read _ rfl⟩
    intro q hq
    refine ⟨q, hf.lower q ⟨hq.1, ?_⟩, le_rfl⟩
    cases hm : found.must
    · have hnil : found.missing = [] := by simpa [hm] using h
      simp [hnil]
    · simpa only [Flat.Certain, hm] using hq.2
  · rename_i h
    have hm : found.must = none := by cases he : found.must <;> simp_all
    simp only [bind, pure, id_filterM_eq_filter]
    refine ⟨upper _ rfl, ?_, some_read _ rfl⟩
    intro q hq
    change q < n ∧ q ∉ found.missing.filter
      (fun p => !(C.atLeast extent.bound (↑(p + run found.missing p + 1)))) at hq
    by_cases hmiss : q ∈ found.missing
    · have hc : C.atLeast extent.bound (↑(q + run found.missing q + 1)) = true := by
        cases he : C.atLeast extent.bound (↑(q + run found.missing q + 1))
        · exact False.elim (hq.2 (List.mem_filter.mpr ⟨hmiss, by simp only [he, Bool.not_false]⟩))
        · rfl
      have hn := hCmp _ hc
      refine ⟨q + run found.missing q, hf.lower _ ⟨by omega, ?_⟩, by omega⟩
      simpa only [hm] using run_not_missing found.missing q
    · exact ⟨q, hf.lower q ⟨hq.1, by simpa only [hm] using hmiss⟩, le_rfl⟩

private theorem anchor_mod {n : Nat} {k : Int} {p : Nat} :
    anchor n k = some p ↔ -(n : Int) ≤ k ∧ k < (n : Int) ∧ (k % n).toNat = p := by
  by_cases hk : 0 ≤ k
  · rw [anchor_pos hk]
    constructor
    · rintro ⟨hp, rfl⟩
      rw [Int.emod_eq_of_lt (by omega) (by omega)]
      omega
    · rintro ⟨_, hkn, hp⟩
      rw [Int.emod_eq_of_lt hk hkn] at hp
      omega
  · rw [anchor_neg (by omega)]
    have mod_eq (h₁ : -(n : Int) ≤ k) : k % n = (n : Int) + k := by
      have hh := Int.emod_eq_of_lt (b := (n : Int)) (a := (n : Int) + k) (by omega) (by omega)
      have he : k = -(n : Int) + ((n : Int) + k) := by omega
      calc
        k % n = (-(n : Int) + ((n : Int) + k)) % n := congrArg (· % (n : Int)) he
        _ = (n : Int) + k := by simpa only [Int.neg_add_emod_self] using hh
    constructor
    · rintro ⟨hp, he⟩
      rw [mod_eq (by omega), he]
      omega
    · rintro ⟨hl, _, he⟩
      rw [mod_eq hl] at he
      omega

private abbrev tableColumns (supports : List (List Int)) (rows : List Int) : List Int :=
  norm (rows.flatMap fun k => if -(supports.length : Int) ≤ k && k < (supports.length : Int)
    then (supports.getD (k % (supports.length : Int)).toNat []).filter (0 ≤ ·) else [])

private theorem tableColumns_mem {supports : List (List Int)} {rows : List Int} {q : Int} :
    q ∈ tableColumns supports rows ↔
      0 ≤ q ∧ ∃ k ∈ rows, ∃ p, anchor supports.length k = some p ∧ q ∈ supports.getD p [] := by
  rw [tableColumns, norm_mem, List.mem_flatMap]
  constructor
  · rintro ⟨k, hk, hq⟩
    split at hq
    · rename_i h
      obtain ⟨hl, hu⟩ : -(supports.length : Int) ≤ k ∧ k < (supports.length : Int) := by
        simpa only [Bool.and_eq_true, decide_eq_true_eq] using h
      have ⟨hm, hz⟩ := List.mem_filter.mp hq
      exact ⟨of_decide_eq_true hz, k, hk, _, anchor_mod.mpr ⟨hl, hu, rfl⟩, hm⟩
    · simp at hq
  · rintro ⟨hz, k, hk, p, ha, hq⟩
    obtain ⟨hl, hu, hp⟩ := anchor_mod.mp ha
    exact ⟨k, hk, by simpa [hl, hu, hp, hz] using hq⟩

private theorem anchor_bound {n p : Nat} {k : Int} (h : anchor n k = some p) : p < n := by
  by_cases hk : 0 ≤ k
  · exact ((anchor_pos hk).mp h).1
  · exact ((anchor_neg (by omega)).mp h).1

private theorem listed_or_all_rows {out : Flat} {n p : Nat} (h : out.Possible n p) :
    ∃ k ∈ out.may.getD ((List.range n).map (fun j : Nat => (j : Int))), anchor n k = some p := by
  cases hm : out.may
  · refine ⟨(p : Int), ?_, (anchor_pos (by omega)).mpr ⟨h.1, rfl⟩⟩
    simpa using h.1
  · simpa only [hm, Option.getD_some] using h.2 _ hm

private theorem certain_table_rows {out : Flat} {n p : Nat} :
    (∃ k ∈ (match out.must with
      | none => ((List.range n).map (fun j : Nat => (j : Int))).filter (fun (k : Int) => !out.missing.contains k.toNat)
      | some ks => ks), anchor n k = some p) ↔ out.Certain n p := by
  cases hm : out.must with
  | none =>
    simp only [Flat.Certain, hm]
    constructor
    · rintro ⟨k, hk, ha⟩
      obtain ⟨hm, hnot⟩ := List.mem_filter.mp hk
      obtain ⟨j, _, rfl⟩ := List.mem_map.mp hm
      obtain ⟨hp, hj⟩ := (anchor_pos (by omega)).mp ha
      have : j = p := by exact_mod_cast hj
      simpa [this] using And.intro hp hnot
    · rintro ⟨hp, hnot⟩
      refine ⟨(p : Int), List.mem_filter.mpr ⟨?_, by simpa⟩, (anchor_pos (by omega)).mpr ⟨hp, rfl⟩⟩
      exact List.mem_map.mpr ⟨p, List.mem_range.mpr hp, rfl⟩
  | some ks =>
    simp only [Flat.Certain, hm]
    exact ⟨fun ⟨k, hk, ha⟩ => ⟨anchor_bound ha, k, hk, ha⟩, And.right⟩

/-- Fixed tables translate anchored output rows to nonnegative input columns. -/
theorem tabled_positions {supports : List (List Int)} {out : Flat} {n : Nat}
    {ps : Set Nat} {R : Nat → Nat → Prop}
    (hout : PosCovers out supports.length ps)
    (hR : ∀ p < supports.length, ∀ q : Nat, R p q ↔ (q : Int) ∈ supports.getD p [])
    (hb : ∀ p q, R p q → q < n) :
    PosCovers (tabled supports out) n (posPull R ps) := by
  let every := (List.range supports.length).map (fun j : Nat => (j : Int))
  let cols := tableColumns supports (out.may.getD every)
  let cert := tableColumns supports (match out.must with
    | none => every.filter (fun (k : Int) => !out.missing.contains k.toNat)
    | some ks => ks)
  have upper : ∀ q ∈ posPull R ps, q < n ∧ (q : Int) ∈ cols := by
    rintro q ⟨p, hp, hpq⟩
    have ho := hout.upper p hp
    obtain ⟨k, hk, ha⟩ := listed_or_all_rows ho
    exact ⟨hb p q hpq, tableColumns_mem.mpr ⟨by omega, k, hk, p, ha, (hR p ho.1 q).mp hpq⟩⟩
  have lower {j : Int} (hj : j ∈ cert) : j = (j.toNat : Int) ∧ j.toNat ∈ posPull R ps := by
    obtain ⟨hz, k, hk, p, ha, hmem⟩ := tableColumns_mem.mp hj
    have hc : out.Certain supports.length p := certain_table_rows.mp ⟨k, hk, ha⟩
    have he : j = (j.toNat : Int) := by omega
    exact ⟨he, p, hout.lower _ hc, (hR p hc.1 j.toNat).mpr (he ▸ hmem)⟩
  have ht : tabled supports out =
      if cols.isEmpty then NONE else ⟨some cert, some cols, out.anyRead && !cert.isEmpty, [], []⟩ := by
    cases hm : out.must <;> simp only [tabled, cert, hm] <;> rfl
  rw [ht]
  split
  · rename_i h
    have hc : cols = [] := List.isEmpty_iff.mp h
    have he : posPull R ps = ∅ := by
      apply Set.eq_empty_iff_forall_notMem.mpr
      intro q hq
      have := (upper q hq).2
      simp [hc] at this
    exact he ▸ posCovers_none _
  · refine ⟨?_, ?_, ?_⟩
    · intro q hq
      have ⟨hn, hm⟩ := upper q hq
      refine ⟨hn, ?_⟩
      intro ks he
      have hks : cols = ks := Option.some.inj he
      exact ⟨(q : Int), hks ▸ hm, (anchor_pos (by omega)).mpr ⟨hn, rfl⟩⟩
    · intro q hq
      obtain ⟨j, hj, ha⟩ := hq.2
      obtain ⟨he, hp⟩ := lower hj
      have hqj := (anchor_pos (by omega)).mp ha
      have : j.toNat = q := by omega
      exact this ▸ hp
    · intro h _
      have hne : cert ≠ [] := by
        have hg : out.anyRead = true ∧ (!cert.isEmpty) = true := by simpa only [Bool.and_eq_true] using h
        simpa using hg.2
      obtain ⟨j, hj⟩ := List.exists_mem_of_ne_nil _ hne
      exact ⟨j.toNat, (lower hj).2⟩
/-- The transfer at floors `fl`, at every shape whose free counts are at least their floors: what it says each input
    is read at describes what the op reads of it, for any output read `out` describes (possible ⊇ actual, certain ⊆
    actual). At floor 1 this is every length; `pullEventually` runs it at the floors its thresholds propose. -/
theorem pullAt_sound {ev : Bool} {fl : Floors} {ins : List Input} {outSpan : Span} {yDims : List String}
    {out : Reads} {sh : Shape} (hF : AtLeast fl sh.ρ) {ns : List Nat} {nOut : Nat}
    (hx : Extents sh ins outSpan ns nOut) {Ds : List Dep} (hDs : Ds.length = ins.length)
    (hD : ∀ j (h : j < ins.length), Allowed ins ns nOut yDims j Ds[j]) {Eout : Set Entry}
    (hE : out.Covers yDims nOut Eout) (j : Nat) (h : j < ins.length) :
    ((pullAt ev fl ins outSpan yDims out)[j]'(by rw [pullAt_length]; exact h)).Covers ins[j].dims
      (ns[j]'(by rw [hx.length]; exact h)) (pullSet (Ds[j]'(by omega)) Eout) := by
  sorry

/-- The eventual transfer is sound at every shape whose free counts are at least the floors its recorded thresholds
    propose (each leaf its largest threshold naming it: what `uncertified_builds` checks a traced build against; all
    of them from `certified_from`'s L0, their maximum over the graph). -/
theorem pullEventually_sound {ins : List Input} {outSpan : Span} {yDims : List String} {out : Reads} {sh : Shape}
    (hF : AtLeast (floorsOf (pullEventually ins outSpan yDims out).2) sh.ρ) {ns : List Nat} {nOut : Nat}
    (hx : Extents sh ins outSpan ns nOut) {Ds : List Dep} (hDs : Ds.length = ins.length)
    (hD : ∀ j (h : j < ins.length), Allowed ins ns nOut yDims j Ds[j]) {Eout : Set Entry}
    (hE : out.Covers yDims nOut Eout) (j : Nat) (h : j < ins.length) :
    ∃ r, (pullEventually ins outSpan yDims out).1[j]? = some r ∧
      r.Covers ins[j].dims (ns[j]'(by rw [hx.length]; exact h)) (pullSet (Ds[j]'(by omega)) Eout) := by
  sorry

theorem seedEventually_sound {least : Option CExpr} {sh : Shape} (hF : AtLeast (floorsOf (seedEventually least).2) sh.ρ)
    {dims : List String} {n : Nat} (hl : match least with | some l => (lower l).valueWith sh.ρ ≤ n | none => n = 1) :
    (Reads.ofFlat (seedEventually least).1).Covers dims n {e | e.1 < n ∧ ∀ d ∈ dims, 0 ≤ e.2 d ∧ e.2 d < 1} := by
  exact seedEventually_sound_of_seedAt hF hl

end TensorEngine.Core.Reads
