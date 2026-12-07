/- The per-op transfer's soundness (`Proofs/Core/Reads.lean` gives the model and the meaning of a read). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.CharP.Defs
import Mathlib.Algebra.EuclideanDomain.Basic
import Mathlib.Algebra.EuclideanDomain.Int
import Mathlib.Tactic.Ring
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

/-- The positional pipeline may defer an existential claim for a cofinite
    read until `proven` checks that some certain position exists. -/
structure PosReady (r : Flat) (n : Nat) (ps : Set Nat) : Prop where
  upper : ∀ p ∈ ps, r.Possible n p
  lower : ∀ p, r.Certain n p → p ∈ ps
  listed : r.must.isSome → r.anyRead = true → r.unread = false → ps.Nonempty

theorem PosCovers.ready {r : Flat} {n : Nat} {ps : Set Nat} (h : PosCovers r n ps) :
    PosReady r n ps := ⟨h.upper, h.lower, fun _ => h.nonempty⟩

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

private theorem le_max_foldl_of_mem {α : Type} [LinearOrder α] {xs : List α} {d k : α} (hk : k ∈ xs) :
    k ≤ xs.foldl max d := by
  have acc_le (xs : List α) (d : α) : d ≤ xs.foldl max d := by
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
private theorem lagged_ready_bounds (C : Cmp Id) (extent : Span) (lag : Nat)
    {r : Flat} {n : Nat} {ps : Set Nat} (hr : PosReady r n ps)
    (hu : r.unread = false)
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int)) :
    let l := lagged C r lag extent
    (∀ q ∈ ps, lag ≤ q → l.Possible n q) ∧
    (∀ q, l.Certain n q → q ∈ ps ∧ lag ≤ q) ∧
    (l.must.isSome → l.anyRead = true → l.unread = false → ∃ q ∈ ps, lag ≤ q) := by
  by_cases hz : lag = 0
  · subst lag
    simpa [lagged, pure] using
      (show (∀ q ∈ ps, 0 ≤ q → r.Possible n q) ∧
        (∀ q, r.Certain n q → q ∈ ps ∧ 0 ≤ q) ∧
        (r.must.isSome → r.anyRead = true → r.unread = false → ∃ q ∈ ps, 0 ≤ q) from
        ⟨fun q hq _ => hr.upper q hq, fun q hq => ⟨hr.lower q hq, Nat.zero_le _⟩,
          fun hs ha hu => (hr.listed hs ha hu).elim fun q hq => ⟨q, hq, Nat.zero_le _⟩⟩)
  · have htest : (lag == 0 || r.unread) = false := by simp [hz, hu]
    simp only [lagged, htest, Bool.false_eq_true, ite_false, bind, pure, id_filterM_eq_filter]
    cases hm : r.must with
    | none =>
      simp only [Option.isSome_none, Bool.false_eq_true, false_implies, and_true]
      refine ⟨fun q hq _ => hr.upper q hq, ?_⟩
      intro q hq
      have hqn : q ∉ normNat (r.missing ++ List.range lag) := by
        simpa only [Flat.Certain, hm] using hq.2
      have hq' := not_or.mp (by simpa only [normNat_mem, List.mem_append] using hqn)
      exact ⟨hr.lower q ⟨hq.1, by simpa only [hm] using hq'.1⟩,
        Nat.le_of_not_gt (fun hh => hq'.2 (List.mem_range.mpr hh))⟩
    | some must =>
      let keep : Int → Bool := fun q =>
        if 0 ≤ q then decide ((lag : Int) ≤ q) else C.atLeast extent.bound (lag - q)
      let may := r.may.map (·.filter fun q => q < 0 || (lag : Int) ≤ q)
      let kept := must.filter keep
      have upper : ∀ q ∈ ps, lag ≤ q → ∀ ks, may = some ks → ∃ k ∈ ks, anchor n k = some q := by
        intro q hq hlag ks hks
        cases hh : r.may with
        | none => simp [may, hh] at hks
        | some old =>
          obtain ⟨k, hk, ha⟩ := (hr.upper q hq).2 old hh
          have hmem : k ∈ old.filter (fun k : Int => k < 0 || (lag : Int) ≤ k) := by
            refine List.mem_filter.mpr ⟨hk, ?_⟩
            by_cases h0 : 0 ≤ k
            · have he := ((anchor_pos h0).mp ha).2
              simp [he, hlag]
            · have hneg : k < 0 := by omega
              simp [hneg]
          exact ⟨k, (Option.some.inj (by simpa only [may, hh, Option.map_some] using hks)) ▸ hmem, ha⟩
      have lower : ∀ k ∈ kept, ∀ q, anchor n k = some q → q ∈ ps ∧ lag ≤ q := by
        intro k hk q ha
        obtain ⟨hkm, hl⟩ := List.mem_filter.mp hk
        refine ⟨hr.lower q ⟨anchor_bound ha, ?_⟩, ?_⟩
        · rw [hm]
          exact ⟨k, hkm, ha⟩
        · by_cases h0 : 0 ≤ k
          · have he := ((anchor_pos h0).mp ha).2
            have hh : (lag : Int) ≤ k := by simpa only [keep, h0, ite_true, decide_eq_true_eq] using hl
            omega
          · have he := ((anchor_neg (by omega)).mp ha).2
            have hc : C.atLeast extent.bound ((lag : Int) - k) = true := by
              simpa only [keep, h0, ite_false] using hl
            have hh := hCmp _ hc
            omega
      let written (b : Bool) : Flat := ⟨some kept, may, b, [], []⟩
      change let l := if may == some [] then NONE else
          if r.anyRead && r.may.isSome && (r.may.getD []).all ((lag : Int) ≤ ·)
          then written true else written (exists_ C kept extent)
        (∀ q ∈ ps, lag ≤ q → l.Possible n q) ∧
        (∀ q, l.Certain n q → q ∈ ps ∧ lag ≤ q) ∧
        (l.must.isSome → l.anyRead = true → l.unread = false → ∃ q ∈ ps, lag ≤ q)
      dsimp only
      split
      · rename_i h
        have hnone : may = some [] := beq_iff_eq.mp h
        refine ⟨?_, ?_, by simp [NONE]⟩
        · intro q hq hl
          obtain ⟨k, hk, _⟩ := upper q hq hl [] hnone
          simp at hk
        · simp [NONE, Flat.Certain]
      · have build (b : Bool) (h : b = true → ∃ q ∈ ps, lag ≤ q) :
            (∀ q ∈ ps, lag ≤ q → (written b).Possible n q) ∧
            (∀ q, (written b).Certain n q → q ∈ ps ∧ lag ≤ q) ∧
            ((written b).must.isSome → (written b).anyRead = true →
              (written b).unread = false → ∃ q ∈ ps, lag ≤ q) := by
          refine ⟨fun q hq hl => ⟨(hr.upper q hq).1, upper q hq hl⟩, ?_, fun _ hb _ => h hb⟩
          intro q hq
          obtain ⟨k, hk, ha⟩ := hq.2
          exact lower k hk q ha
        split
        · rename_i hh
          apply build
          intro _
          have ⟨⟨ha, hmay⟩, hall⟩ : (r.anyRead = true ∧ r.may.isSome = true) ∧
              (r.may.getD []).all ((lag : Int) ≤ ·) = true := by
            simpa only [Bool.and_eq_true] using hh
          obtain ⟨q, hq⟩ := hr.listed (by simp [hm]) ha hu
          cases he : r.may with
          | none => simp [he] at hmay
          | some ks =>
            obtain ⟨k, hk, hkq⟩ := (hr.upper q hq).2 ks he
            have ha' : (lag : Int) ≤ k := by
              simpa only [decide_eq_true_eq] using (List.all_eq_true.mp hall) k (by simpa [he] using hk)
            have := (anchor_pos (by omega)).mp hkq
            exact ⟨q, hq, by omega⟩
        · apply build
          intro hflag
          obtain ⟨k, hk, q, _, hq⟩ := exists_has_anchor C extent kept hCmp hflag
          exact ⟨q, lower k hk q hq⟩
/-- The lag filter preserves the upper and certain positions of the
    restricted read. Its listed lower certificate also preserves existence;
    cofinite existence is checked separately by `proven`. -/
theorem lagged_positions (C : Cmp Id) (extent : Span) (lag : Nat)
    {r : Flat} {n : Nat} {ps : Set Nat} (hr : PosCovers r n ps)
    (hu : r.unread = false)
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int)) :
    let l := lagged C r lag extent
    (∀ q ∈ ps, lag ≤ q → l.Possible n q) ∧
    (∀ q, l.Certain n q → q ∈ ps ∧ lag ≤ q) ∧
    (l.must.isSome → l.anyRead = true → l.unread = false → ∃ q ∈ ps, lag ≤ q) := by
  exact lagged_ready_bounds C extent lag hr.ready hu hCmp

/-- Positional coverage with deferred cofinite existence is stable under lag filtering. -/
theorem lagged_ready (C : Cmp Id) (extent : Span) (lag : Nat)
    {r : Flat} {n : Nat} {ps : Set Nat} (hr : PosReady r n ps)
    (hu : r.unread = false)
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int)) :
    PosReady (lagged C r lag extent) n {q | q ∈ ps ∧ lag ≤ q} := by
  obtain ⟨hupper, hlower, hsome⟩ := lagged_ready_bounds C extent lag hr hu hCmp
  exact ⟨fun q hq => hupper q hq.1 hq.2, hlower, hsome⟩

private theorem pullSet_sUnion_cons (D : Dep) (E : Set Entry) (Es : List (Set Entry)) :
    pullSet D {e | ∃ B ∈ E :: Es, e ∈ B} = pullSet D E ∪ pullSet D {e | ∃ B ∈ Es, e ∈ B} := by
  ext e
  constructor
  · rintro ⟨o, ⟨B, hB, ho⟩, hd⟩
    rcases List.mem_cons.mp hB with rfl | hB
    · exact Or.inl ⟨o, ho, hd⟩
    · exact Or.inr ⟨o, ⟨B, hB, ho⟩, hd⟩
  · rintro (⟨o, ho, hd⟩ | ⟨o, ⟨B, hB, ho⟩, hd⟩)
    · exact ⟨o, ⟨E, List.mem_cons_self, ho⟩, hd⟩
    · exact ⟨o, ⟨B, List.mem_cons_of_mem _ hB, ho⟩, hd⟩

private theorem covers_none_pull {dims : List String} {n : Nat} :
    (Reads.ofFlat NONE).Covers dims n ∅ := by
  change NONE.Covers dims n ∅
  refine ⟨?_, ?_, ?_⟩
  · simp [Flat.Upper]
  · simp [Flat.Certain, NONE]
  · simp [NONE]

private theorem pullSet_sUnion_nil (D : Dep) :
    pullSet D {e | ∃ B ∈ ([] : List (Set Entry)), e ∈ B} = ∅ := by
  ext e
  simp [pullSet]

private theorem foldJoin_pull_covers {dims : List String} {n : Nat} {D : Dep}
    {fs : List Flat} {Es : List (Set Entry)}
    (hh : List.Forall₂ (fun f E => (Reads.ofFlat f).Covers dims n (pullSet D E)) fs Es)
    {r : Reads} {A : Set Entry} (ha : r.Covers dims n A) :
    (fs.foldl (fun acc f => join acc (Reads.ofFlat f)) r).Covers dims n
      (A ∪ pullSet D {e | ∃ B ∈ Es, e ∈ B}) := by
  induction hh generalizing r A with
  | nil => rw [pullSet_sUnion_nil, Set.union_empty, List.foldl_nil]; exact ha
  | cons hf _ ih =>
    rw [List.foldl_cons, pullSet_sUnion_cons, ← Set.union_assoc]
    exact ih (join_sound ha hf)

private theorem joinBlocks_pull_covers {dims : List String} {n : Nat} {D : Dep}
    {fs : List Flat} {Es : List (Set Entry)}
    (hh : List.Forall₂ (fun f E => (Reads.ofFlat f).Covers dims n (pullSet D E)) fs Es) :
    (match fs with
    | [] => Reads.ofFlat NONE
    | r :: rs => rs.foldl (fun acc f => join acc (Reads.ofFlat f)) (Reads.ofFlat r)).Covers
      dims n (pullSet D {e | ∃ B ∈ Es, e ∈ B}) := by
  cases hh with
  | nil => rw [pullSet_sUnion_nil]; exact covers_none_pull
  | cons hf hs =>
    rw [pullSet_sUnion_cons]
    exact foldJoin_pull_covers hs hf

private theorem forall₂_map_left {α β γ : Type} {P : α → β → Prop} {Q : γ → β → Prop}
    (f : α → γ) (imp : ∀ a b, P a b → Q (f a) b) {as : List α} {bs : List β}
    (h : List.Forall₂ P as bs) : List.Forall₂ Q (as.map f) bs := by
  induction h with
  | nil => exact List.Forall₂.nil
  | cons hab _ ih => exact List.Forall₂.cons (imp _ _ hab) ih

/-- Block assembly preserves the union of the reads of the independently
    transferred blocks. -/
theorem pullAt_sound_of_flat {ev : Bool} {fl : Floors} {ins : List Input}
    {outSpan : Span} {yDims : List String} {out : Reads} {nOut : Nat} {Eout : Set Entry}
    (hE : out.Covers yDims nOut Eout) (j : Nat) (hj : j < ins.length)
    {dims : List String} {n : Nat} {D : Dep}
    (hflat : ∀ f E, f.Covers yDims nOut E →
      (Reads.ofFlat ((pullFlat (floorCmp ev fl) ins outSpan yDims f).getD j NONE)).Covers
        dims n (pullSet D E)) :
    ((pullAt ev fl ins outSpan yDims out)[j]'(by rw [pullAt_length]; exact hj)).Covers
      dims n (pullSet D Eout) := by
  by_cases h0 : out.blocks = []
  · have hf := hflat out.toFlat Eout (by simpa [Reads.Covers, h0] using hE)
    have hlen : j < (pullFlat (floorCmp ev fl) ins outSpan yDims out.toFlat).length := by
      rwa [pullFlat_length]
    simpa [pullAt, pull, h0, pure, bind, Id.run, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem hlen] using hf
  · simp only [Reads.Covers, h0, ite_false] at hE
    obtain ⟨Es, he, hs⟩ := hE.2.2
    have hh : List.Forall₂ (fun f E => (Reads.ofFlat f).Covers dims n (pullSet D E))
        (out.blocks.map (fun f => (pullFlat (floorCmp ev fl) ins outSpan yDims f).getD j NONE)) Es := by
      exact forall₂_map_left _ hflat hs
    have hemp : out.blocks.isEmpty = false := by simpa [List.isEmpty_iff] using h0
    rw [he]
    simp only [pullAt, pull, hemp, Bool.false_eq_true, ite_false, id_mapM_eq_map, pure, bind,
      Id.run, List.getElem_map, List.getElem_range, List.map_map, Function.comp_def]
    exact joinBlocks_pull_covers hh
/-- For whole-output concat reads, the only missing input positions are
    obtained by subtracting a possible offset from a missing output position.
    Existence for the cofinite lower bound is handled by `proven`. -/
theorem partWhole_positions (C : Cmp Id) (i : Nat) (parts : List Span)
    {out : Flat} {n nOut offset : Nat} {ps : Set Nat} (hm : out.must = none)
    (hout : PosCovers out nOut ps) (hsize : offset + n ≤ nOut)
    (hval : ∀ b vs, C.values (.add (.const 0 :: (parts.take i).filterMap
      (fun | .expr e => some e | _ => none))) b = some vs → (offset : Int) ≤ b → (offset : Int) ∈ vs) :
    let r := partWhole C i out.missing parts
    let s := posPull (fun p q => q < n ∧ p = offset + q) ps
    (∀ q ∈ s, r.Possible n q) ∧ (∀ q, r.Certain n q → q ∈ s) := by
  let R (p q : Nat) := q < n ∧ p = offset + q
  change (∀ q ∈ posPull R ps, (partWhole C i out.missing parts).Possible n q) ∧
    (∀ q, (partWhole C i out.missing parts).Certain n q → q ∈ posPull R ps)
  have lower {q : Nat} (hq : q < n) (hmiss : offset + q ∉ out.missing) :
      q ∈ posPull R ps := by
    refine ⟨offset + q, hout.lower _ ⟨by omega, ?_⟩, hq, rfl⟩
    simpa only [hm] using hmiss
  have upper {f : Flat} (hf : f.may = none) : ∀ q ∈ posPull R ps, f.Possible n q := by
    rintro q ⟨p, _, hR⟩
    exact ⟨hR.1, by simp [hf]⟩
  unfold partWhole
  split
  · rename_i h
    refine ⟨upper rfl, fun q hq => lower hq.1 ?_⟩
    simp [List.isEmpty_iff.mp h]
  · simp only [pure, bind]
    split
    · split
      · exact ⟨upper rfl, by simp [Flat.Certain, TOP]⟩
      · rename_i vs hv
        refine ⟨upper rfl, ?_⟩
        intro q hq
        apply lower hq.1
        intro hmem
        have hw := le_max_foldl_of_mem (d := 0) hmem
        have hos : (offset : Int) ∈ vs := hval _ _ hv (by omega)
        apply hq.2
        apply normNat_mem.mpr
        apply List.mem_flatMap.mpr
        refine ⟨offset + q, hmem, List.mem_filterMap.mpr ⟨(offset : Int), hos, ?_⟩⟩
        have hle : (offset : Int) ≤ ((offset + q : Nat) : Int) := by omega
        have hq' : (((offset + q : Nat) : Int) - (offset : Int)).toNat = q := by omega
        simp only [hle, ite_true, hq']
    · exact ⟨upper rfl, by simp [Flat.Certain, TOP]⟩

/-- A start-relative anchor moves by the dropped prefix; an end-relative
    anchor keeps its spelling. This is the fast slice's coordinate change. -/
theorem slice_shift_anchor {n k p : Nat} {a : Int} (hk : k ≤ n) :
    anchor (n - k) a = some p ↔
      anchor n (if 0 ≤ a then a + k else a) = some (p + k) := by
  by_cases ha : 0 ≤ a
  · have hs : 0 ≤ a + (k : Int) := by omega
    rw [ite_eq_left ha, anchor_pos ha, anchor_pos hs]
    omega
  · have hn : a < 0 := by omega
    rw [ite_eq_right ha, anchor_neg hn, anchor_neg hn]
    omega

/-- The arithmetic range returned by `selected` is either wholly
    start-relative or a unit-step range of end-relative anchors. -/
theorem selected_range {a b c : Bound} {r : PyRange} (h : selected a b c = some r) :
    (0 ≤ r.start ∧ 0 ≤ r.stop ∧ 0 < r.step) ∨ (r.start < 0 ∧ r.stop ≤ 0 ∧ r.step = 1) := by
  unfold selected at h
  cases ha : a.lit? with
  | none => simp [ha, bind] at h
  | some start =>
    cases hb : b.lit? with
    | none => simp [ha, hb, bind] at h
    | some stop =>
      cases hc : c.lit? with
      | none => simp [ha, hb, hc, bind] at h
      | some step =>
        simp only [ha, hb, hc, bind, Option.bind_some] at h
        cases stop with
        | none =>
          change (if step.getD 1 == 1 && start.any (· < 0)
            then some ⟨start.getD 0, 0, 1⟩ else none) = some r at h
          split at h
          · rename_i htest
            have hneg : start.getD 0 < 0 := by
              have hand : (step.getD 1 == 1) = true ∧ start.any (· < 0) = true := by
                simpa only [Bool.and_eq_true] using htest
              have ha' := hand.2
              obtain ⟨x, hx, hlt⟩ := (Option.any_eq_true _ _).mp ha'
              simpa [hx] using hlt
            cases h
            exact Or.inr ⟨hneg, le_rfl, rfl⟩
          · contradiction
        | some stop =>
          change (if step.getD 1 > 0 && start.all (0 ≤ ·) && 0 ≤ stop
              then some ⟨start.getD 0, stop, step.getD 1⟩
            else if step.getD 1 == 1 && start.any (· < 0) && stop < 0
              then some ⟨start.getD 0, stop, 1⟩ else none) = some r at h
          split at h
          · rename_i htest
            have hh : (0 < step.getD 1 ∧ start.all (0 ≤ ·) = true) ∧ 0 ≤ stop := by
              simpa only [Bool.and_eq_true, decide_eq_true_eq] using htest
            have h0 : 0 ≤ start.getD 0 := by
              cases start with
              | none => exact le_rfl
              | some x => simpa using hh.1.2
            cases h
            exact Or.inl ⟨h0, hh.2, hh.1.1⟩
          · split at h
            · rename_i htest
              have hh : ((step.getD 1 == 1) = true ∧ start.any (· < 0) = true) ∧ stop < 0 := by
                simpa only [Bool.and_eq_true, decide_eq_true_eq] using htest
              obtain ⟨x, hx, hlt⟩ := (Option.any_eq_true _ _).mp hh.1.2
              cases h
              exact Or.inr ⟨by simpa [hx] using hlt, le_of_lt hh.2, rfl⟩
            · contradiction

/-- Bounds on the positions of a positive-step selected range. -/
theorem PyRange.get_bounds (r : PyRange) (hstep : 0 < r.step) {j : Nat} (hj : j < r.len) :
    r.start ≤ r.get j ∧ r.get j < r.stop := by
  have hh : (j : Int) + 1 ≤ (r.stop - r.start + r.step - 1) / r.step := by
    unfold PyRange.len at hj
    omega
  have hm := (Int.le_ediv_iff_mul_le hstep).mp hh
  have hp : 0 ≤ (j : Int) * r.step := mul_nonneg (by omega) hstep.le
  rw [add_mul, one_mul] at hm
  unfold PyRange.get
  omega

private theorem covers_position_record {n : Nat} {ks : List Int} {flag : Bool} {ps : Set Nat}
    (hu : ∀ q ∈ ps, q < n ∧ ∃ k ∈ ks, anchor n k = some q)
    (hl : ∀ q < n, ∀ k ∈ ks, anchor n k = some q → flag → q ∈ ps)
    (he : flag → ps.Nonempty) :
    PosCovers ⟨some (if flag then ks else []), some ks, flag, [], []⟩ n ps := by
  refine ⟨?_, ?_, fun h _ => he h⟩
  · intro q hq
    refine ⟨(hu q hq).1, ?_⟩
    intro js heq
    have := Option.some.inj heq
    exact this ▸ (hu q hq).2
  · intro q hq
    obtain ⟨k, hk, ha⟩ := hq.2
    cases hf : flag
    · simp [hf] at hk
    · exact hl q hq.1 k (by simpa [hf] using hk) ha hf

/-- A pick reads its single anchored input position whenever the sole
    output position is read. -/
theorem positions_pick (C : Cmp Id) (extent outExtent : Span) (parts : List Span) (alone : Bool)
    {mp : Map} {k : Int} {out : Flat} {n : Nat} {ps : Set Nat} {R : Nat → Nat → Prop}
    (hrel : mp.rel = .pick k) (hfree : (extent == .free) = false)
    (hdet : mp.detached = false) (hu : out.unread = false)
    (hout : PosCovers out 1 ps) {q₀ : Nat} (ha : anchor n k = some q₀)
    (hR : ∀ q, R 0 q ↔ q = q₀) :
    PosCovers (positions C mp out extent outExtent parts alone) n (posPull R ps) := by
  have hp : ∀ p ∈ ps, p = 0 := by
    intro p hp
    have hn := (hout.upper p hp).1
    omega
  have hall (q : Nat) : q ∈ posPull R ps ↔ 0 ∈ ps ∧ q = q₀ := by
    constructor
    · rintro ⟨p, h, hrel'⟩
      have hh := hp p h
      subst p
      exact ⟨h, (hR q).mp hrel'⟩
    · rintro ⟨h, rfl⟩
      exact ⟨0, h, (hR _).mpr rfl⟩
  have he (h : out.anyRead = true) : 0 ∈ ps := by
    obtain ⟨p, hmem⟩ := hout.nonempty h hu
    exact hp p hmem ▸ hmem
  have hnorm : norm [k] = [k] := by simp [norm, List.eraseDups_cons]
  have hwrite : positions C mp out extent outExtent parts alone =
      (⟨some (if out.anyRead then [k] else []), some [k], out.anyRead, [], []⟩ : Flat) := by
    have hi : ((.pick k : Rel) == .identity) = false := rfl
    have hc : ((.pick k : Rel) == .pfx) = false := rfl
    cases hflag : out.anyRead <;>
      simp [positions, hu, hdet, hrel, hfree, hflag, pure, exactly, hnorm, hi, hc]
  rw [hwrite]
  refine covers_position_record (fun q hq => ?_) (fun q _ i hi hai hflag => ?_) (fun h => ?_)
  · obtain ⟨_, rfl⟩ := (hall q).mp hq
    exact ⟨anchor_bound ha, k, List.mem_cons_self, ha⟩
  · have hh : i = k := by simpa using hi
    subst i
    exact (hall q).mpr ⟨he hflag, Option.some.inj (hai.symm.trans ha)⟩
  · exact ⟨q₀, (hall q₀).mpr ⟨he h, rfl⟩⟩

private theorem posCovers_fallback {out : Flat} {n nOut : Nat} {ps : Set Nat} {R : Nat → Nat → Prop}
    (ho : PosCovers out nOut ps) (hu : out.unread = false)
    (hR : ∀ p < nOut, ∃ q, R p q) (hb : ∀ p q, R p q → q < n) :
    PosCovers (if out.anyRead then SOME else TOP) n (posPull R ps) := by
  split
  · rename_i h
    exact posCovers_some (posPull_bounded hb) (posPull_nonempty (ho.nonempty h hu) fun p hp =>
      hR p ((ho.upper p hp).1))
  · exact posCovers_top (posPull_bounded hb)

/-- A gather or a block makes an unknown, but nonempty, read for each
    output position; no input position is individually certified. -/
theorem positions_gather_block (C : Cmp Id) (extent outExtent : Span) (parts : List Span) (alone : Bool)
    {mp : Map} {out : Flat} {n nOut : Nat} {ps : Set Nat} {R : Nat → Nat → Prop}
    (hrel : mp.rel = .gather ∨ mp.rel = .block) (hfree : (extent == .free) = false)
    (hdet : mp.detached = false) (hu : out.unread = false)
    (hout : PosCovers out nOut ps) (hR : ∀ p < nOut, ∃ q, R p q) (hb : ∀ p q, R p q → q < n) :
    PosCovers (positions C mp out extent outExtent parts alone) n (posPull R ps) := by
  have hwrite : positions C mp out extent outExtent parts alone = if out.anyRead then SOME else TOP := by
    rcases hrel with hrel | hrel
    · have hi : ((.gather : Rel) == .identity) = false := rfl
      have hp : ((.gather : Rel) == .pfx) = false := rfl
      simp [positions, hu, hdet, hrel, hfree, pure, hi, hp]
    · have hi : ((.block : Rel) == .identity) = false := rfl
      have hp : ((.block : Rel) == .pfx) = false := rfl
      simp [positions, hu, hdet, hrel, hfree, pure, hi, hp]
  rw [hwrite]
  exact posCovers_fallback hout hu hR hb

/-- For whole-input relations, any output position in the section witnesses
    every input position. The nonzero premise is needed only for the raw
    existential flag, before `proven` checks cofinite existence. -/
theorem positions_all_across_reduce (C : Cmp Id) (extent outExtent : Span) (parts : List Span)
    (alone : Bool) {mp : Map} {out : Flat} {n nOut : Nat} {ps : Set Nat} {R : Nat → Nat → Prop}
    (hrel : mp.rel = .all ∨ mp.rel = .across ∨ mp.rel = .reduce)
    (hdet : mp.detached = false) (hu : out.unread = false) (hn : 0 < n)
    (hout : PosCovers out nOut ps) (hR : ∀ p < nOut, ∀ q < n, R p q)
    (hb : ∀ p q, R p q → q < n) :
    PosCovers (positions C mp out extent outExtent parts alone) n (posPull R ps) := by
  have hp (ha : out.anyRead = true) : ∀ q, q ∈ posPull R ps ↔ q < n := by
    intro q
    refine ⟨posPull_bounded hb q, ?_⟩
    intro hq
    obtain ⟨p, hp⟩ := hout.nonempty ha hu
    exact ⟨p, hp, hR _ (hout.upper _ hp).1 _ hq⟩
  have hm (ha : out.anyRead = true) :
      PosCovers { ALL with missing := out.missing } n (posPull R ps) := by
    refine ⟨fun q hq => ⟨(hp ha q).mp hq, by simp [ALL]⟩,
      fun q hq => (hp ha q).mpr hq.1, fun _ _ => ⟨0, (hp ha 0).mpr hn⟩⟩
  have hs (ha : out.anyRead = true) : PosCovers SOME n (posPull R ps) :=
    posCovers_some (posPull_bounded hb) ⟨0, (hp ha 0).mpr hn⟩
  have ht := posCovers_top (ps := posPull R ps) (posPull_bounded hb)
  rcases hrel with hrel | hrel | hrel
  · by_cases ha : out.anyRead = true
    · cases h : out.must <;> simp [positions, hu, hdet, hrel, ha, h, pure]
      · exact hm ha
      · exact hs ha
    · simpa [positions, hu, hdet, hrel, Bool.eq_false_iff.mpr ha, pure] using ht
  · by_cases ha : out.anyRead = true
    · simpa [positions, hu, hdet, hrel, ha, pure] using hm ha
    · simpa [positions, hu, hdet, hrel, Bool.eq_false_iff.mpr ha, pure] using ht
  · by_cases ha : out.anyRead = true
    · simpa [positions, hu, hdet, hrel, ha, pure] using hm ha
    · simpa [positions, hu, hdet, hrel, Bool.eq_false_iff.mpr ha, pure] using ht

/-- If every input position is reached, reading every output position
    suffices for the whole-input positional lower bound. -/
theorem positions_onto (C : Cmp Id) (extent outExtent : Span) (parts : List Span) (alone : Bool)
    {mp : Map} {out : Flat} {n nOut : Nat} {ps : Set Nat} {R : Nat → Nat → Prop}
    (hrel : mp.rel = .permute ∨ mp.rel = .regroup ∨ mp.rel = .window true)
    (hfree : (extent == .free) = false) (hdet : mp.detached = false) (hu : out.unread = false)
    (hm : out.must = none) (hmissing : out.missing = []) (hn : 0 < n)
    (hout : PosCovers out nOut ps) (hR : Onto n nOut R) (hb : ∀ p q, R p q → q < n) :
    PosCovers (positions C mp out extent outExtent parts alone) n (posPull R ps) := by
  have hw : positions C mp out extent outExtent parts alone = ALL := by
    rcases hrel with hrel | hrel | hrel
    · have h₁ : ((.permute : Rel) == .identity) = false := rfl
      have h₂ : ((.permute : Rel) == .pfx) = false := rfl
      simp [positions, hrel, h₁, h₂, hu, hfree, hdet, hm, hmissing, pure]
    · have h₁ : ((.regroup : Rel) == .identity) = false := rfl
      have h₂ : ((.regroup : Rel) == .pfx) = false := rfl
      simp [positions, hrel, h₁, h₂, hu, hfree, hdet, hm, hmissing, pure]
    · have h₁ : ((.window true : Rel) == .identity) = false := rfl
      have h₂ : ((.window true : Rel) == .pfx) = false := rfl
      simp [positions, hrel, h₁, h₂, hu, hfree, hdet, hm, hmissing, pure]
  rw [hw]
  refine posCovers_all (fun q => ⟨posPull_bounded hb q, ?_⟩) hn
  intro hq
  obtain ⟨p, hp, hpq⟩ := hR q hq
  refine ⟨p, hout.lower _ ⟨hp, ?_⟩, hpq⟩
  simp [hm, hmissing]

/-- For cofinite reads, `proven` turns the conditional existence flag into
    a genuine read witness. Listed reads keep their existing witness law. -/
theorem proven_positions (C : Cmp Id) (least : Option CExpr) {r : Flat} {n : Nat} {ps : Set Nat}
    (hCmp : ∀ c, C.atLeast (least.getD (.const 1)) c = true → c ≤ (n : Int))
    (hu : ∀ q ∈ ps, r.Possible n q) (hl : ∀ q, r.Certain n q → q ∈ ps)
    (he : r.must.isSome → r.anyRead = true → r.unread = false → ps.Nonempty) :
    PosCovers (proven C r least) n ps := by
  cases hm : r.must with
  | none =>
    have hp : ∀ q, (proven C r least).Possible n q ↔ r.Possible n q := by
      intro q
      cases ha : r.anyRead <;> simp only [proven, hm, ha, bind, pure]
      split <;> rfl
    have hc : ∀ q, (proven C r least).Certain n q ↔ r.Certain n q := by
      intro q
      cases ha : r.anyRead <;> simp only [proven, hm, ha, bind, pure]
      split <;> simp [Flat.Certain, hm]
    refine ⟨fun q hq => (hp q).mpr (hu q hq), fun q hq => hl q ((hc q).mp hq), ?_⟩
    intro ha _
    obtain ⟨q, hq⟩ := proven_has_certain C least hCmp hm ha
    exact ⟨q, hl q ((hc q).mp hq)⟩
  | some ks =>
    simp only [proven, hm, pure]
    exact ⟨hu, hl, he (by simp [hm])⟩

private theorem pullSet_empty {D : Dep} : pullSet D ∅ = ∅ := by
  ext e
  simp [pullSet]

private theorem flat_void_empty {r : Flat} {dims : List String} {n : Nat}
    {E : Set Entry} (hr : r.Upper dims n E) (hv : r.void = true) : E = ∅ := by
  apply Set.eq_empty_iff_forall_notMem.mpr
  intro e he
  obtain ⟨hp, hb⟩ := hr e he
  simp only [Flat.void, Flat.unread, Bool.or_eq_true, List.any_eq_true] at hv
  rcases hv with (hm | ⟨dp, hd, hempty⟩) | ⟨dp, hd, hnone⟩
  · have hm' : r.may = some [] := beq_iff_eq.mp hm
    obtain ⟨k, hk, _⟩ := hp.2 [] hm'
    simp at hk
  · obtain ⟨p, hp, _⟩ := (hb.2 dp hd).1
    rw [List.isEmpty_iff.mp hempty] at hp
    simp at hp
  · obtain ⟨hh, hlo, hhi⟩ := hb.2 dp hd
    obtain ⟨⟨a, b⟩, hab, ha, hb⟩ := hh
    have hc := List.all_eq_true.mp hnone (a, b) hab
    have : a < b ∧ a < 1 ∧ 0 < b :=
      ⟨lt_of_le_of_lt ha hb, lt_of_le_of_lt ha hhi, lt_of_le_of_lt hlo hb⟩
    simp [this.1, this.2.1, this.2.2] at hc

/-- The guarded void branch is sound for every input, regardless of its map. -/
theorem pullFlat_void {C : Cmp Id} {ins : List Input} {outSpan : Span} {yDims : List String}
    {out : Flat} {E : Set Entry} {nOut : Nat} (hE : out.Upper yDims nOut E)
    (hn : out.repeats = false) (hv : out.void = true) {j : Nat} (hj : j < ins.length)
    {dims : List String} {n : Nat} {D : Dep} :
    (Reads.ofFlat ((pullFlat C ins outSpan yDims out).getD j NONE)).Covers dims n (pullSet D E) := by
  have he := flat_void_empty hE hv
  rw [he, pullSet_empty]
  have hp : Id.run (pullFlat C ins outSpan yDims out) = ins.map fun _ => NONE := by
    simp only [pullFlat, hn, Bool.false_eq_true, ite_false, hv, ite_true, pure, Id.run]
  change (Reads.ofFlat ((Id.run (pullFlat C ins outSpan yDims out)).getD j NONE)).Covers dims n ∅
  rw [hp, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hj]
  exact covers_none_pull

private theorem span_cmp {ev : Bool} {fl : Floors} {sh : Shape} {s : Span} {n : Nat}
    (hF : AtLeast fl sh.ρ) (hs : sh.Has s n) (hp : s.Plain) {c : Int}
    (hc : (floorCmp ev fl).atLeast s.bound c = true) : c ≤ (n : Int) := by
  have h := floorCmp_atLeast hc hF
  cases s with
  | free =>
    have h' : c ≤ 0 := by
      simpa [Span.bound, lower, bound, CExpr.inClass, CExpr.valueWith] using h
    omega
  | none =>
    have h' : c ≤ 0 := by
      simpa [Span.bound, lower, bound, CExpr.inClass, CExpr.valueWith] using h
    omega
  | expr e =>
    exact h.trans (lower_le_extent hp hs)

private theorem span_exact {sh : Shape} {s : Span} {n : Nat} {v : Int}
    (hs : sh.Has s n) (hv : s.exact = some v) : v = (n : Int) := by
  cases s with
  | free => simp [Span.exact] at hv
  | none => simp [Span.exact] at hv
  | expr e =>
    have hn : (n : Int) = sh.E e := hs
    cases hf : e.free
    · have hval : e.eval sh.ρ = some v := by
        cases e <;> simpa only [CExpr.eval, Span.exact, hf, Bool.not_false, ite_true,
          Bool.false_eq_true, ite_false] using hv
      exact (sh.agrees _ _ hval).symm.trans hn.symm
    · simp [Span.exact, hf] at hv

/-- The conservative repeated-key branch records only the entry domain. -/
theorem pullFlat_repeats {C : Cmp Id} {ins : List Input} {outSpan : Span} {yDims : List String}
    {out : Flat} (hr : out.repeats = true) {j : Nat} (hj : j < ins.length)
    {dims : List String} {n : Nat} {E : Set Entry}
    (hE : ∀ e ∈ E, e.1 < n ∧ ∀ d ∈ dims, 0 ≤ e.2 d ∧ e.2 d < 1) :
    (Reads.ofFlat ((pullFlat C ins outSpan yDims out).getD j NONE)).Covers dims n E := by
  have hp : Id.run (pullFlat C ins outSpan yDims out) = ins.map fun _ => TOP := by
    simp only [pullFlat, hr, ite_true, pure, Id.run]
  change (Reads.ofFlat ((Id.run (pullFlat C ins outSpan yDims out)).getD j NONE)).Covers dims n E
  rw [hp, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hj]
  change TOP.Covers dims n E
  refine ⟨?_, ?_, ?_⟩
  · intro e he
    obtain ⟨hn, hd⟩ := hE e he
    exact ⟨⟨hn, by simp [TOP]⟩, ⟨hd, by simp [TOP]⟩⟩
  · simp [TOP, Flat.Certain]
  · simp [TOP]

/-- For each point of the output box, the positions read there have precisely
    the upper and lower guarantees of the output flat. -/
theorem flat_section_positions {out : Flat} {dims : List String} {n : Nat}
    {E : Set Entry} (h : out.Covers dims n E) {y : String → Rat}
    (hy : out.InBox dims y) : PosCovers out n {p | ReadAt dims E p y} := by
  refine ⟨?_, fun p hp => h.2.1 p hp y hy, fun ha hu => h.2.2 ha hu y hy⟩
  rintro p ⟨z, _, hz⟩
  exact (h.1 (p, z) hz).1

private theorem agrees_feat {mp : Map} {xDims yDims : List String} {p : Nat}
    {x x' y : String → Rat} (h : mp.Feat xDims yDims p x y)
    (hx : ∀ d ∈ yDims, x' d = x d) : mp.Feat xDims yDims p x' y := by
  have count_mem {d : String} (hc : yDims.count d = 1) : d ∈ yDims := by
    apply List.count_pos_iff.mp
    omega
  constructor
  · intro f hf
    have hcounts : xDims.count f.inDim = 1 ∧ yDims.count f.outDim = 1 := by
      simpa only [Bool.and_eq_true, beq_iff_eq] using (List.mem_filter.mp hf).2
    have hm := hcounts.2
    have hh := hx _ (count_mem hm)
    simpa only [Feature.Links, hh] using h.1 f hf
  · intro d hd
    exact (h.2 d hd).trans (hx _ (count_mem hd.2.2.1)).symm

/-- Turn a related position in a fixed output section into an actual
    input read, using the lower half of the operation's `Allowed` law. -/
theorem readAt_pull_of_section {mp : Map} {xDims yDims : List String} {D : Dep}
    {R : Nat → Nat → Prop} {E : Set Entry} {x y : String → Rat} {p q : Nat}
    (hD : ∀ p x q, R p q → mp.lag ≤ q → ∀ y, (∀ d ∈ xDims, 0 ≤ y d ∧ y d < 1) →
      mp.Feat xDims yDims p x y → ∃ z, (∀ d ∈ xDims, z d = y d) ∧ D (p, x) (q, z))
    (hR : R p q) (hlag : mp.lag ≤ q) (hx : ReadAt yDims E p x)
    (hy : ∀ d ∈ xDims, 0 ≤ y d ∧ y d < 1) (hf : mp.Feat xDims yDims p x y) :
    ReadAt xDims (pullSet D E) q y := by
  obtain ⟨xo, he, ho⟩ := hx
  obtain ⟨z, hz, hd⟩ := hD p xo q hR hlag y hy (agrees_feat hf he)
  exact ⟨z, hz, (p, xo), ho, hd⟩

/-- The eventual pass proposes floors; once coverage is known for the
    rerun at those floors, the recorded list entry has that same coverage. -/
theorem pullEventually_sound_of_rerun {ins : List Input} {outSpan : Span} {yDims : List String}
    {out : Reads} (j : Nat) (hj : j < ins.length) {dims : List String} {n : Nat} {E : Set Entry}
    (h : let fl := floorsOf (pullEventually ins outSpan yDims out).2
      ((pullAt true fl ins outSpan yDims out)[j]'(by rw [pullAt_length]; exact hj)).Covers dims n E) :
    ∃ r, (pullEventually ins outSpan yDims out).1[j]? = some r ∧ r.Covers dims n E := by
  let fl := floorsOf (pullEventually ins outSpan yDims out).2
  have hj' : j < (pullAt true fl ins outSpan yDims out).length := by rwa [pullAt_length]
  refine ⟨(pullAt true fl ins outSpan yDims out)[j]'hj', ?_, h⟩
  exact List.getElem?_eq_getElem hj'

private def moveSlice (k : Nat) (ks : List Int) : List Int :=
  norm (ks.map fun a => if 0 ≤ a then a + k else a)

private def sliceShiftRel (k : Nat) (p q : Nat) : Prop := q = p + k

private theorem toMoved {n k p : Nat} {ks : List Int} (hn : k ≤ n)
    (h : ∃ a ∈ ks, anchor (n - k) a = some p) :
    ∃ b ∈ moveSlice k ks, anchor n b = some (p + k) := by
  obtain ⟨a, ha, hp⟩ := h
  exact ⟨_, norm_mem.mpr (List.mem_map.mpr ⟨a, ha, rfl⟩), (slice_shift_anchor hn).mp hp⟩

private theorem moved_possible {out r : Flat} {n k p : Nat}
    (hp : out.Possible (n - k) p) (hm : r.may = out.may.map (moveSlice k)) :
    r.Possible n (p + k) := by
  have hn := hp.1
  refine ⟨by omega, ?_⟩
  intro ks hk
  cases ho : out.may with
  | none => simp [hm, ho] at hk
  | some js =>
    have he : moveSlice k js = ks := by simpa [hm, ho] using hk
    exact he ▸ toMoved (by omega) (hp.2 js ho)

private theorem fromMoved {n k q : Nat} {js : List Int} {H : Int → Prop}
    (h : ∃ b ∈ moveSlice k js, anchor n b = some q)
    (hkeep : ∀ a ∈ js, H a)
    (hs : ∀ a, H a → a < 0 → (k : Int) - a ≤ n) :
    ∃ p a, q = p + k ∧ a ∈ js ∧ anchor (n - k) a = some p := by
  obtain ⟨b, hb, hq⟩ := h
  obtain ⟨a, ha, rfl⟩ := List.mem_map.mp (norm_mem.mp hb)
  have hn : q < n := anchor_bound hq
  have hk : k ≤ q := by
    by_cases h0 : 0 ≤ a
    · have hpos : 0 ≤ a + (k : Int) := by omega
      have hh := (anchor_pos hpos).mp (by simpa only [h0, ite_true] using hq)
      omega
    · have hh := (anchor_neg (by omega : a < 0)).mp (by simpa only [h0, ite_false] using hq)
      have := hs a (hkeep _ ha) (by omega)
      omega
  have he : q = q - k + k := by omega
  exact ⟨q - k, a, he, ha, (slice_shift_anchor (by omega)).mpr (he ▸ hq)⟩

private theorem shift_nonempty {out : Flat} {ps : Set Nat} {n k : Nat}
    (h : PosCovers out (n - k) ps) (hu : out.unread = false) (ha : out.anyRead = true) :
    (posPull (sliceShiftRel k) ps).Nonempty := by
  obtain ⟨p, hp⟩ := h.nonempty ha hu
  exact ⟨p + k, p, hp, rfl⟩

private theorem slice_listed_positions (C : Cmp Id) (extent : Span)
    {out : Flat} {must : List Int} {n k : Nat} {ps : Set Nat}
    (hm : out.must = some must) (hout : PosCovers out (n - k) ps) (hu : out.unread = false)
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int)) :
    let kept := must.filter (fun a => if 0 ≤ a then true else C.atLeast extent.bound ((k : Int) - a))
    PosCovers ⟨some (moveSlice k kept), out.may.map (moveSlice k), out.anyRead, out.features, []⟩
      n (posPull (sliceShiftRel k) ps) := by
  dsimp only
  constructor
  · rintro q ⟨p, hp, rfl⟩
    exact moved_possible (hout.upper _ hp) rfl
  · intro q hq
    have hh := fromMoved hq.2 (fun _ ha => (List.mem_filter.mp ha).2)
      (fun a ha hneg => hCmp _ (by simpa only [not_le.mpr hneg, ite_false] using ha))
    obtain ⟨p, a, rfl, ha, hp⟩ := hh
    refine ⟨p, hout.lower _ ⟨anchor_bound hp, ?_⟩, rfl⟩
    simpa only [hm] using (show ∃ a ∈ must, anchor (n - k) a = some p from
      ⟨a, (List.mem_filter.mp ha).1, hp⟩)
  · exact fun ha _ => shift_nonempty hout hu ha

private def shiftedMissing (out : Flat) (k : Nat) : List Nat :=
  out.missing.map (· + k)

private theorem slice_whole_shifted_positions
    {out : Flat} {n k : Nat} {ps : Set Nat} (hm : out.must = none)
    (hout : PosCovers out (n - k) ps) (hu : out.unread = false) :
    PosCovers { out with may := out.may.map (moveSlice k), missing := normNat (List.range k ++ shiftedMissing out k) } n
      (posPull (sliceShiftRel k) ps) := by
  constructor
  · rintro q ⟨p, hp, rfl⟩
    exact moved_possible (hout.upper _ hp) rfl
  · intro q hq
    have hmiss : q ∉ normNat (List.range k ++ shiftedMissing out k) := by
      simpa only [hm] using hq.2
    have hk : k ≤ q := by
      by_contra! h
      exact hmiss (normNat_mem.mpr (List.mem_append_left _ (List.mem_range.mpr h)))
    have he : q - k + k = q := by omega
    refine ⟨q - k, hout.lower _ ⟨by have := hq.1; omega, ?_⟩, he.symm⟩
    rw [hm]
    intro h
    exact hmiss (normNat_mem.mpr (List.mem_append_right _ (List.mem_map.mpr ⟨q - k, h, he⟩)))
  · exact fun ha _ => shift_nonempty hout hu ha

private def keptSlice (n k : Nat) : List Int :=
  (List.range (n - k)).map (fun p : Nat => (p : Int) + k)

private theorem slice_whole_exact_positions
    {out : Flat} {n k : Nat} {ps : Set Nat} (hm : out.must = none)
    (hout : PosCovers out (n - k) ps) (hu : out.unread = false) :
    let kept := keptSlice n k
    let cert := kept.filter fun q => !(shiftedMissing out k).contains q.toNat
    PosCovers ⟨some cert, some kept, out.anyRead && !cert.isEmpty, out.features, []⟩
      n (posPull (sliceShiftRel k) ps) := by
  dsimp only
  constructor
  · rintro q ⟨p, hp, rfl⟩
    have hn := (hout.upper _ hp).1
    have hq : p + k < n := by omega
    refine ⟨hq, ?_⟩
    intro js he
    have he : keptSlice n k = js := Option.some.inj he
    subst js
    exact ⟨(p : Int) + k, List.mem_map.mpr ⟨p, List.mem_range.mpr hn, rfl⟩,
      (anchor_pos (by omega)).mpr ⟨hq, by omega⟩⟩
  · intro q hq
    obtain ⟨a, ha, haq⟩ := hq.2
    obtain ⟨hmem, hnot⟩ := List.mem_filter.mp ha
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hmem
    have hpa : (p : Int) + k = q := ((anchor_pos (by omega)).mp haq).2
    have hq' : q = p + k := by omega
    refine ⟨p, hout.lower _ ⟨List.mem_range.mp hp, ?_⟩, hq'⟩
    rw [hm]
    intro hm'
    have hnat : ((p : Int) + k).toNat = p + k := by omega
    have hmiss : p + k ∈ shiftedMissing out k := List.mem_map.mpr ⟨p, hm', rfl⟩
    simp [hnat, hmiss] at hnot
  · intro h _
    change (out.anyRead && !((keptSlice n k).filter (fun q => !(shiftedMissing out k).contains q.toNat)).isEmpty) = true at h
    rw [Bool.and_eq_true] at h
    exact shift_nonempty hout hu h.1
/-- For a short positive-start suffix slice, each output position (p)
    reads exactly (p+k). -/
theorem sliced_from_positions (C : Cmp Id) (extent : Span) {k n : Nat} {step : Bound}
    (hk : 0 < k) (hmax : (k : Int) ≤ maxListed) (hstep : step = .none ∨ step = .lit 1)
    {out : Flat} {ps : Set Nat} (hout : PosCovers out (n - k) ps) (hu : out.unread = false)
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int))
    (hEx : ∀ v, extent.exact = some v → v = (n : Int)) :
    PosCovers (sliced C (.lit (k : Int)) .none step out extent) n (posPull (sliceShiftRel k) ps) := by
  let moved := moveSlice k
  let shifted := shiftedMissing out k
  let cofin := {out with may := out.may.map moved, missing := normNat (List.range k ++ shifted) }
  let fast :=
    match out.must with
    | some must =>
      let kept := must.filter (fun a => if 0 ≤ a then true else C.atLeast extent.bound ((k : Int) - a))
      (⟨some (moved kept), out.may.map moved, out.anyRead, out.features, []⟩ : Flat)
    | none =>
      match extent.exact with
      | some ex =>
        if ex ≤ (k : Int) then NONE else
        if ex ≤ maxListed then
          let kept := (List.range (ex - k).toNat).map (fun p : Nat => (p : Int) + k)
          let cert := kept.filter (fun (q : Int) => !shifted.contains q.toNat)
          ⟨some cert, some kept, out.anyRead && !cert.isEmpty, out.features, []⟩
        else cofin
      | none => cofin
  have hw : sliced C (.lit (k : Int)) .none step out extent = fast := by
    have h₀ : (Bound.lit (k : Int) == .lit 0) = false := by
      cases k
      · omega
      · rfl
    have hp : (0 : Int) < (k : Int) := by omega
    have hb : (Bound.lit (k : Int) == .none) = false := rfl
    have hc : (Bound.none == .none) = true := rfl
    rcases hstep with rfl | rfl <;>
      simp only [sliced, h₀, hp, hmax, hb, hc, fast, cofin, moved, shifted, moveSlice, shiftedMissing,
        bind, pure, id_filterM_eq_filter, Bool.or_self, Bool.false_and, Bool.true_and,
        Bool.false_eq_true, decide_true, ite_false, ite_true, Int.toNat_natCast]
    all_goals rfl
  rw [hw]
  dsimp only [fast]
  cases hm : out.must with
  | some must => exact slice_listed_positions C extent hm hout hu hCmp
  | none =>
    cases he : extent.exact with
    | none => exact slice_whole_shifted_positions hm hout hu
    | some ex =>
      have hn := hEx ex he
      simp only [hn]
      split
      · rename_i h
        have hzero : n - k = 0 := by omega
        have hp : posPull (sliceShiftRel k) ps = ∅ := by
          apply Set.eq_empty_iff_forall_notMem.mpr
          rintro q ⟨p, hp, _⟩
          have hp' := (hout.upper _ hp).1
          omega
        rw [hp]
        exact posCovers_none _
      · split
        · have hs : ((n : Int) - (k : Int)).toNat = n - k := by omega
          rw [hs]
          exact slice_whole_exact_positions hm hout hu
        · exact slice_whole_shifted_positions hm hout hu

private def projectPlace (f : Feature) (ps : Parts) : Parts :=
  ps.filterMap fun (a, b) =>
    if min b f.hi > max a f.lo then
      some ((max a f.lo - f.lo) / (f.hi - f.lo), (min b f.hi - f.lo) / (f.hi - f.lo))
    else none

private theorem place_parts_iff {f : Feature} {ps : Parts} {y : Rat}
    (hΔ : f.lo < f.hi) (hy0 : 0 ≤ y) (hy1 : y < 1) :
    inParts (projectPlace f ps) y ↔ inParts ps (f.lo + y * (f.hi - f.lo)) := by
  have hd : 0 < f.hi - f.lo := sub_pos.mpr hΔ
  have hbase : f.lo ≤ f.lo + y * (f.hi - f.lo) := by
    linarith [mul_nonneg hy0 hd.le]
  have hstop : f.lo + y * (f.hi - f.lo) < f.hi := by
    have := mul_lt_mul_of_pos_right hy1 hd
    linarith
  constructor
  · rintro ⟨p, hp, h0, h1⟩
    obtain ⟨⟨a, b⟩, hab, h⟩ := List.mem_filterMap.mp hp
    change (if min b f.hi > max a f.lo then some _ else none) = some p at h
    split at h
    · cases h
      have hl := (div_le_iff₀ hd).mp h0
      have hu := (lt_div_iff₀ hd).mp h1
      refine ⟨(a, b), hab, ?_, ?_⟩
      · linarith [le_max_left a f.lo]
      · linarith [min_le_left b f.hi]
    · contradiction
  · rintro ⟨⟨a, b⟩, hab, h0, h1⟩
    change a ≤ _ at h0
    change _ < b at h1
    have hlo := max_le h0 hbase
    have hhi := lt_min h1 hstop
    have hlt := hlo.trans_lt hhi
    refine ⟨((max a f.lo - f.lo) / (f.hi - f.lo), (min b f.hi - f.lo) / (f.hi - f.lo)),
      List.mem_filterMap.mpr ⟨(a, b), hab, by simp only [hlt, ite_true]⟩, ?_, ?_⟩
    · exact (div_le_iff₀ hd).mpr (by linarith)
    · exact (lt_div_iff₀ hd).mpr (by linarith)

private def projectTake (f : Feature) (ps : Parts) : Parts :=
  ps.map fun (a, b) => (f.lo + a * (f.hi - f.lo), f.lo + b * (f.hi - f.lo))

private theorem take_parts_iff {f : Feature} {ps : Parts} {y : Rat} (hΔ : f.lo < f.hi) :
    inParts (projectTake f ps) y ↔ ∃ x, inParts ps x ∧ y = f.lo + x * (f.hi - f.lo) := by
  have hd : 0 < f.hi - f.lo := sub_pos.mpr hΔ
  constructor
  · rintro ⟨p, hp, h0, h1⟩
    obtain ⟨⟨a, b⟩, hab, rfl⟩ := List.mem_map.mp hp
    refine ⟨(y - f.lo) / (f.hi - f.lo), ⟨(a, b), hab, ?_, ?_⟩, ?_⟩
    · exact (le_div_iff₀ hd).mpr (by dsimp at h0 ⊢; linarith)
    · exact (div_lt_iff₀ hd).mpr (by dsimp at h1 ⊢; linarith)
    · rw [div_mul_cancel₀ _ (ne_of_gt hd)]
      ring
  · rintro ⟨x, ⟨⟨a, b⟩, hab, h0, h1⟩, rfl⟩
    refine ⟨_, List.mem_map.mpr ⟨(a, b), hab, rfl⟩, ?_, ?_⟩
    · dsimp
      linarith [mul_le_mul_of_nonneg_right h0 hd.le]
    · dsimp
      linarith [mul_lt_mul_of_pos_right h1 hd]

private theorem prefix_parts_iff {ps : Parts} {y : Rat} (hy : 0 ≤ y)
    (hne : ∀ p ∈ ps, p.1 < p.2) :
    inParts (ps.map (fun (_, b) => (0, b))) y ↔ ∃ x, inParts ps x ∧ y ≤ x := by
  constructor
  · rintro ⟨p, hp, _, h1⟩
    obtain ⟨⟨a, b⟩, hab, rfl⟩ := List.mem_map.mp hp
    exact ⟨max a y, ⟨(a, b), hab, le_max_left _ _, max_lt (hne _ hab) h1⟩, le_max_right _ _⟩
  · rintro ⟨x, ⟨⟨a, b⟩, hab, _, hxb⟩, hxy⟩
    exact ⟨(0, b), List.mem_map.mpr ⟨(a, b), hab, rfl⟩, hy, hxy.trans_lt hxb⟩

private theorem partner_parts_iff {a b y : Rat} :
    inParts (partner (a, b)) y ↔ ∃ x, a ≤ x ∧ x < b ∧ y = partnerPt x := by
  constructor
  · rintro ⟨p, hp, hlo, hhi⟩
    obtain ⟨⟨l, u⟩, hlu, he⟩ := List.mem_filterMap.mp hp
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hlu
    rcases hlu with h | h <;> cases h
    · change (if min b (1/2) > a then some (if min b (1/2) ≤ 1/2 then _ else _) else none) = some p at he
      simp only [min_le_right, ite_true] at he
      split at he
      · cases he
        dsimp at hlo hhi
        have hmin := min_le_right b (1/2)
        have hminb := min_le_left b (1/2)
        have hh : y - 1/2 < 1/2 := by linarith
        refine ⟨y - 1/2, by linarith, by linarith, ?_⟩
        rw [partnerPt, ite_eq_left hh]
        ring
      · contradiction
    · change (if b > max a (1/2) then some (if b ≤ 1/2 then _ else _) else none) = some p at he
      split at he
      · rename_i h
        have hm := le_max_right a (1/2)
        have hb : ¬ b ≤ 1/2 := by linarith
        simp only [hb, ite_false] at he
        cases he
        dsimp at hlo hhi
        have hh : ¬ y + 1/2 < 1/2 := by linarith
        have hma := le_max_left a (1/2)
        refine ⟨y + 1/2, by linarith, by linarith, ?_⟩
        rw [partnerPt, ite_eq_right hh]
        ring
      · contradiction
  · rintro ⟨x, hx, hxb, rfl⟩
    by_cases h : x < 1/2
    · have hlt : a < min b (1/2) := hx.trans_lt (lt_min hxb h)
      refine ⟨(a + 1/2, min b (1/2) + 1/2), List.mem_filterMap.mpr ⟨(a, min b (1/2)), ?_, ?_⟩, ?_, ?_⟩
      · exact List.mem_cons_self
      · simp only [hlt, min_le_right, ite_true]
      · rw [partnerPt, ite_eq_left h]; linarith
      · rw [partnerPt, ite_eq_left h]; linarith [lt_min hxb h]
    · have hle : max a (1/2) ≤ x := max_le hx (le_of_not_gt h)
      have hlt := hle.trans_lt hxb
      have hn : ¬ b ≤ 1/2 := by linarith
      refine ⟨(max a (1/2) - 1/2, b - 1/2), List.mem_filterMap.mpr ⟨(max a (1/2), b), ?_, ?_⟩, ?_, ?_⟩
      · exact List.mem_cons_of_mem _ List.mem_cons_self
      · simp only [hlt, hn, ite_true, ite_false]
      · simpa only [partnerPt, h, ite_true, ite_false] using sub_le_sub_right hle (1/2)
      · simpa only [partnerPt, h, ite_true, ite_false] using sub_lt_sub_right hxb (1/2)

-- Both the join proof and the transfer proof use exactly the same interval
-- normalization and dictionary lookup laws.
open private inParts_merged lookup_featDict_mem lookup_featDict_of_mem from TensorEngine.Proofs.Core.ReadsJoin

private theorem clip_parts_iff {ps : Parts} {v : Rat} :
    inParts (merged (ps.map fun (a, b) => (max a 0, min b 1))) v ↔ inParts ps v ∧ 0 ≤ v ∧ v < 1 := by
  rw [inParts_merged]
  constructor
  · rintro ⟨p, hp, hlo, hhi⟩
    obtain ⟨⟨a, b⟩, hab, rfl⟩ := List.mem_map.mp hp
    exact ⟨⟨(a, b), hab, (max_le_iff.mp hlo).1, (lt_min_iff.mp hhi).1⟩,
      (max_le_iff.mp hlo).2, (lt_min_iff.mp hhi).2⟩
  · rintro ⟨⟨⟨a, b⟩, hab, hlo, hhi⟩, h0, h1⟩
    exact ⟨_, List.mem_map.mpr ⟨(a, b), hab, rfl⟩, max_le hlo h0, lt_min hhi h1⟩

private theorem outParts_of_box {out : Flat} {dims : List String} {x : String → Rat}
    (hx : out.InBox dims x) {d : String} (hd : d ∈ dims) :
    inParts (outParts out d) (x d) := by
  rw [outParts, clip_parts_iff]
  cases h : (featDict out.features).lookup d with
  | none => exact ⟨⟨(0, 1), List.mem_cons_self, hx.1 d hd⟩, hx.1 d hd⟩
  | some ps => exact hx.2 (d, ps) (lookup_featDict_mem h)

private theorem box_of_outParts {out : Flat} {dims : List String} {x : String → Rat}
    (hn : (out.features.map (·.1)).Nodup)
    (hx : ∀ d, inParts (outParts out d) (x d)) : out.InBox dims x := by
  refine ⟨fun d _ => (clip_parts_iff.mp (hx d)).2, ?_⟩
  rintro ⟨d, ps⟩ hp
  have hh := clip_parts_iff.mp (hx d)
  simpa only [lookup_featDict_of_mem hn hp, Option.getD_some] using hh

private theorem outParts_exists {out : Flat} (hv : out.void = false) (d : String) :
    ∃ v, inParts (outParts out d) v := by
  cases h : (featDict out.features).lookup d with
  | none =>
    refine ⟨0, ?_⟩
    rw [outParts, clip_parts_iff, h, Option.getD_none]
    exact ⟨⟨(0, 1), List.mem_cons_self, le_rfl, by norm_num⟩, le_rfl, by norm_num⟩
  | some ps =>
    have hmem := lookup_featDict_mem h
    have hh : ¬ ps.all (fun (lo, hi) => !(lo < hi && lo < 1 && 0 < hi)) = true := by
      intro hall
      have hh : out.void = true := by
        unfold Flat.void
        rw [Bool.or_eq_true]
        exact Or.inr (List.any_eq_true.mpr ⟨(d, ps), hmem, hall⟩)
      simp [hv] at hh
    by_contra! hbad
    apply hh
    apply List.all_eq_true.mpr
    rintro ⟨lo, hi⟩ hp
    by_contra! hb
    have hh : (lo < hi ∧ lo < 1) ∧ 0 < hi := by
      have hh' : (decide (lo < hi) && decide (lo < 1) && decide (0 < hi)) = true := by
        cases hh : (decide (lo < hi) && decide (lo < 1) && decide (0 < hi)) <;> simp_all
      simpa only [Bool.and_eq_true, decide_eq_true_eq] using hh'
    have h0 : max lo 0 < hi := max_lt hh.1.1 hh.2
    have h1 : max lo 0 < 1 := max_lt hh.1.2 (by norm_num)
    exact hbad (max lo 0) (clip_parts_iff.mpr ⟨⟨(lo, hi), by simpa only [h, Option.getD_some] using hp,
      le_max_left _ _, h0⟩, le_max_right _ _, h1⟩)

private def mapsFeature (f : Feature) (rotated : Bool) (x y : Rat) : Prop :=
  if f.kind = "place" then x = f.lo + y * (f.hi - f.lo)
  else if f.kind = "prefix" then y ≤ x
  else if f.kind = "rotate" then y = x ∨ (rotated = true ∧ y = partnerPt x)
  else y = f.lo + x * (f.hi - f.lo)

private def projectedParts (f : Feature) (rotated : Bool) (ps : Parts) : Parts :=
  match f.kind with
  | "place" => merged (projectPlace f ps)
  | "prefix" => merged (ps.map fun (_, b) => (0, b))
  | "rotate" => merged (ps ++ if rotated then ps.flatMap partner else [])
  | _ => merged (projectTake f ps)

private theorem rotate_parts_iff {ps : Parts} {y : Rat} {rotated : Bool} :
    inParts (ps ++ if rotated then ps.flatMap partner else []) y ↔
      ∃ x, inParts ps x ∧ (y = x ∨ (rotated = true ∧ y = partnerPt x)) := by
  constructor
  · rintro ⟨p, hp, hl, hu⟩
    rcases List.mem_append.mp hp with hp | hp
    · exact ⟨y, ⟨p, hp, hl, hu⟩, Or.inl rfl⟩
    · cases hr : rotated
      · simp [hr] at hp
      · obtain ⟨⟨a, b⟩, hab, hpart⟩ := List.mem_flatMap.mp (by simpa only [hr, ite_true] using hp)
        obtain ⟨x, h0, h1, he⟩ := partner_parts_iff.mp ⟨p, hpart, hl, hu⟩
        exact ⟨x, ⟨(a, b), hab, h0, h1⟩, Or.inr ⟨rfl, he⟩⟩
  · rintro ⟨x, ⟨⟨a, b⟩, hab, hl, hu⟩, h⟩
    rcases h with rfl | ⟨hr, he⟩
    · exact ⟨(a, b), List.mem_append_left _ hab, hl, hu⟩
    · obtain ⟨p, hp, h0, h1⟩ := partner_parts_iff.mpr ⟨x, hl, hu, he⟩
      exact ⟨p, List.mem_append_right _ (by simp only [hr, ite_true]; exact List.mem_flatMap.mpr ⟨(a,b), hab, hp⟩), h0, h1⟩

private theorem projectedParts_iff {f : Feature} {ps : Parts} {v : Rat} {rotated : Bool}
    (hΔ : f.lo < f.hi) (hv0 : 0 ≤ v) (hv1 : v < 1)
    (hp : ∀ p ∈ ps, p.1 < p.2) :
    inParts (projectedParts f rotated ps) v ↔ ∃ x, inParts ps x ∧ mapsFeature f rotated x v := by
  unfold projectedParts
  split
  · rename_i h
    simp only [inParts_merged, mapsFeature, h, ite_true]
    exact (place_parts_iff hΔ hv0 hv1).trans ⟨fun h => ⟨_, h, rfl⟩, by rintro ⟨_, hx, rfl⟩; exact hx⟩
  · rename_i h
    simpa [inParts_merged, mapsFeature, h] using prefix_parts_iff hv0 hp
  · rename_i h
    simpa [inParts_merged, mapsFeature, h] using (rotate_parts_iff (ps := ps) (y := v) (rotated := rotated))
  · rename_i h₁ h₂ h₃
    have hp₁ : f.kind ≠ "place" := h₁
    have hp₂ : f.kind ≠ "prefix" := h₂
    have hp₃ : f.kind ≠ "rotate" := h₃
    simpa only [inParts_merged, mapsFeature, hp₁, hp₂, hp₃, ite_false] using take_parts_iff (ps := ps) (y := v) hΔ
private theorem merged_positive {ps : Parts} :
    ∀ p ∈ merged ps, p.1 < p.2 := by
  let step (out : Parts) (p : Rat × Rat) : Parts :=
    match out with
    | (a, b) :: rest => if p.1 ≤ b then (a, max b p.2) :: rest
      else if p.2 > p.1 then p :: out else out
    | [] => if p.2 > p.1 then [p] else []
  have hstep (out : Parts) (p : Rat × Rat) (h : ∀ q ∈ out, q.1 < q.2) :
      ∀ q ∈ step out p, q.1 < q.2 := by
    intro q hq
    cases out with
    | nil =>
      simp only [step] at hq
      split at hq
      · have : q = p := by simpa using hq
        subst q
        assumption
      · simp at hq
    | cons hd tl =>
      obtain ⟨a, b⟩ := hd
      simp only [step] at hq
      split at hq
      · rcases List.mem_cons.mp hq with rfl | hq
        · exact (h (a, b) List.mem_cons_self).trans_le (le_max_left _ _)
        · exact h q (List.mem_cons_of_mem _ hq)
      · split at hq
        · rcases List.mem_cons.mp hq with rfl | hq
          · assumption
          · exact h q hq
        · exact h q hq
  have hfold (xs out : Parts) (ha : ∀ p ∈ out, p.1 < p.2) :
      ∀ p ∈ xs.foldl step out, p.1 < p.2 := by
    induction xs generalizing out with
    | nil => exact ha
    | cons a xs ih => exact ih _ (hstep out a ha)
  intro p hp
  change p ∈ ((ps.mergeSort (fun p q => p.1 < q.1 || (p.1 == q.1 && p.2 ≤ q.2))).foldl step []).reverse at hp
  exact hfold _ [] (by simp) _ (List.mem_reverse.mp hp)

private def rotatedMay (out : Flat) : Bool :=
  match out.may with | none => true | some ks => ks.any (· != 0)

private theorem rotatedMay_at {out : Flat} {n p : Nat} (h : out.Possible n p) (hp : p ≠ 0) :
    rotatedMay out = true := by
  cases hm : out.may with
  | none => simp [rotatedMay, hm]
  | some ks =>
    obtain ⟨k, hk, ha⟩ := h.2 ks hm
    have hne : k ≠ 0 := by
      intro he
      subst k
      have hh := (anchor_pos (by decide : (0 : Int) ≤ 0)).mp ha
      omega
    exact (by simpa only [rotatedMay, hm] using (List.any_eq_true.mpr ⟨k, hk, by simp [hne]⟩))

private theorem active_counts {mp : Map} {xd yd : List String} {f : Feature}
    (hf : f ∈ mp.active xd yd) :
    f ∈ mp.features ∧ xd.count f.inDim = 1 ∧ yd.count f.outDim = 1 := by
  simpa only [Map.active, List.mem_filter, Bool.and_eq_true, beq_iff_eq] using hf

private theorem dim_of_count {d : String} {ds : List String} (h : ds.count d = 1) : d ∈ ds :=
  List.count_pos_iff.mp (by omega)

private theorem mapsFeature_link {f : Feature} {p : Nat} {x y : String → Rat} {r : Bool}
    (h : f.Links p x y) (hr : p ≠ 0 → r = true) :
    mapsFeature f r (x f.outDim) (y f.inDim) := by
  by_cases h₁ : f.kind = "place"
  · simpa only [mapsFeature, Feature.Links, h₁, ite_true] using h
  by_cases h₂ : f.kind = "prefix"
  · simpa [mapsFeature, Feature.Links, h₁, h₂] using h
  by_cases h₃ : f.kind = "rotate"
  · have hh : y f.inDim = x f.outDim ∨ (p ≠ 0 ∧ y f.inDim = partnerPt (x f.outDim)) := by
      simpa [Feature.Links, h₁, h₂, h₃] using h
    simpa [mapsFeature, h₁, h₂, h₃] using hh.imp id (fun hh => ⟨hr hh.1, hh.2⟩)
  · simpa only [mapsFeature, Feature.Links, h₁, h₂, h₃, ite_false] using h

private theorem links_mapsFeature {f : Feature} {p : Nat} {x y : String → Rat} {r : Bool}
    (h : mapsFeature f r (x f.outDim) (y f.inDim)) (hp : f.kind = "rotate" → r = true → p ≠ 0) :
    f.Links p x y := by
  by_cases h₁ : f.kind = "place"
  · simpa only [mapsFeature, Feature.Links, h₁, ite_true] using h
  by_cases h₂ : f.kind = "prefix"
  · simpa [mapsFeature, Feature.Links, h₁, h₂] using h
  by_cases h₃ : f.kind = "rotate"
  · have hh : y f.inDim = x f.outDim ∨ (r = true ∧ y f.inDim = partnerPt (x f.outDim)) := by
      simpa [mapsFeature, h₁, h₂, h₃] using h
    simpa [Feature.Links, h₁, h₂, h₃] using hh.imp id (fun hh => ⟨hp h₃ hh.1, hh.2⟩)
  · simpa only [mapsFeature, Feature.Links, h₁, h₂, h₃, ite_false] using h

private def projectedFeature (out : Flat) (xd yd : List String) (f : Feature) :
    Option (String × Parts) :=
  if xd.count f.inDim != 1 || yd.count f.outDim != 1 then none
  else some (f.inDim, projectedParts f (rotatedMay out) (outParts out f.outDim))

private def isShared (mp : Map) (xd yd : List String) (d : String) : Bool :=
  mp.passes && xd.count d == 1 && yd.count d == 1 && !(mp.features.map (·.inDim)).contains d

private theorem isShared_spec {mp : Map} {xd yd : List String} {d : String} :
    isShared mp xd yd d = true ↔ mp.Shared xd yd d := by
  simp [isShared, Map.Shared, and_assoc]

private theorem features_form (mp : Map) (out : Flat) (xd yd : List String) :
    features mp out xd yd =
      mp.features.filterMap (projectedFeature out xd yd) ++
      out.features.filter (fun pair => isShared mp xd yd pair.1) := by
  rfl

private theorem active_projected {mp : Map} {out : Flat} {xd yd : List String} {f : Feature}
    (hf : f ∈ mp.active xd yd) :
    (f.inDim, projectedParts f (rotatedMay out) (outParts out f.outDim)) ∈ features mp out xd yd := by
  rw [features_form]
  obtain ⟨hm, hx, hy⟩ := active_counts hf
  exact List.mem_append_left _ (List.mem_filterMap.mpr ⟨f, hm, by simp [projectedFeature, hx, hy]⟩)

private theorem projected_active {mp : Map} {out : Flat} {xd yd : List String} {f : Feature}
    (hf : f ∈ mp.features) {dp : String × Parts} (hdp : projectedFeature out xd yd f = some dp) :
    f ∈ mp.active xd yd ∧ dp = (f.inDim, projectedParts f (rotatedMay out) (outParts out f.outDim)) := by
  unfold projectedFeature at hdp
  split at hdp
  · contradiction
  · rename_i hx
    refine ⟨List.mem_filter.mpr ⟨hf, ?_⟩, (Option.some.inj hdp).symm⟩
    simpa [not_or] using hx

/-- Related input points lie in the computed feature box. -/
theorem features_upper {mp : Map} {out r : Flat} {xd yd : List String} {x y : String → Rat} {n p : Nat}
    (hn : r.features = features mp out xd yd) (hw : mp.WF) (hp : out.Possible n p)
    (hx : out.InBox yd x) (hy : ∀ d ∈ xd, 0 ≤ y d ∧ y d < 1)
    (hf : mp.Feat xd yd p x y) : r.InBox xd y := by
  refine ⟨hy, ?_⟩
  intro dp hd
  rw [hn, features_form] at hd
  rcases List.mem_append.mp hd with hd | hd
  · obtain ⟨f, hm, hp'⟩ := List.mem_filterMap.mp hd
    obtain ⟨hf', rfl⟩ := projected_active hm hp'
    obtain ⟨_, hxd, hyd⟩ := active_counts hf'
    obtain ⟨h0, h1⟩ := hy _ (dim_of_count hxd)
    have hΔ := (hw.1 f hm).2.1
    have hbox := outParts_of_box hx (dim_of_count hyd)
    have hmap := mapsFeature_link (hf.1 f hf') (rotatedMay_at hp)
    exact ⟨(projectedParts_iff hΔ h0 h1 merged_positive).mpr ⟨_, hbox, hmap⟩, h0, h1⟩
  · obtain ⟨hd, hs⟩ := List.mem_filter.mp hd
    simpa only [hf.2 _ (isShared_spec.mp hs)] using hx.2 dp hd

private theorem nodup_key_unique {α β : Type} {key : α → β} {l : List α}
    (hn : (l.map key).Nodup) {a b : α} (ha : a ∈ l) (hb : b ∈ l) (he : key a = key b) :
    a = b := by
  induction l with
  | nil => simp at ha
  | cons c cs ih =>
    obtain ⟨hnot, hnd⟩ := List.nodup_cons.mp hn
    rcases List.mem_cons.mp ha with hac | hat
    · subst a
      rcases List.mem_cons.mp hb with hbc | hbt
      · exact hbc.symm
      · exact (hnot (List.mem_map.mpr ⟨b, hbt, he.symm⟩)).elim
    · rcases List.mem_cons.mp hb with hbc | hbt
      · subst b
        exact (hnot (List.mem_map.mpr ⟨a, hat, he⟩)).elim
      · exact ih hnd hat hbt

private theorem shared_coordinate {mp : Map} {out r : Flat} {xd yd : List String} {y : String → Rat}
    (hn : r.features = features mp out xd yd)
    (hy : r.InBox xd y) {d : String} (hs : mp.Shared xd yd d) :
    inParts (outParts out d) (y d) := by
  have hunit := hy.1 d (dim_of_count hs.2.1)
  rw [outParts, clip_parts_iff]
  cases h : (featDict out.features).lookup d with
  | none => exact ⟨⟨(0, 1), List.mem_cons_self, hunit⟩, hunit⟩
  | some ps =>
    have hp : (d, ps) ∈ features mp out xd yd := by
      rw [features_form]
      exact List.mem_append_right _ (List.mem_filter.mpr ⟨lookup_featDict_mem h, isShared_spec.mpr hs⟩)
    exact hy.2 (d, ps) (hn ▸ hp)

/-- A rotation of partner-closed parts reads only points of those parts. -/
private theorem closed_rotate_point {ps : Parts} (hc : partnerClosed ps = true) {x y : Rat}
    (hx : inParts ps x) (h : y = x ∨ y = partnerPt x) : inParts ps y := by
  rcases h with rfl | rfl
  · exact hx
  obtain ⟨⟨a, b⟩, hab, hlo, hhi⟩ := hx
  obtain ⟨⟨lo, hi⟩, hq, hql, hqh⟩ := partner_parts_iff.mpr ⟨x, hlo, hhi, rfl⟩
  have hall : ps.any (fun (a, b) => a ≤ lo && hi ≤ b) = true :=
    List.all_eq_true.mp hc (lo, hi) (List.mem_flatMap.mpr ⟨(a, b), hab, hq⟩)
  obtain ⟨⟨a', b'⟩, hm, hle⟩ := List.any_eq_true.mp hall
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hle
  exact ⟨(a', b'), hm, le_trans hle.1 hql, lt_of_lt_of_le hqh hle.2⟩

/-- If output coordinates are not both passed and consumed by a feature,
    a point in the feature box has a single compatible output point. This
    point works at every position in the effective rotation mode (position 0 too where no rotation lags). -/
theorem features_lower {mp : Map} {out r : Flat} {xd yd : List String} {y : String → Rat}
    (hn : r.features = features mp out xd yd) (hw : mp.WF)
    (hkeys : (out.features.map (·.1)).Nodup) (hv : out.void = false)
    (hc : ∀ f ∈ mp.active xd yd, ¬ mp.Shared xd yd f.outDim)
    (hy : r.InBox xd y) :
    ∃ x, out.InBox yd x ∧ ∀ p : Nat,
      (rotatedMay out = true → mp.rotateLags out xd yd = true → p ≠ 0) →
      mp.Feat xd yd p x y := by
  classical
  have one (d : String) : ∃ v, inParts (outParts out d) v ∧
      (∀ f ∈ mp.active xd yd, f.outDim = d → mapsFeature f (rotatedMay out) v (y f.inDim) ∧
        (f.kind = "rotate" → partnerClosed (outParts out d) = true → y f.inDim = v)) ∧
      (mp.Shared xd yd d → v = y d) := by
    by_cases h : ∃ f ∈ mp.active xd yd, f.outDim = d
    · obtain ⟨f, hf, rfl⟩ := h
      have ⟨hm, _, _⟩ := active_counts hf
      have hp := hy.2 _ (hn ▸ active_projected (out := out) hf)
      have hΔ := (hw.1 f hm).2.1
      obtain ⟨x, hbox, hlink⟩ := (projectedParts_iff hΔ hp.2.1 hp.2.2 merged_positive).mp hp.1
      have huniq (g : Feature) (hg : g ∈ mp.active xd yd) (he : g.outDim = f.outDim) : g = f :=
        nodup_key_unique hw.2.2.1 (active_counts hg).1 hm he
      by_cases hk : f.kind = "rotate" ∧ partnerClosed (outParts out f.outDim) = true
      · have hr : y f.inDim = x ∨ y f.inDim = partnerPt x := by
          have hh : y f.inDim = x ∨ (rotatedMay out = true ∧ y f.inDim = partnerPt x) := by
            simpa [mapsFeature, hk.1] using hlink
          exact hh.imp id And.right
        refine ⟨y f.inDim, closed_rotate_point hk.2 hbox hr, ?_, fun h => (hc f hf h).elim⟩
        intro g hg he
        rw [huniq g hg he]
        exact ⟨by simp [mapsFeature, hk.1], fun _ _ => rfl⟩
      · refine ⟨x, hbox, ?_, fun h => (hc f hf h).elim⟩
        intro g hg he
        rw [huniq g hg he]
        exact ⟨hlink, fun h₁ h₂ => (hk ⟨h₁, h₂⟩).elim⟩
    · by_cases hs : mp.Shared xd yd d
      · exact ⟨y d, shared_coordinate hn hy hs, fun f hf he => (h ⟨f, hf, he⟩).elim, fun _ => rfl⟩
      · obtain ⟨x, hx⟩ := outParts_exists hv d
        exact ⟨x, hx, fun f hf he => (h ⟨f, hf, he⟩).elim, fun h => (hs h).elim⟩
  let x (d : String) := Classical.choose (one d)
  have hx (d : String) := Classical.choose_spec (one d)
  refine ⟨x, box_of_outParts hkeys (fun d => (hx d).1), ?_⟩
  intro p hp
  refine ⟨?_, fun d hd => ((hx d).2.2 hd).symm⟩
  intro f hf
  obtain ⟨hmap, hsame⟩ := (hx f.outDim).2.1 f hf rfl
  by_cases hk : f.kind = "rotate" ∧ partnerClosed (outParts out f.outDim) = true
  · have he := hsame hk.1 hk.2
    simp only [Feature.Links, hk.1]
    simp only [show ("rotate" = "place") = False by decide, show ("rotate" = "prefix") = False by decide,
      ite_true, ite_false]
    exact Or.inl he
  apply links_mapsFeature hmap
  intro hkind hr
  have hopen : partnerClosed (outParts out f.outDim) = false := by
    cases h : partnerClosed (outParts out f.outDim)
    · rfl
    · exact (hk ⟨hkind, h⟩).elim
  exact hp hr (List.any_eq_true.mpr ⟨f, hf, by simp [hkind, hopen]⟩)

private def readSection (yd : List String) (E : Set Entry) (x : String → Rat) : Set Nat :=
  {p | ReadAt yd E p x}

private def lagRel (mp : Map) (R : Nat → Nat → Prop) (p q : Nat) : Prop :=
  R p q ∧ mp.lag ≤ q

private def safeRotationRel (out : Flat) (mp : Map) (xd yd : List String) (R : Nat → Nat → Prop) (p q : Nat) :
    Prop :=
  lagRel mp R p q ∧ (rotatedMay out = true → mp.rotateLags out xd yd = true → p ≠ 0)

/-- Combine the positional transfer on each output readSection with the feature
    box projection. Untrusted lower claims can be discarded independently. -/
theorem flat_covers_of_sections {mp : Map} {out r : Flat} {xd yd : List String} {R : Nat → Nat → Prop}
    {D : Dep} {n nOut : Nat} {E : Set Entry} (hout : out.Covers yd nOut E) (hw : mp.WF)
    (hkeys : (out.features.map (·.1)).Nodup) (hv : out.void = false)
    (hfeat : r.features = features mp out xd yd)
    (hdu : ∀ p x q y, D (p,x) (q,y) → lagRel mp R p q ∧
      (∀ d ∈ xd, 0 ≤ y d ∧ y d < 1) ∧ mp.Feat xd yd p x y)
    (hpu : ∀ x, out.InBox yd x → ∀ q ∈ posPull (lagRel mp R) (readSection yd E x), r.Possible n q)
    (hpl : (r.must = some [] ∧ r.anyRead = false) ∨
      ((∀ f ∈ mp.active xd yd, ¬ mp.Shared xd yd f.outDim) ∧
       (∀ p x q, R p q → mp.lag ≤ q → ∀ y, (∀ d ∈ xd, 0 ≤ y d ∧ y d < 1) →
          mp.Feat xd yd p x y → ∃ z, (∀ d ∈ xd, z d = y d) ∧ D (p,x) (q,z)) ∧
       ∀ x, out.InBox yd x →
         (∀ q, r.Certain n q → q ∈ posPull (safeRotationRel out mp xd yd R) (readSection yd E x)) ∧
         (r.anyRead = true → r.unread = false →
           (posPull (safeRotationRel out mp xd yd R) (readSection yd E x)).Nonempty))) :
    r.Covers xd n (pullSet D E) := by
  refine ⟨?_, ?_⟩
  · intro e he
    obtain ⟨⟨p,x⟩, ho, hd⟩ := he
    obtain ⟨hp, hx⟩ := hout.1 (p,x) ho
    obtain ⟨hpos, hu, hf⟩ := hdu p x e.1 e.2 hd
    exact ⟨hpu x hx _ ⟨p, ⟨x, fun _ _ => rfl, ho⟩, hpos⟩, features_upper hfeat hw hp hx hu hf⟩
  · rcases hpl with ⟨hm, ha⟩ | ⟨hc, hdl, hpos⟩
    · simp [Flat.Lower, Flat.Certain, hm, ha]
    · have usingSection (y : String → Rat) (hy : r.InBox xd y) :
          (∀ q, r.Certain n q → ReadAt xd (pullSet D E) q y) ∧
          (r.anyRead = true → r.unread = false → ∃ q, ReadAt xd (pullSet D E) q y) := by
        obtain ⟨x, hx, hlinks⟩ := features_lower hfeat hw hkeys hv hc hy
        have hread : ∀ q ∈ posPull (safeRotationRel out mp xd yd R) (readSection yd E x),
            ReadAt xd (pullSet D E) q y := by
          rintro q ⟨p, hp, ⟨⟨hR, hl⟩, hrot⟩⟩
          exact readAt_pull_of_section hdl hR hl hp hy.1 (hlinks p hrot)
        exact ⟨fun q hq => hread q ((hpos x hx).1 q hq),
          fun ha hu => ((hpos x hx).2 ha hu).elim (fun q hq => ⟨q, hread q hq⟩)⟩
      exact ⟨fun q hq y hy => (usingSection y hy).1 q hq, fun ha hu y hy => (usingSection y hy).2 ha hu⟩

private def partLength (sizes : Nat → Nat) (js : List Nat) : Nat := (js.map sizes).sum

private theorem place_go_spec (C : Cmp Id) (k : Int) (parts : List Span) (sizes : Nat → Nat)
    (hc : ∀ j c, C.atLeast (parts.getD j .none).bound c = true → c ≤ (sizes j : Int))
    (he : ∀ j e, (parts.getD j .none).exact = some e → e = (sizes j : Int))
    {side : List Nat} {d q : Int} {j : Nat} {inside : Bool}
    (hd : 0 ≤ d) (h : place.go C k parts side d = some (j, q, inside)) :
    ∃ before after local_,
      side = before ++ j :: after ∧ d = partLength sizes before + local_ ∧ 0 ≤ local_ ∧
      q = (if 0 ≤ k then local_ else -local_ - 1) ∧
      (inside = true → local_ < (sizes j : Int)) ∧
      (local_ < (sizes j : Int) ↔ d < (partLength sizes side : Int)) := by
  induction side generalizing d with
  | nil => simp [place.go.eq_1, pure] at h
  | cons i is ih =>
    rw [place.go.eq_2] at h
    let atLeast := C.atLeast (parts.getD i .none).bound (d + 1)
    let inside' := atLeast || ((parts.getD i .none).exact.any (d < ·))
    have hinside : inside' = true → d < (sizes i : Int) := by
      intro hi
      have hh : atLeast = true ∨ ((parts.getD i .none).exact.any (d < ·)) = true := by
        simpa only [inside', Bool.or_eq_true] using hi
      rcases hh with hh | hh
      · have := hc i (d + 1) hh
        omega
      · obtain ⟨x, hx, ht⟩ := (Option.any_eq_true _ _).mp hh
        simpa only [he i x hx, decide_eq_true_eq] using ht
    change (if inside' || is.isEmpty then some (i, if 0 ≤ k then d else -d - 1, inside')
      else match (parts.getD i .none).exact with
        | none => none
        | some ex => place.go C k parts is (d - ex)) = some (j,q,inside) at h
    split at h
    · rename_i hstop
      have ht := Option.some.inj h
      obtain ⟨hj, hpair⟩ := Prod.mk.inj ht
      obtain ⟨hq, hi⟩ := Prod.mk.inj hpair
      subst j
      subst q
      subst inside
      refine ⟨[], is, d, rfl, by simp [partLength], hd, rfl, hinside, ?_⟩
      change d < (sizes i : Int) ↔ d < ((sizes i + partLength sizes is : Nat) : Int)
      constructor
      · omega
      · intro hh
        have hn : inside' = true ∨ is = [] := by simpa [List.isEmpty_iff] using hstop
        rcases hn with hn | rfl
        · exact hinside hn
        · simpa [partLength] using hh
    · rename_i hcont
      cases hx : (parts.getD i .none).exact with
      | none => rw [hx] at h; contradiction
      | some ex =>
        have hremain : 0 ≤ d - ex := by
          by_contra! hneg
          have htrue : inside' = true := by
            change (atLeast || (parts.getD i .none).exact.any (d < ·)) = true
            rw [hx, Bool.or_eq_true]
            exact Or.inr (by simpa only [Option.any_some, decide_eq_true_eq] using sub_neg.mp hneg)
          exact hcont (by simp [htrue])
        obtain ⟨before, after, local_, hs, hl, h0, hq, ht, iff⟩ := ih hremain (by simpa only [hx] using h)
        have hex := he i ex hx
        refine ⟨i :: before, after, local_, congrArg (i :: ·) hs, ?_, h0, hq, ht, ?_⟩
        · change d = ((sizes i + partLength sizes before : Nat) : Int) + local_
          omega
        · change local_ < (sizes j : Int) ↔ d < ((sizes i + partLength sizes is : Nat) : Int)
          rw [iff]
          omega

private def scanSide (k : Int) (len : Nat) : List Nat :=
  if 0 ≤ k then List.range len else (List.range len).reverse

private def anchorDistance (k : Int) : Int := if 0 ≤ k then k else -k-1

/-- A returned placement accounts for every preceding part on its side.
    An unconfirmed placement is valid exactly when the original anchor is. -/
theorem place_distance (C : Cmp Id) (k : Int) (parts : List Span) (sizes : Nat → Nat)
    (hc : ∀ j c, C.atLeast (parts.getD j .none).bound c = true → c ≤ (sizes j : Int))
    (he : ∀ j e, (parts.getD j .none).exact = some e → e = (sizes j : Int))
    {j : Nat} {q : Int} {inside : Bool} (h : place C k parts = some (j,q,inside)) :
    ∃ before after, scanSide k parts.length = before ++ j :: after ∧
      anchorDistance k = (partLength sizes before : Int) + anchorDistance q ∧
      (inside = true → anchorDistance q < (sizes j : Int)) ∧
      (anchorDistance q < (sizes j : Int) ↔
        anchorDistance k < (partLength sizes (List.range parts.length) : Int)) ∧
      (0 ≤ k ↔ 0 ≤ q) := by
  have hd : 0 ≤ anchorDistance k := by unfold anchorDistance; split <;> omega
  obtain ⟨before, after, a, hs, hd', ha, hq, hi, iff⟩ :=
    place_go_spec C k parts sizes hc he hd
      (show place.go C k parts (scanSide k parts.length) (anchorDistance k) = some (j,q,inside) from h)
  have heq : anchorDistance q = a ∧ (0 ≤ k ↔ 0 ≤ q) := by
    unfold anchorDistance
    by_cases hz : 0 ≤ k
    · simp [hz] at hq
      simp [hq, ha, hz]
    · simp [hz] at hq
      have hneg : ¬ 0 ≤ q := by omega
      simp [hneg, hz]
      omega
  refine ⟨before, after, hs, heq.1.symm ▸ hd', ?_, ?_, heq.2⟩
  · simpa only [heq.1] using hi
  · rw [heq.1, iff]
    unfold scanSide
    split <;> simp [partLength, List.map_reverse, List.sum_reverse]
private theorem split_range {len j : Nat} {pre post : List Nat}
    (h : List.range len = pre ++ j :: post) : pre = List.range j ∧ j < len := by
  have hj : pre.length < len := by
    have hh := congrArg List.length h
    simp at hh
    omega
  have he : pre.length = j := by
    have hh := List.getElem?_range hj
    rw [h, List.getElem?_append_right le_rfl, Nat.sub_self] at hh
    exact (Option.some.inj hh).symm
  have hpre : (List.range len).take pre.length = pre := by rw [h, List.take_left]
  rw [List.take_range, min_eq_left hj.le, he] at hpre
  exact ⟨hpre.symm, by omega⟩

private theorem anchorDistance_nonneg (k : Int) : 0 ≤ anchorDistance k := by
  unfold anchorDistance
  split <;> omega

private theorem anchorDistance_spec {k : Int} {n p : Nat} :
    anchor n k = some p ↔ anchorDistance k < (n : Int) ∧
      (p : Int) = if 0 ≤ k then anchorDistance k else (n : Int) - anchorDistance k - 1 := by
  by_cases hk : 0 ≤ k
  · rw [anchor_pos hk]
    simp only [anchorDistance, hk, ite_true]
    omega
  · rw [anchor_neg (by omega)]
    simp only [anchorDistance, hk, ite_false]
    omega

private theorem anchorDistance_exists {k : Int} {n : Nat}
    (hk : anchorDistance k < (n : Int)) : ∃ p, anchor n k = some p := by
  have h0 := anchorDistance_nonneg k
  by_cases h : 0 ≤ k
  · exact ⟨(anchorDistance k).toNat, anchorDistance_spec.mpr ⟨hk, by simp only [h, ite_true]; omega⟩⟩
  · exact ⟨((n : Int) - anchorDistance k - 1).toNat,
      anchorDistance_spec.mpr ⟨hk, by simp only [h, ite_false]; omega⟩⟩

/-- An anchored concat index located in part `j` is usable exactly when
    its reported local anchor is usable, and the two positions differ by
    the cumulative part offset. -/
theorem place_positions (C : Cmp Id) (k : Int) (parts : List Span) (sizes : Nat → Nat)
    (hc : ∀ j c, C.atLeast (parts.getD j .none).bound c = true → c ≤ (sizes j : Int))
    (he : ∀ j e, (parts.getD j .none).exact = some e → e = (sizes j : Int))
    {j : Nat} {q : Int} {inside : Bool} (h : place C k parts = some (j,q,inside)) :
    j < parts.length ∧ (inside = true → ∃ p, anchor (sizes j) q = some p) ∧
    ∀ p : Nat, anchor (partLength sizes (List.range parts.length)) k = some p ↔
      ∃ local_, anchor (sizes j) q = some local_ ∧
        p = partLength sizes (List.range j) + local_ := by
  obtain ⟨before, after, hs, hd, hi, hvalid, hsign⟩ := place_distance C k parts sizes hc he h
  let total := partLength sizes (List.range parts.length)
  let off := partLength sizes (List.range j)
  have of_valid (h : anchorDistance q < (sizes j : Int)) : ∃ x, anchor (sizes j) q = some x :=
    anchorDistance_exists h
  have hcompose
      (hoff : (0 ≤ k → partLength sizes before = off) ∧
        (¬ 0 ≤ k → total = off + sizes j + partLength sizes before)) :
      ∀ p, anchor total k = some p ↔ ∃ x, anchor (sizes j) q = some x ∧ p = off + x := by
    intro p
    have heq (x : Nat) (hx : anchor (sizes j) q = some x) :
        (if 0 ≤ k then anchorDistance k else (total : Int) - anchorDistance k - 1) = ((off + x : Nat) : Int) := by
      have hh := (anchorDistance_spec.mp hx).2
      by_cases hz : 0 ≤ k
      · have hq := hsign.mp hz
        have hpre := hoff.1 hz
        simp only [hz, hq, ite_true] at hh ⊢
        omega
      · have hq : ¬ 0 ≤ q := fun h => hz (hsign.mpr h)
        have hsum := hoff.2 hz
        simp only [hz, hq, ite_false] at hh ⊢
        omega
    constructor
    · intro hp
      have ⟨hd', hp'⟩ := anchorDistance_spec.mp hp
      obtain ⟨x, hx⟩ := of_valid (hvalid.mpr hd')
      exact ⟨x, hx, by have := heq x hx; omega⟩
    · rintro ⟨x, hx, rfl⟩
      exact anchorDistance_spec.mpr ⟨hvalid.mp (anchorDistance_spec.mp hx).1, (heq x hx).symm⟩
  by_cases hz : 0 ≤ k
  · have hsplit : List.range parts.length = before ++ j :: after := by simpa [scanSide, hz] using hs
    obtain ⟨hpre, hj⟩ := split_range hsplit
    exact ⟨hj, fun h => of_valid (hi h), hcompose ⟨fun _ => congrArg (partLength sizes) hpre, fun h => (h hz).elim⟩⟩
  · have hsplit : List.range parts.length = after.reverse ++ j :: before.reverse := by
      simpa [scanSide, hz, List.reverse_append, List.reverse_cons, List.append_assoc] using congrArg List.reverse hs
    obtain ⟨hpre, hj⟩ := split_range hsplit
    refine ⟨hj, fun h => of_valid (hi h), hcompose ⟨fun h => (hz h).elim, fun _ => ?_⟩⟩
    have hsum := congrArg (partLength sizes) hsplit
    rw [hpre] at hsum
    simpa [total, off, partLength, List.map_reverse, List.sum_reverse, add_assoc] using hsum

private theorem part_go_positions (C : Cmp Id) (parts : List Span) (i n : Nat)
    {ps : Set Nat} {nOut : Nat} {R : Nat → Nat → Prop} {ks found : List Int} {some_ : Bool}
    (hb : ∀ p q, R p q → q < n)
    (hplaceUpper : ∀ {k j a ok p q}, place C k parts = some (j,a,ok) →
      anchor nOut k = some p → R p q → j = i ∧ anchor n a = some q)
    (hplaceLower : ∀ {k a ok q}, place C k parts = some (i,a,ok) →
      anchor n a = some q → ∃ p, anchor nOut k = some p ∧ R p q)
    (hplaceExists : ∀ {k a}, place C k parts = some (i,a,true) → ∃ q, anchor n a = some q)
    (hks : ∀ k ∈ ks, ∀ p, anchor nOut k = some p → p ∈ ps)
    (hl : ∀ a ∈ found, ∀ q, anchor n a = some q → q ∈ posPull R ps)
    (he : some_ = true → (posPull R ps).Nonempty)
    (hu : ∀ q ∈ posPull R ps, (∃ a ∈ found, anchor n a = some q) ∨
      ∃ k ∈ ks, ∃ p, anchor nOut k = some p ∧ R p q) :
    PosCovers (part.go C i parts ks found some_) n (posPull R ps) := by
  induction ks generalizing found some_ with
  | nil =>
    rw [part.go.eq_1]
    simp only [pure]
    by_cases h0 : found = []
    · have hEmpty : posPull R ps = ∅ := by
        apply Set.eq_empty_iff_forall_notMem.mpr
        intro q hq
        have h := hu q hq
        simp [h0] at h
      simpa only [h0, List.isEmpty_nil, ite_true, hEmpty] using posCovers_none n
    · have hne : found.isEmpty = false := by simpa [List.isEmpty_iff] using h0
      simp only [hne, Bool.false_eq_true, ite_false]
      refine ⟨?_, ?_, fun h _ => he h⟩
      · intro q hq
        have h := hu q hq
        simp only [List.not_mem_nil, false_and, exists_false, or_false] at h
        obtain ⟨a, ha, haq⟩ := h
        exact ⟨anchor_bound haq, fun js hjs => ⟨a, Option.some.inj hjs ▸ norm_mem.mpr ha, haq⟩⟩
      · intro q hq
        obtain ⟨a, ha, haq⟩ := hq.2
        exact hl a (norm_mem.mp ha) q haq
  | cons k ks ih =>
    rw [part.go.eq_2]
    simp only [bind]
    cases hp : place C k parts with
    | none =>
      simpa only [hp, pure] using posCovers_top (posPull_bounded (ps := ps) hb)
    | some res =>
      obtain ⟨j,a,ok⟩ := res
      have hks' k' hk' := hks k' (List.mem_cons_of_mem _ hk')
      by_cases hj : j = i
      · subst j
        simp only [beq_self_eq_true, ite_true]
        apply ih hks' 
        · intro b hb q hq
          rcases List.mem_cons.mp hb with rfl | hb
          · obtain ⟨p,hp',hR⟩ := hplaceLower hp hq
            exact ⟨p, hks k List.mem_cons_self _ hp', hR⟩
          · exact hl b hb q hq
        · intro hh
          rcases (Bool.or_eq_true _ _).mp hh with hh | hh
          · exact he hh
          · have hp' : place C k parts = some (i,a,true) := by simpa only [hh] using hp
            obtain ⟨q,hq⟩ := hplaceExists hp'
            obtain ⟨p,hp',hR⟩ := hplaceLower hp hq
            exact ⟨q, p, hks k List.mem_cons_self _ hp', hR⟩
        · intro q hq
          rcases hu q hq with ⟨b,hb,hbq⟩ | ⟨k',hk',p,hp',hR⟩
          · exact Or.inl ⟨b,List.mem_cons_of_mem _ hb,hbq⟩
          · rcases List.mem_cons.mp hk' with rfl | hk'
            · exact Or.inl ⟨a,List.mem_cons_self,(hplaceUpper hp hp' hR).2⟩
            · exact Or.inr ⟨k',hk',p,hp',hR⟩
      · have hh : (j == i) = false := by simp [hj]
        simp only [hh, Bool.false_eq_true, ite_false]
        apply ih hks' hl he
        intro q hq
        rcases hu q hq with hl' | ⟨k',hk',p,hp',hR⟩
        · exact Or.inl hl'
        · rcases List.mem_cons.mp hk' with rfl | hk'
          · exact (hj (hplaceUpper hp hp' hR).1).elim
          · exact Or.inr ⟨k',hk',p,hp',hR⟩
private theorem partLength_range_succ (sizes : Nat → Nat) (i : Nat) :
    partLength sizes (List.range (i+1)) = partLength sizes (List.range i) + sizes i := by
  simp [partLength, List.range_succ, List.sum_append]

private theorem partLength_mono (sizes : Nat → Nat) : Monotone (fun i => partLength sizes (List.range i)) := by
  apply monotone_nat_of_le_succ
  intro i
  rw [partLength_range_succ]
  omega

private theorem part_unique {sizes : Nat → Nat} {i j p u v : Nat}
    (hu : u < sizes i) (hv : v < sizes j)
    (hi : p = partLength sizes (List.range i) + u)
    (hj : p = partLength sizes (List.range j) + v) : i = j := by
  rcases lt_trichotomy i j with hij | hij | hij
  · have hh := partLength_mono sizes (Nat.succ_le_of_lt hij)
    change partLength sizes (List.range (i+1)) ≤ partLength sizes (List.range j) at hh
    rw [partLength_range_succ] at hh
    omega
  · exact hij
  · have hh := partLength_mono sizes (Nat.succ_le_of_lt hij)
    change partLength sizes (List.range (j+1)) ≤ partLength sizes (List.range i) at hh
    rw [partLength_range_succ] at hh
    omega

private def concatPartRel (sizes : Nat → Nat) (i p q : Nat) : Prop :=
  q < sizes i ∧ p = partLength sizes (List.range i) + q

/-- Transferring an exact list of output anchors through concat either gives
    a sound list of local anchors or falls back to the unknown read. -/
theorem part_listed_positions (C : Cmp Id) (parts : List Span) (sizes : Nat → Nat) (i : Nat)
    {out : Flat} {ps : Set Nat} {ks : List Int} (hm : out.must = some ks)
    (hmay : out.may = some ks) (hex : out.exact = true)
    (hout : PosCovers out (partLength sizes (List.range parts.length)) ps)
    (hc : ∀ j c, C.atLeast (parts.getD j .none).bound c = true → c ≤ (sizes j : Int))
    (he : ∀ j e, (parts.getD j .none).exact = some e → e = (sizes j : Int)) :
    PosCovers (part C i out parts) (sizes i) (posPull (concatPartRel sizes i) ps) := by
  let total := partLength sizes (List.range parts.length)
  have hp (k : Int) (j : Nat) (a : Int) (ok : Bool) (hh : place C k parts = some (j,a,ok)) :=
    place_positions C k parts sizes hc he hh
  have hw : part C i out parts = part.go C i parts ks [] false := by
    simp [part, hm, hex]
  rw [hw]
  apply part_go_positions (nOut := total) C parts i (sizes i)
  · exact fun _ _ h => h.1
  · intro k j a ok p q hpl hanc hR
    obtain ⟨x, hx, hp'⟩ := ((hp _ _ _ _ hpl).2.2 _).mp hanc
    have hj : i = j := part_unique hR.1 (anchor_bound hx) hR.2 hp'
    subst j
    have : q = x := by have := hR.2; omega
    exact ⟨rfl, this ▸ hx⟩
  · intro k a ok q hpl hanc
    let p := partLength sizes (List.range i) + q
    exact ⟨p, ((hp _ _ _ _ hpl).2.2 _).mpr ⟨q, hanc, rfl⟩, anchor_bound hanc, rfl⟩
  · intro k a hpl
    exact (hp _ _ _ _ hpl).2.1 rfl
  · intro k hk p hanc
    exact hout.lower p ⟨anchor_bound hanc, by rw [hm]; exact ⟨k, hk, hanc⟩⟩
  · simp
  · simp
  · rintro q ⟨p, hp, hR⟩
    obtain ⟨k, hk, hanc⟩ := (hout.upper _ hp).2 ks hmay
    exact Or.inr ⟨k, hk, p, hanc, hR⟩

private def addBroadcast (may : Option (List Int)) : Option (List Int) :=
  unionPos may (some (match may with
    | none => []
    | some ks => if ks.contains 0 || ks.contains (-1) then [] else [0]))

private def relaxIdentity (out : Flat) : Flat :=
  if out.anyRead then
    ⟨out.must.map (·.filter fun k => k == 0 || k == -1), addBroadcast out.may, true, [], out.missing⟩
  else ⟨some [], addBroadcast out.may, false, [], []⟩

private theorem addBroadcast_old {n p : Nat} {out : Flat}
    (hp : out.Possible n p) (ks : List Int) (hk : addBroadcast out.may = some ks) :
    ∃ k ∈ ks, anchor n k = some p := by
  cases hmay : out.may with
  | none => simp [addBroadcast, unionPos, hmay] at hk
  | some js =>
    have hks : norm (js ++ if js.contains 0 || js.contains (-1) then [] else [0]) = ks := by
      simpa only [addBroadcast, hmay, unionPos, Option.some.injEq] using hk
    obtain ⟨k, hm, ha⟩ := hp.2 js hmay
    exact ⟨k, hks ▸ norm_mem.mpr (List.mem_append_left _ hm), ha⟩

private theorem addBroadcast_zero (out : Flat) (ks : List Int) (h : addBroadcast out.may = some ks) :
    ∃ k ∈ ks, anchor 1 k = some 0 := by
  cases hmay : out.may with
  | none => simp [addBroadcast, unionPos, hmay] at h
  | some js =>
    have hh : norm (js ++ if js.contains 0 || js.contains (-1) then [] else [0]) = ks := by
      simpa only [addBroadcast, hmay, unionPos, Option.some.injEq] using h
    subst ks
    by_cases h0 : (0 : Int) ∈ js
    · exact ⟨0, norm_mem.mpr (List.mem_append_left _ h0), rfl⟩
    · by_cases h1 : (-1 : Int) ∈ js
      · exact ⟨-1, norm_mem.mpr (List.mem_append_left _ h1), rfl⟩
      · exact ⟨0, norm_mem.mpr (by simp [h0, h1]), rfl⟩

private theorem relaxIdentity_may (out : Flat) : (relaxIdentity out).may = addBroadcast out.may := by
  simp [relaxIdentity, apply_ite]

private theorem relaxIdentity_any (out : Flat) : (relaxIdentity out).anyRead = out.anyRead := by
  cases h : out.anyRead <;> simp [relaxIdentity, h]

private theorem relaxIdentity_unread (out : Flat) : (relaxIdentity out).unread = false := by
  have hn : addBroadcast out.may ≠ some [] := by
    intro he
    obtain ⟨k, hk, _⟩ := addBroadcast_zero out [] he
    simp at hk
  cases h : out.anyRead <;> simp [relaxIdentity, h, Flat.unread, hn]

private theorem relaxIdentity_same {out : Flat} {n : Nat} {ps : Set Nat}
    (hout : PosCovers out n ps) (hu : out.unread = false) : PosCovers (relaxIdentity out) n ps := by
  refine ⟨?_, ?_, ?_⟩
  · intro p hp
    exact ⟨(hout.upper p hp).1, fun _ hk => addBroadcast_old (hout.upper p hp) _ ((relaxIdentity_may out).symm.trans hk)⟩
  · intro q hq
    apply hout.lower q
    refine ⟨hq.1, ?_⟩
    have hh := hq.2
    cases ha : out.anyRead with
    | false => simp [relaxIdentity, ha] at hh
    | true =>
      cases hm : out.must with
      | none => simpa [relaxIdentity, ha, hm] using hh
      | some ks =>
        simp only [relaxIdentity, ha, ite_true, hm, Option.map_some] at hh ⊢
        obtain ⟨i, hi, hanchor⟩ := hh
        exact ⟨i, (List.mem_filter.mp hi).1, hanchor⟩
  · intro ha _
    exact hout.nonempty ((relaxIdentity_any out).symm.trans ha) hu

private theorem relaxIdentity_broadcast {out : Flat} {nOut : Nat} {ps : Set Nat} {R : Nat → Nat → Prop}
    (hout : PosCovers out nOut ps) (hu : out.unread = false) (hb : Broadcast 1 nOut R) :
    PosCovers (relaxIdentity out) 1 (posPull R ps) := by
  have hq : ∀ q ∈ posPull R ps, q = 0 := by
    rintro q ⟨p, hp, hpq⟩
    exact (hb.2 p (hout.upper p hp).1 q).mp hpq
  have ex (ha : out.anyRead = true) : 0 ∈ posPull R ps := by
    obtain ⟨p, hp⟩ := hout.nonempty ha hu
    exact ⟨p, hp, (hb.2 p (hout.upper p hp).1 0).mpr rfl⟩
  constructor
  · intro q h
    have hh := hq q h; subst q
    exact ⟨by decide, fun ks h => addBroadcast_zero out ks ((relaxIdentity_may out).symm.trans h)⟩
  · intro q h
    have hx : q = 0 := by have := h.1; omega
    subst q
    cases ha : out.anyRead with
    | false => have hh := h.2; simp [relaxIdentity, ha] at hh
    | true => exact ex ha
  · intro ha _
    exact ⟨0, ex ((relaxIdentity_any out).symm.trans ha)⟩
private def matchingSpans (C : Cmp Id) (extent outExtent : Span) (alone : Bool) : Bool :=
  if alone then true else if extent == .none then false
  else if extent == outExtent then true else C.atLeast extent.bound 2

private def causalBase (C : Cmp Id) (extent outExtent : Span) (alone : Bool) (out : Flat) : Flat :=
  if matchingSpans C extent outExtent alone then out else relaxIdentity out

private theorem positions_causal_compute (C : Cmp Id) (mp : Map) (out : Flat)
    (extent outExtent : Span) (parts : List Span) (alone : Bool)
    (hr : mp.rel = .identity ∨ mp.rel = .pfx)
    (hs : (extent == .free || extent.one && !outExtent.one) = false)
    (hd : mp.detached = false) (hu : out.unread = false) :
    positions C mp out extent outExtent parts alone =
      let found := causalBase C extent outExtent alone out
      if mp.rel == .identity then found else caused C found extent := by
  have hp : ((.pfx : Rel) == .identity) = false := rfl
  have hi : ((.identity : Rel) == .identity) = true := rfl
  have hpp : ((.pfx : Rel) == .pfx) = true := rfl
  rcases hr with hr | hr
  all_goals
    cases alone
    · by_cases hnone : (extent == .none) = true
      · simp [positions, hr, hp, hi, hpp, hs, hd, hu, hnone, pure, bind, causalBase,
          matchingSpans, relaxIdentity, addBroadcast]; rfl
      · by_cases he : (extent == outExtent) = true
        · simp [positions, hr, hp, hi, hpp, hs, hd, hu, hnone, he, pure, bind, causalBase, matchingSpans]
        · simp [positions, hr, hp, hi, hpp, hs, hd, hu, hnone, he, pure, bind, causalBase,
            matchingSpans, relaxIdentity, addBroadcast]; rfl
    · simp [positions, hr, hp, hi, hpp, hs, hd, hu, pure, bind, causalBase, matchingSpans]


private theorem posPull_eq_on_positions {R S : Nat → Nat → Prop} {ps : Set Nat} {n : Nat}
    (hps : ∀ p ∈ ps, p < n) (hR : ∀ p < n, ∀ q, R p q ↔ S p q) :
    posPull R ps = posPull S ps := by
  ext q
  exact ⟨fun ⟨p,hp,h⟩ => ⟨p,hp,(hR p (hps p hp) q).mp h⟩,
    fun ⟨p,hp,h⟩ => ⟨p,hp,(hR p (hps p hp) q).mpr h⟩⟩

private theorem diagonal_pull {ps : Set Nat} : posPull (fun p q => q = p) ps = ps := by
  ext q
  exact ⟨fun ⟨_, hp, rfl⟩ => hp, fun h => ⟨q,h,rfl⟩⟩

private theorem caused_singleton {ps : Set Nat} {R : Nat → Nat → Prop} {nOut : Nat}
    (hp : ∀ p ∈ ps, p < nOut) (hB : Broadcast 1 nOut R) :
    posPull (fun p q => q ≤ p) (posPull R ps) = posPull R ps := by
  ext q
  constructor
  · rintro ⟨p, ⟨x, hx, hr⟩, hle⟩
    have hh := (hB.2 x (hp x hx) p).mp hr
    have he : q = p := by omega
    exact he.symm ▸ (show p ∈ posPull R ps from ⟨x,hx,hr⟩)
  · intro h
    exact ⟨q,h,le_rfl⟩

/-- The non-shortcut identity/prefix computation preserves the read section
    whether the two extents match or the input broadcasts. -/
theorem positions_causal {C : Cmp Id} {mp : Map} {out : Flat}
    {extent outExtent : Span} {parts : List Span} {alone : Bool}
    {ps : Set Nat} {n nOut : Nat} {R : Nat → Nat → Prop}
    (hr : mp.rel = .identity ∨ mp.rel = .pfx)
    (hs : (extent == .free || extent.one && !outExtent.one) = false)
    (hd : mp.detached = false) (hu : out.unread = false)
    (hout : PosCovers out nOut ps)
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int))
    (hmatch : matchingSpans C extent outExtent alone = true → n = nOut)
    (hR : (n = nOut ∧ ∀ p < nOut, ∀ q, R p q ↔ if mp.rel == .identity then q = p else q ≤ p)
      ∨ Broadcast n nOut R) :
    PosCovers (positions C mp out extent outExtent parts alone) n (posPull R ps) := by
  rw [positions_causal_compute C mp out extent outExtent parts alone hr hs hd hu]
  dsimp only
  let base := causalBase C extent outExtent alone out
  have bounded : ∀ p ∈ ps, p < nOut := fun p hp => (hout.upper p hp).1
  have hw (he : n = nOut) : PosCovers base n ps ∧ base.unread = false := by
    subst n
    by_cases h : matchingSpans C extent outExtent alone = true
    · simpa only [base, causalBase, h, ite_true] using And.intro hout hu
    · simpa only [base, causalBase, h, Bool.false_eq_true, ite_false] using
        And.intro (relaxIdentity_same hout hu) (relaxIdentity_unread out)
  have matched (he : n = nOut)
      (hm : ∀ p < nOut, ∀ q, R p q ↔ if mp.rel == .identity then q = p else q ≤ p) :
      PosCovers (if mp.rel == .identity then base else caused C base extent) n (posPull R ps) := by
    obtain ⟨hbase, hub⟩ := hw he
    rcases hr with hi | hp
    · have htest : (mp.rel == .identity) = true := by rw [hi]; rfl
      have hr' : ∀ p < nOut, ∀ q, R p q ↔ q = p := by
        intro p hp q
        simpa [htest] using hm p hp q
      simpa only [htest, ite_true, posPull_eq_on_positions bounded hr', diagonal_pull] using hbase
    · have htest : (mp.rel == .identity) = false := by rw [hp]; rfl
      have hr' : ∀ p < nOut, ∀ q, R p q ↔ q ≤ p := by
        intro p hp q
        simpa [htest] using hm p hp q
      simpa only [htest, Bool.false_eq_true, ite_false, posPull_eq_on_positions bounded hr'] using
        caused_positions C extent hCmp hbase hub
  rcases hR with ⟨he, hR⟩ | hB
  · exact matched he hR
  · by_cases he : n = nOut
    · have hN := hB.1
      apply matched he
      intro p hp q
      rw [hB.2 p hp q]
      have hp0 : p = 0 := by omega
      subst p
      split <;> omega
    · have hm : ¬ matchingSpans C extent outExtent alone = true := fun h => he (hmatch h)
      have hN := hB.1
      subst n
      have hbase : PosCovers base 1 (posPull R ps) := by
        simpa only [base, causalBase, hm, Bool.false_eq_true, ite_false] using relaxIdentity_broadcast hout hu hB
      have hbu : base.unread = false := by simp [base, causalBase, hm, relaxIdentity_unread]
      split
      · exact hbase
      · rw [← caused_singleton bounded hB]
        exact caused_positions C extent hCmp hbase hbu

private theorem lagged_any_not_unread {C : Cmp Id} {r : Flat} {extent : Span} {lag : Nat}
    (hu : r.unread = false) (ha : (lagged C r lag extent).anyRead = true) :
    (lagged C r lag extent).unread = false := by
  by_cases hz : lag = 0
  · simpa [lagged, hz, pure] using hu
  · simp only [lagged, hu, Bool.or_false, beq_iff_eq, hz, ite_false, bind, pure,
      id_filterM_eq_filter] at ha ⊢
    cases hm : r.must
    · simpa [hm, Flat.unread] using hu
    · simp only [hm] at ha ⊢
      split at ha <;> rename_i hh
      · simp [NONE] at ha
      · simp only [hh, ite_false]
        split <;> simp only [Flat.unread, List.any_nil, Bool.or_false] <;>
          exact Bool.eq_false_iff.mpr (fun h => hh (beq_iff_eq.mp h))

/-- Dropping position zero for rotational certainty does not shrink the upper
    bound. The lower bound is certified on the surviving positions only. -/
theorem rotation_ready {C : Cmp Id} {r : Flat} {extent : Span} {n : Nat} {ps : Set Nat}
    (hr : PosReady r n ps) (hu : r.unread = false)
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int)) :
    let l := lagged C r 1 extent
    let rr := {r with must := l.must, anyRead := l.anyRead, missing := l.missing}
    (∀ q ∈ ps, rr.Possible n q) ∧ PosReady rr n {q | q ∈ ps ∧ 1 ≤ q} := by
  dsimp only
  have hh := lagged_ready C extent 1 hr hu hCmp
  exact ⟨hr.upper, fun q hq => hr.upper q hq.1, hh.lower,
    fun hs ha _ => hh.listed hs ha (lagged_any_not_unread hu ha)⟩

/-- Under the model's identity-or-broadcast family, a positive input
    position cannot have come from output position zero. -/
theorem rotation_positive_output {R : Nat → Nat → Prop} {ns : List Nat} {n nOut p q : Nat}
    (hR : Rel.Pos .identity ns n nOut R) (hp : p < nOut) (hq : 1 ≤ q) (h : R p q) :
    p ≠ 0 := by
  rcases hR with ⟨_, hm⟩ | hb
  · have := (hm p hp q).mp h
    omega
  · have := (hb.2 p hp q).mp h
    omega

private theorem lagged_section_ready {C : Cmp Id} {r : Flat} {extent : Span}
    {mp : Map} {R : Nat → Nat → Prop} {ps : Set Nat} {n : Nat}
    (hr : PosReady r n (posPull R ps)) (hu : r.unread = false)
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int)) :
    PosReady (lagged C r mp.lag extent) n (posPull (lagRel mp R) ps) := by
  have he : posPull (lagRel mp R) ps = {q | q ∈ posPull R ps ∧ mp.lag ≤ q} := by
    ext q
    exact ⟨fun ⟨p,hp,hr,hl⟩ => ⟨⟨p,hp,hr⟩,hl⟩, fun ⟨⟨p,hp,hr⟩,hl⟩ => ⟨p,hp,hr,hl⟩⟩
  rw [he]
  exact lagged_ready C extent mp.lag hr hu hCmp
private def crossedMap (mp : Map) (xd yd : List String) : Bool :=
  mp.passes && (mp.active xd yd).any fun f =>
    xd.count f.outDim == 1 && yd.count f.outDim == 1 && !mp.features.any (·.inDim == f.outDim)

private theorem no_crossedMap {mp : Map} {xd yd : List String}
    (h : crossedMap mp xd yd = false) : ∀ f ∈ mp.active xd yd, ¬ mp.Shared xd yd f.outDim := by
  intro f hf hs
  obtain ⟨hp, hx, hy, hnone⟩ := hs
  have he : mp.features.any (·.inDim == f.outDim) = false := by
    apply Bool.eq_false_iff.mpr
    intro ht
    obtain ⟨g, hg, he⟩ := List.any_eq_true.mp ht
    exact hnone (List.mem_map.mpr ⟨g, hg, beq_iff_eq.mp he⟩)
  have hc : crossedMap mp xd yd = true := by
    simp only [crossedMap, hp, Bool.true_and]
    exact List.any_eq_true.mpr ⟨f, hf, by simp [hx, hy, he]⟩
  simp [h] at hc

private def clearPositions (r : Flat) : Flat :=
  {r with must := some [], anyRead := false, missing := []}

theorem clear_positions_ready {r : Flat} {ps : Set Nat} {n : Nat}
    (h : ∀ q ∈ ps, r.Possible n q) : PosReady (clearPositions r) n ps := by
  exact ⟨h, by simp [clearPositions, Flat.Certain], by simp [clearPositions]⟩

private def rotateWrite (C : Cmp Id) (extent : Span) (flag : Bool) (r : Flat) : Flat :=
  if flag then
    let l := lagged C r 1 extent
    {r with must := l.must, anyRead := l.anyRead, missing := l.missing}
  else r

/-- Certify existence after the rotational lower bound has been restricted.
    The upper bound still covers even the removed position zero. -/
theorem rotation_proven_positions {C : Cmp Id} {r : Flat} {extent : Span}
    {least : Option CExpr} {n : Nat} {ps : Set Nat} {flag : Bool}
    (hr : PosReady r n ps) (hu : r.unread = false)
    (hc : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int))
    (hl : ∀ c, C.atLeast (least.getD (.const 1)) c = true → c ≤ (n : Int)) :
    let l := proven C (rotateWrite C extent flag r) least
    (∀ q ∈ ps, l.Possible n q) ∧ PosCovers l n {q | q ∈ ps ∧ (flag = true → 1 ≤ q)} := by
  have hpr : ∀ r q, (proven C r least).Possible n q ↔ r.Possible n q := by
    intro r q
    unfold proven
    split
    · simp only [bind,pure]
      split <;> rfl
    · rfl
  change (∀ q ∈ ps, (proven C (rotateWrite C extent flag r) least).Possible n q) ∧ _
  cases hf : flag
  · have hh : {q | q ∈ ps ∧ (false = true → 1 ≤ q)} = ps := by ext; simp
    rw [hh]
    simpa only [rotateWrite, hf, Bool.false_eq_true, ite_false, hpr] using
      And.intro hr.upper (proven_positions C least hl hr.upper hr.lower hr.listed)
  · have hh : {q | q ∈ ps ∧ (true = true → 1 ≤ q)} = {q | q ∈ ps ∧ 1 ≤ q} := by ext; simp
    rw [hh]
    obtain ⟨hupper,hready⟩ := rotation_ready hr hu hc
    simpa only [rotateWrite, hf, ite_true, hpr] using
      And.intro hupper (proven_positions C least hl hready.upper hready.lower hready.listed)

private theorem partWhole_ready (C : Cmp Id) (i : Nat) (parts : List Span)
    {out : Flat} {n nOut offset : Nat} {ps : Set Nat} (hm : out.must = none)
    (hout : PosCovers out nOut ps) (hsize : offset + n ≤ nOut)
    (hval : ∀ b vs, C.values (.add (.const 0 :: (parts.take i).filterMap
      (fun | .expr e => some e | _ => none))) b = some vs → (offset : Int) ≤ b → (offset : Int) ∈ vs) :
    PosReady (partWhole C i out.missing parts) n (posPull (fun p q => q < n ∧ p = offset + q) ps) := by
  obtain ⟨hu, hl⟩ := partWhole_positions C i parts hm hout hsize hval
  refine ⟨hu, hl, ?_⟩
  unfold partWhole
  split
  · simp [ALL, pure]
  · simp only [bind, pure]
    split
    · split
      · simp [TOP]
      · simp
    · simp [TOP]

/-- End-to-end positional bounds for a concat part, including exact
    listed reads, whole-output reads, and the unknown fallback. -/
theorem part_positions (C : Cmp Id) (parts : List Span) (sizes : Nat → Nat) (i : Nat)
    {out : Flat} {ps : Set Nat}
    (hi : i < parts.length)
    (hout : PosCovers out (partLength sizes (List.range parts.length)) ps)
    (hc : ∀ j c, C.atLeast (parts.getD j .none).bound c = true → c ≤ (sizes j : Int))
    (he : ∀ j e, (parts.getD j .none).exact = some e → e = (sizes j : Int))
    (hval : ∀ b vs, C.values (.add (.const 0 :: (parts.take i).filterMap
      (fun | .expr e => some e | _ => none))) b = some vs →
        (partLength sizes (List.range i) : Int) ≤ b → (partLength sizes (List.range i) : Int) ∈ vs) :
    PosReady (part C i out parts) (sizes i) (posPull (concatPartRel sizes i) ps) := by
  cases hm : out.must with
  | none =>
    have hsize := partLength_mono sizes (Nat.succ_le_of_lt hi)
    change partLength sizes (List.range (i+1)) ≤ partLength sizes (List.range parts.length) at hsize
    rw [partLength_range_succ] at hsize
    simp only [part, hm]
    unfold concatPartRel
    exact partWhole_ready C i parts hm hout hsize hval
  | some ks =>
    by_cases h : out.exact = true
    · have hmay : out.may = some ks := by
        have hh : out.must = out.may ∧ out.missing = [] := by simpa [Flat.exact, List.isEmpty_iff] using h
        exact hh.1.symm.trans hm
      exact (part_listed_positions C parts sizes i hm hmay h hout hc he).ready
    · have ht := (posCovers_top (ps := posPull (concatPartRel sizes i) ps)
        (posPull_bounded fun p q h => h.1)).ready
      simpa only [part, hm, Bool.eq_false_iff.mpr h, Bool.not_false, ite_true, pure] using ht

private def sliceStride (c : Option Int) : Int :=
  match c with | some 0 | none => 1 | some s => s

private theorem sliceStride_ne_zero (c : Option Int) : sliceStride c ≠ 0 := by
  cases c with
  | none => decide
  | some s =>
    cases s with
    | ofNat n =>
      cases n with
      | zero => decide
      | succ n => change (Int.ofNat (n + 1)) ≠ 0; exact Int.ofNat_ne_zero.mpr (Nat.succ_ne_zero n)
    | negSucc n => simp [sliceStride]

private theorem indices_bounds (n : Nat) (a b c : Option Int) :
    let t := indices n a b c
    (0 < t.2.2 ∧ 0 ≤ t.1 ∧ t.2.1 ≤ (n : Int)) ∨
    (t.2.2 < 0 ∧ t.1 < (n : Int) ∧ -1 ≤ t.2.1) := by
  have hn : (0 : Int) ≤ n := by omega
  have hposA (x : Int) : 0 ≤ (if x < 0 then max (x + (n : Int)) 0 else min x n) := by
    split
    · exact le_max_right _ _
    · apply le_min <;> omega
  have hposB (x : Int) : (if x < 0 then max (x + (n : Int)) 0 else min x n) ≤ n := by
    split
    · apply max_le <;> omega
    · exact min_le_right _ _
  have hnegA (x : Int) : (if x < 0 then max (x + (n : Int)) (-1) else min x ((n : Int) - 1)) < (n : Int) := by
    split
    · apply max_lt <;> omega
    · exact (min_le_right _ _).trans_lt (by omega)
  have hnegB (x : Int) : -1 ≤ (if x < 0 then max (x + (n : Int)) (-1) else min x ((n : Int) - 1)) := by
    split
    · exact le_max_right _ _
    · apply le_min <;> omega
  change let t := if sliceStride c > 0 then
    ((a.map (fun x => if x < 0 then max (x + max (n : Int) 0) 0 else min x (max (n : Int) 0))).getD 0,
    (b.map (fun x => if x < 0 then max (x + max (n : Int) 0) 0 else min x (max (n : Int) 0))).getD (max (n : Int) 0),
    sliceStride c)
    else
    ((a.map (fun x => if x < 0 then max (x + max (n : Int) 0) (-1) else min x (max (n : Int) 0 - 1))).getD (max (n : Int) 0 - 1),
    (b.map (fun x => if x < 0 then max (x + max (n : Int) 0) (-1) else min x (max (n : Int) 0 - 1))).getD (-1),
    sliceStride c)
    (0 < t.2.2 ∧ 0 ≤ t.1 ∧ t.2.1 ≤ (n : Int)) ∨
    (t.2.2 < 0 ∧ t.1 < (n : Int) ∧ -1 ≤ t.2.1)
  simp only [max_eq_left hn]
  split
  · rename_i h
    refine Or.inl ⟨h, ?_, ?_⟩
    · cases a
      · exact le_rfl
      · exact hposA _
    · cases b
      · exact le_rfl
      · exact hposB _
  · rename_i h
    refine Or.inr ⟨by change sliceStride c < 0; have := sliceStride_ne_zero c; omega, ?_, ?_⟩
    · cases a
      · dsimp; omega
      · exact hnegA _
    · cases b
      · exact le_rfl
      · exact hnegB _

/-- Every in-range output index of a literal Python slice has an in-range
    input index, for either sign of the stride. -/
theorem indices_at_position {n p : Nat} {a b c : Option Int}
    (hp : (p : Int) < sliceLen n a b c) :
    let k := (indices n a b c).1 + (p : Int) * (indices n a b c).2.2
    0 ≤ k ∧ k < (n : Int) := by
  have hb := indices_bounds n a b c
  generalize ht : indices n a b c = t at hb ⊢
  obtain ⟨lo, hi, s⟩ := t
  change 0 ≤ lo + (p : Int) * s ∧ lo + (p : Int) * s < (n : Int)
  rw [sliceLen, ht] at hp
  dsimp only at hb hp
  rcases hb with ⟨hs, hlo, hhi⟩ | ⟨hs, hlo, hhi⟩
  · simp only [hs, ite_true] at hp
    have hh : (p : Int) + 1 ≤ (hi - lo + s - 1) / s := by omega
    have hh := (Int.le_ediv_iff_mul_le hs).mp hh
    rw [add_mul, one_mul] at hh
    have hs' : 0 ≤ (p : Int) * s := mul_nonneg (by omega) hs.le
    omega
  · have hs' : 0 < -s := by omega
    have hs0 : ¬ 0 < s := by omega
    simp only [hs0, ite_false] at hp
    have hh : (p : Int) + 1 ≤ (lo - hi - s - 1) / (-s) := by omega
    have hh := (Int.le_ediv_iff_mul_le hs').mp hh
    rw [add_mul, one_mul, mul_neg] at hh
    have hmul : (p : Int) * s ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by omega) hs.le
    omega
theorem PyRange.get_lt_stop_iff (r : PyRange) (hstep : 0 < r.step) {j : Nat} :
    r.get j < r.stop ↔ j < r.len := by
  refine ⟨?_, fun h => (r.get_bounds hstep h).2⟩
  intro h
  have hh : ((j : Int) + 1) * r.step ≤ r.stop - r.start + r.step - 1 := by
    unfold PyRange.get at h
    rw [add_mul, one_mul]
    omega
  have hh := (Int.le_ediv_iff_mul_le hstep).mpr hh
  unfold PyRange.len
  omega

private def RangeReads (r : PyRange) (p q : Nat) : Prop :=
  p < r.len ∧ r.get p = (q : Int)

private def anchoredRange (r : PyRange) (n : Nat) (q : Nat) : Prop :=
  ∃ k ∈ r.toList, anchor n k = some q

private theorem toList_has_index {r : PyRange} {k : Int} :
    k ∈ r.toList ↔ ∃ p < r.len, r.get p = k := by
  simp [PyRange.toList, List.mem_map, List.mem_range]

private theorem absolute_range_matches {a b s : Int} (n : Nat) (ha : 0 ≤ a) (hs : 0 < s) :
    let r : PyRange := ⟨a,b,s⟩
    let clip : PyRange := ⟨min a (n : Int), min b (n : Int), s⟩
    ∀ p q, RangeReads clip p q ↔ p < r.len ∧ anchor n (r.get p) = some q := by
  dsimp only
  intro p q
  let r : PyRange := ⟨a,b,s⟩
  let clip : PyRange := ⟨min a (n : Int), min b (n : Int),s⟩
  have h0 : 0 ≤ (p : Int) * s := mul_nonneg (by omega) hs.le
  change RangeReads clip p q ↔ p < r.len ∧ anchor n (r.get p) = some q
  have hl (h : a < (n : Int)) : clip.get p = r.get p := by simp [clip, r, PyRange.get, min_eq_left h.le]
  have hR : 0 ≤ r.get p := by change 0 ≤ a + (p : Int) * s; omega
  constructor
  · rintro ⟨hp, he⟩
    have hh := (clip.get_bounds hs hp).2
    have hcl : min a (n : Int) + (p : Int) * s < min b (n : Int) := hh
    have hana : a < (n : Int) := by
      by_contra! h
      rw [min_eq_right h] at hcl
      have := (lt_min_iff.mp hcl).2
      omega
    rw [hl hana] at hh he
    have hbound : r.get p < min b (n : Int) := hh
    exact ⟨(r.get_lt_stop_iff hs).mp (lt_min_iff.mp hbound).1,
      (anchor_pos hR).mpr ⟨by have := (lt_min_iff.mp hbound).2; omega, he⟩⟩
  · rintro ⟨hp, hq⟩
    obtain ⟨hq,he⟩ := (anchor_pos hR).mp hq
    have hget : a ≤ r.get p := by change a ≤ a + (p : Int) * s; omega
    have hana : a < (n : Int) := by omega
    have hstop : clip.get p < clip.stop := by
      rw [hl hana]
      exact lt_min (r.get_lt_stop_iff hs |>.mpr hp) (by omega)
    exact ⟨(clip.get_lt_stop_iff hs).mp hstop, (hl hana).trans he⟩

private theorem end_range_image {a b : Int} (n : Nat) (_ha : a < 0) (hb : b ≤ 0) :
    let r : PyRange := ⟨a,b,1⟩
    let clip : PyRange := ⟨max (a + (n : Int)) 0, max (b + (n : Int)) 0,1⟩
    ∀ q, (∃ p, RangeReads clip p q) ↔ anchoredRange r n q := by
  dsimp only
  intro q
  let r : PyRange := ⟨a,b,1⟩
  let clip : PyRange := ⟨max (a + (n : Int)) 0, max (b + (n : Int)) 0,1⟩
  change (∃ p, RangeReads clip p q) ↔ anchoredRange r n q
  have hs : (0 : Int) < 1 := by decide
  constructor
  · rintro ⟨p,hp,he⟩
    have hhi := (clip.get_bounds hs hp).2
    have heq : max (a + (n : Int)) 0 + (p : Int) = q := by simpa [clip,PyRange.get] using he
    have hstop : (q : Int) < max (b + (n : Int)) 0 := by simpa only [he] using hhi
    have hlt : (q : Int) < b + (n : Int) := by
      rcases lt_max_iff.mp hstop with h | h <;> omega
    have hlo := le_max_left (a + (n : Int)) (0 : Int)
    let k : Int := (q : Int) - (n : Int)
    have hq : q < n := by omega
    have hk : k < 0 := by dsimp [k]; omega
    have hka : a ≤ k := by dsimp [k]; omega
    have hkb : k < b := by dsimp [k]; omega
    let j := (k - a).toNat
    have hget : r.get j = k := by simp only [r,j,PyRange.get,mul_one]; omega
    have hlen : j < r.len := (r.get_lt_stop_iff hs).mp (by rwa [hget])
    exact ⟨k,toList_has_index.mpr ⟨j,hlen,hget⟩,(anchor_neg hk).mpr ⟨hq,by dsimp [k]; omega⟩⟩
  · rintro ⟨k,hk,hq⟩
    obtain ⟨j,hj,hget⟩ := toList_has_index.mp hk
    have ⟨hka,hkb⟩ := r.get_bounds hs hj
    rw [hget] at hka hkb
    have hneg : k < 0 := by change k < b at hkb; omega
    have heq := (anchor_neg hneg).mp hq
    have hlo : max (a + (n : Int)) 0 ≤ (q : Int) := by
      change a ≤ k at hka
      exact max_le (by omega) (by omega)
    have hhi : (q : Int) < max (b + (n : Int)) 0 := by
      change k < b at hkb
      exact lt_of_lt_of_le (by omega) (le_max_left _ _)
    let p := ((q : Int) - max (a + (n : Int)) 0).toNat
    have hget : clip.get p = q := by
      simp only [clip,p,PyRange.get,mul_one]
      omega
    exact ⟨p,(clip.get_lt_stop_iff hs).mp (by rwa [hget]),hget⟩
private theorem selected_cases {a b c : Bound} {r : PyRange} (h : selected a b c = some r) :
    ∃ a₀ b₀ c₀ : Option Int, a.lit? = some a₀ ∧ b.lit? = some b₀ ∧ c.lit? = some c₀ ∧
    ((∃ t, b₀ = some t ∧ 0 ≤ a₀.getD 0 ∧ 0 ≤ t ∧ 0 < c₀.getD 1 ∧
        r = ⟨a₀.getD 0, t, c₀.getD 1⟩) ∨
     (∃ t, a₀ = some t ∧ t < 0 ∧ (∀ b, b₀ = some b → b < 0) ∧ c₀.getD 1 = 1 ∧
        r = ⟨t, b₀.getD 0, 1⟩)) := by
  unfold selected at h
  cases ha : a.lit? with
  | none => simp [ha, bind] at h
  | some start =>
    cases hb : b.lit? with
    | none => simp [ha, hb, bind] at h
    | some stop =>
      cases hc : c.lit? with
      | none => simp [ha, hb, hc, bind] at h
      | some step =>
        refine ⟨start,stop,step,rfl,rfl,rfl,?_⟩
        simp only [ha,hb,hc,bind,Option.bind_some] at h
        cases stop with
        | none =>
          change (if step.getD 1 == 1 && start.any (· < 0)
            then some ⟨start.getD 0, 0, 1⟩ else none) = some r at h
          split at h
          · rename_i htest
            have hh : step.getD 1 = 1 ∧ start.any (· < 0) = true := by
              simpa only [Bool.and_eq_true, beq_iff_eq] using htest
            obtain ⟨x, hx, hlt⟩ := (Option.any_eq_true _ _).mp hh.2
            exact Or.inr ⟨x,hx,of_decide_eq_true hlt,by simp,hh.1,by simpa [hx] using (Option.some.inj h).symm⟩
          · contradiction
        | some stop =>
          change (if step.getD 1 > 0 && start.all (0 ≤ ·) && 0 ≤ stop
              then some ⟨start.getD 0, stop, step.getD 1⟩
            else if step.getD 1 == 1 && start.any (· < 0) && stop < 0
              then some ⟨start.getD 0, stop, 1⟩ else none) = some r at h
          split at h
          · rename_i htest
            have hh : (0 < step.getD 1 ∧ start.all (0 ≤ ·) = true) ∧ 0 ≤ stop := by
              simpa only [Bool.and_eq_true, decide_eq_true_eq] using htest
            have h0 : 0 ≤ start.getD 0 := by
              cases start with
              | none => exact le_rfl
              | some x => simpa using hh.1.2
            exact Or.inl ⟨stop,rfl,h0,hh.2,hh.1.1,(Option.some.inj h).symm⟩
          · split at h
            · rename_i htest
              have hh : (step.getD 1 = 1 ∧ start.any (· < 0) = true) ∧ stop < 0 := by
                simpa only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] using htest
              obtain ⟨x, hx, hlt⟩ := (Option.any_eq_true _ _).mp hh.1.2
              exact Or.inr ⟨x,hx,of_decide_eq_true hlt,
                fun y hy => Option.some.inj hy ▸ hh.2,hh.1.1,by simpa [hx] using (Option.some.inj h).symm⟩
            · contradiction

private theorem sliceStride_of_pos {c : Option Int} (h : 0 < c.getD 1) :
    sliceStride c = c.getD 1 := by
  cases c with
  | none => rfl
  | some s =>
    cases s with
    | ofNat n =>
      cases n with
      | zero => simp at h
      | succ _ => rfl
    | negSucc _ => rfl

private theorem abs_indices (n : Nat) (a c : Option Int) (b : Int)
    (ha : 0 ≤ a.getD 0) (hb : 0 ≤ b) (hs : 0 < c.getD 1) :
    indices n a (some b) c = (min (a.getD 0) (n : Int), min b (n : Int), c.getD 1) := by
  have hn : (0 : Int) ≤ n := by omega
  have h : sliceStride c = c.getD 1 := sliceStride_of_pos hs
  unfold indices
  change
    (if sliceStride c > 0 then _ else _) = _
  rw [h, ite_eq_left hs, max_eq_left hn]
  cases a with
  | none => simp [not_lt.mpr hb]; exact h
  | some a => simp [not_lt.mpr (show 0 ≤ a from ha), not_lt.mpr hb]; exact h

private theorem end_indices (n : Nat) (a : Int) (b c : Option Int)
    (ha : a < 0) (hb : ∀ t, b = some t → t < 0) (hc : c.getD 1 = 1) :
    indices n (some a) b c = (max (a + (n : Int)) 0, max (b.getD 0 + (n : Int)) 0, 1) := by
  have hn : (0 : Int) ≤ n := by omega
  have h : sliceStride c = 1 := (sliceStride_of_pos (by rw [hc]; decide)).trans hc
  unfold indices
  change (if sliceStride c > 0 then _ else _) = _
  rw [h, ite_eq_left (by decide : (0 : Int) < 1), max_eq_left hn]
  cases b with
  | none => simp [ha]; exact h
  | some b => simp [ha, hb b rfl]; exact h

private theorem reads_range_of_indices {a b c : Option Int} {n nOut : Nat}
    {R : Nat → Nat → Prop} {r : PyRange} (hr : 0 < r.step)
    (he : indices n a b c = (r.start,r.stop,r.step))
    (hR : (nOut : Int) = sliceLen n a b c ∧
      ∀ p < nOut, ∀ q, R p q ↔ (q : Int) = (indices n a b c).1 + (p : Int) * (indices n a b c).2.2) :
    nOut = r.len ∧ ∀ p q, (p < nOut ∧ R p q) ↔ RangeReads r p q := by
  have hlen : nOut = r.len := by
    have hh := hR.1
    rw [sliceLen, he] at hh
    simp only [hr, ite_true] at hh
    unfold PyRange.len
    omega
  refine ⟨hlen, fun p q => ?_⟩
  constructor
  · intro ⟨hp,hq⟩
    exact ⟨hlen ▸ hp, by simpa only [he, PyRange.get] using ((hR.2 p hp q).mp hq).symm⟩
  · intro ⟨hp,hq⟩
    have hp' : p < nOut := hlen.symm ▸ hp
    exact ⟨hp',(hR.2 p hp' q).mpr (by simpa only [he, PyRange.get] using hq.symm)⟩

/-- A selected slice denotes all its anchored positions that fit the input.
    For start-relative ranges the output index is the range index itself. -/
theorem selected_relation {a b c : Bound} {r : PyRange} {ns : List Nat} {n nOut : Nat}
    {R : Nat → Nat → Prop} (hsel : selected a b c = some r) (hR : Rel.Pos (.slice a b c) ns n nOut R) :
    (∀ q, (∃ p < nOut, R p q) ↔ anchoredRange r n q) ∧
    (0 ≤ r.start → ∀ p q, (p < nOut ∧ R p q) ↔ p < r.len ∧ anchor n (r.get p) = some q) := by
  obtain ⟨a₀,b₀,c₀,ha,hb,hc,h⟩ := selected_cases hsel
  have hpos : (nOut : Int) = sliceLen n a₀ b₀ c₀ ∧
      ∀ p < nOut, ∀ q, R p q ↔ (q : Int) = (indices n a₀ b₀ c₀).1 + (p : Int) * (indices n a₀ b₀ c₀).2.2 := by
    simpa only [Rel.Pos, ha, hb, hc] using hR
  rcases h with ⟨t,rfl,h₀,ht,hs,rfl⟩ | ⟨t,rfl,h₀,hb₀,hs,rfl⟩
  · have hh := (reads_range_of_indices (r := ⟨min (a₀.getD 0) n, min t n, c₀.getD 1⟩) hs (abs_indices n a₀ c₀ t h₀ ht hs) hpos).2
    have hn (p q : Nat) := (hh p q).trans (absolute_range_matches n h₀ hs p q)
    refine ⟨fun q => ?_, fun _ => hn⟩
    constructor
    · rintro ⟨p,hp,hq⟩
      obtain ⟨hp',ha⟩ := (hn p q).mp ⟨hp,hq⟩
      exact ⟨_,toList_has_index.mpr ⟨p,hp',rfl⟩,ha⟩
    · rintro ⟨k,hk,hq⟩
      obtain ⟨p,hp,rfl⟩ := toList_has_index.mp hk
      obtain ⟨hp',hR⟩ := (hn p q).mpr ⟨hp,hq⟩
      exact ⟨p,hp',hR⟩
  · have hb' : b₀.getD 0 ≤ 0 := by
      cases h : b₀ with
      | none => exact le_rfl
      | some x => exact (hb₀ x h).le
    have hi := end_indices n t b₀ c₀ h₀ hb₀ hs
    have hh := (reads_range_of_indices (r := ⟨max (t + (n : Int)) 0, max (b₀.getD 0 + (n : Int)) 0, 1⟩) (by decide : (0 : Int) < 1) hi hpos).2
    refine ⟨fun q => ?_, fun h => (not_le.mpr h₀ h).elim⟩
    exact (exists_congr (fun p => hh p q)).trans (end_range_image n h₀ hb' q)

private theorem anchored_pos_record {n : Nat} {ps : Set Nat} {ks : List Int} {flag : Bool}
    (h : ∀ q, q ∈ ps ↔ ∃ k ∈ ks, anchor n k = some q)
    (he : flag = true → ps.Nonempty) :
    PosCovers ⟨some (norm ks), some (norm ks), flag, [], []⟩ n ps := by
  refine ⟨?_, ?_, fun h _ => he h⟩
  · intro q hq
    obtain ⟨k,hk,ha⟩ := (h q).mp hq
    exact ⟨anchor_bound ha, fun l hl => ⟨k,Option.some.inj hl ▸ norm_mem.mpr hk,ha⟩⟩
  · intro q hq
    obtain ⟨k,hk,ha⟩ := hq.2
    exact (h q).mpr ⟨k,norm_mem.mp hk,ha⟩

private theorem anchored_exactly {n : Nat} {ps : Set Nat} {ks : List Int}
    (h : ∀ q, q ∈ ps ↔ ∃ k ∈ ks, anchor n k = some q)
    (he : ∀ k ∈ ks, ∃ q, anchor n k = some q) :
    PosCovers (exactly (some ks)) n ps := by
  cases ks with
  | nil =>
    have h0 : ps = ∅ := by ext q; simp [h q]
    simpa [exactly, h0] using posCovers_none n
  | cons k ks =>
    exact anchored_pos_record h (fun _ =>
      (he k List.mem_cons_self).elim fun q hq => ⟨q,(h q).mpr ⟨k,List.mem_cons_self,hq⟩⟩)

private def rangeClipped (r : PyRange) (n : Nat) : List Int :=
  let m := min n r.len
  if 0 ≤ r.start then (List.range m).map r.get
  else if n = 0 then [] else (List.range m).map fun j => r.get (r.len - m + j)

private theorem clipped_mem_range {r : PyRange} {n : Nat} {k : Int}
    (hk : k ∈ rangeClipped r n) : k ∈ r.toList := by
  unfold rangeClipped at hk
  split at hk
  · obtain ⟨j,hj,hget⟩ := List.mem_map.mp hk
    exact toList_has_index.mpr ⟨j,lt_of_lt_of_le (List.mem_range.mp hj) (min_le_right _ _),hget⟩
  · split at hk
    · simp at hk
    · obtain ⟨j,hj,hget⟩ := List.mem_map.mp hk
      have hh := List.mem_range.mp hj
      have hm : min n r.len ≤ r.len := min_le_right _ _
      exact toList_has_index.mpr ⟨_,by omega,hget⟩

private theorem range_mem_clipped {r : PyRange} {n q : Nat} {k : Int}
    (hr : (0 ≤ r.start ∧ 0 < r.step) ∨ (r.start < 0 ∧ r.stop ≤ 0 ∧ r.step = 1))
    (hk : k ∈ r.toList) (ha : anchor n k = some q) : k ∈ rangeClipped r n := by
  obtain ⟨j,hj,hget⟩ := toList_has_index.mp hk
  unfold rangeClipped
  rcases hr with ⟨hstart,hstep⟩ | ⟨hstart,hstop,hstep⟩
  · simp only [hstart, ite_true]
    have hm : (j : Int) ≤ (j : Int) * r.step := by
      have hs : 1 ≤ r.step := by omega
      simpa only [mul_one] using mul_le_mul_of_nonneg_left hs (by omega : (0 : Int) ≤ j)
    have hget' : r.start + (j : Int) * r.step = k := hget
    have hk0 : 0 ≤ k := by omega
    obtain ⟨hn,hq⟩ := (anchor_pos hk0).mp ha
    exact List.mem_map.mpr ⟨j,List.mem_range.mpr (lt_min (by omega) hj),hget⟩
  · have hnot : ¬ 0 ≤ r.start := by omega
    have hn : n ≠ 0 := by have := anchor_bound ha; omega
    simp only [hnot, hn, ite_false]
    have hget' : r.start + (j : Int) = k := by simpa [PyRange.get,hstep] using hget
    have hlt : k < r.stop := by rw [← hget]; exact (r.get_bounds (by omega) hj).2
    have hkneg : k < 0 := by omega
    have hvalid := ((anchor_neg hkneg).mp ha).2
    have hdiff : 0 ≤ r.stop - r.start := by omega
    have hlen : r.len = (r.stop - r.start).toNat := by simp [PyRange.len,hstep,max_eq_right hdiff]
    have hh : ((r.len : Nat) : Int) = r.stop - r.start := by rw [hlen, Int.toNat_of_nonneg hdiff]
    let m := min n r.len
    have hm : r.len - m ≤ j := by dsimp [m]; omega
    have hm' : r.len - m + (j - (r.len - m)) = j := by omega
    exact List.mem_map.mpr ⟨j - (r.len - m), List.mem_range.mpr (by dsimp [m] at *; omega),by rwa [hm']⟩

private theorem anchored_filter {r : PyRange} {n q : Nat}
    (hr : (0 ≤ r.start ∧ 0 < r.step) ∨ (r.start < 0 ∧ r.stop ≤ 0 ∧ r.step = 1)) :
    let kept := (rangeClipped r n).filter (fun k : Int => -(n : Int) ≤ k && k < (n : Int))
    anchoredRange r n q ↔ ∃ k ∈ kept, anchor n k = some q := by
  dsimp only
  constructor
  · rintro ⟨k,hk,ha⟩
    obtain ⟨h0,h1,_⟩ := anchor_mod.mp ha
    exact ⟨k,List.mem_filter.mpr ⟨range_mem_clipped hr hk ha,by simp [h0,h1]⟩,ha⟩
  · rintro ⟨k,hk,ha⟩
    exact ⟨k,clipped_mem_range (List.mem_filter.mp hk).1,ha⟩

private theorem slice_whole_anchors {out : Flat} {ps : Set Nat} {R : Nat → Nat → Prop}
    {r : PyRange} {n nOut : Nat} (hout : PosCovers out nOut ps) (hm : out.must = none)
    (hmis : out.missing = []) (hb : ∀ p q, R p q → p < nOut)
    (himg : ∀ q, (∃ p < nOut, R p q) ↔ anchoredRange r n q) :
    ∀ q, q ∈ posPull R ps ↔ anchoredRange r n q := by
  intro q
  exact (show q ∈ posPull R ps ↔ ∃ p < nOut, R p q from by
    constructor
    · rintro ⟨p,hp,hR⟩
      exact ⟨p,hb p q hR,hR⟩
    · rintro ⟨p,hp,hR⟩
      exact ⟨p,hout.lower p ⟨hp,by simp [hm,hmis]⟩,hR⟩).trans (himg q)

private theorem slice_whole_fixed_picks {out : Flat} {ps : Set Nat} {R : Nat → Nat → Prop}
    {r : PyRange} {n nOut : Nat} (hout : PosCovers out nOut ps) (hm : out.must = none)
    (hmis : out.missing = []) (hb : ∀ p q, R p q → p < nOut)
    (himg : ∀ q, (∃ p < nOut, R p q) ↔ anchoredRange r n q)
    (hr : (0 ≤ r.start ∧ 0 < r.step) ∨ (r.start < 0 ∧ r.stop ≤ 0 ∧ r.step = 1)) :
    PosCovers (exactly (some ((rangeClipped r n).filter (fun k : Int => -(n : Int) ≤ k && k < (n : Int)))))
      n (posPull R ps) := by
  apply anchored_exactly
  · intro q
    exact (slice_whole_anchors hout hm hmis hb himg q).trans (anchored_filter hr)
  · intro k hk
    have hh : -(n : Int) ≤ k ∧ k < (n : Int) := by
      simpa only [Bool.and_eq_true, decide_eq_true_eq] using (List.mem_filter.mp hk).2
    exact ⟨(k % (n : Int)).toNat, anchor_mod.mpr ⟨hh.1,hh.2,rfl⟩⟩
private theorem slice_rel_total {a b c : Bound} {ns : List Nat} {n nOut : Nat} {R : Nat → Nat → Prop}
    (h : Rel.Pos (.slice a b c) ns n nOut R) : ∀ p < nOut, ∃ q, R p q := by
  intro p hp
  have finish (hf : Functional nOut R) : ∃ q, R p q := by
    obtain ⟨q,hq,_⟩ := hf p hp
    exact ⟨q,hq⟩
  cases ha : a.lit? with
  | none => exact finish (by simpa only [Rel.Pos, ha] using h)
  | some a' =>
    cases hb : b.lit? with
    | none => exact finish (by simpa only [Rel.Pos, ha, hb] using h)
    | some b' =>
      cases hc : c.lit? with
      | none => exact finish (by simpa only [Rel.Pos, ha, hb, hc] using h)
      | some c' =>
        simp only [Rel.Pos, ha, hb, hc] at h
        have hpp : (p : Int) < sliceLen n a' b' c' := by rw [← h.1]; omega
        have he := (indices_at_position hpp).1
        exact ⟨_,(h.2 p hp _).mpr (Int.toNat_of_nonneg he)⟩

private def pickListed (r : PyRange) (must : List Int) : List Int :=
  must.filterMap fun k => if k < (r.len : Int) then some (r.get k.toNat) else none

private theorem listed_picks_positions {out : Flat} {r : PyRange} {ps : Set Nat} {R : Nat → Nat → Prop}
    {n nOut : Nat} {must : List Int} (hout : PosCovers out nOut ps) (hu : out.unread = false)
    (hm : out.must = some must) (hy : out.may = some must)
    (hks : ∀ k ∈ must, 0 ≤ k)
    (hstart : 0 ≤ r.start ∨ r.len = 0)
    (hrel : ∀ p < nOut, ∃ q, R p q)
    (hb : ∀ p q, R p q → p < nOut)
    (hwhole : ∀ q, (∃ p < nOut, R p q) ↔ anchoredRange r n q)
    (hmap : 0 ≤ r.start → ∀ p q, (p < nOut ∧ R p q) ↔ p < r.len ∧ anchor n (r.get p) = some q) :
    let flag := out.anyRead && !(norm (pickListed r must)).isEmpty
    PosCovers ⟨some (norm (pickListed r must)), some (norm (pickListed r must)), flag, [], []⟩ n (posPull R ps) := by
  dsimp only
  apply anchored_pos_record
  · intro q
    rcases hstart with hstart | hlen
    · constructor
      · rintro ⟨p,hp,hR⟩
        obtain ⟨k,hk,hkp⟩ := (hout.upper _ hp).2 must hy
        obtain ⟨_, he⟩ := (anchor_pos (hks k hk)).mp hkp
        have hpt : k.toNat = p := by omega
        obtain ⟨hp',ha⟩ := (hmap hstart p q).mp ⟨hb p q hR,hR⟩
        refine ⟨r.get p,List.mem_filterMap.mpr ⟨k,hk,?_⟩,ha⟩
        have hl : k < (r.len : Int) := by omega
        simp [hl,hpt]
      · rintro ⟨a,ha,haq⟩
        obtain ⟨k,hk,h⟩ := List.mem_filterMap.mp ha
        change (if k < (r.len : Int) then some (r.get k.toNat) else none) = some a at h
        split at h
        · rename_i hlen
          cases h
          have h0 := hks k hk
          have hlt : k.toNat < r.len := by omega
          obtain ⟨hp,hq⟩ := (hmap hstart k.toNat q).mpr ⟨hlt,haq⟩
          refine ⟨k.toNat,hout.lower _ ⟨hp,?_⟩,hq⟩
          rw [hm]
          exact ⟨k,hk,(anchor_pos h0).mpr ⟨hp,by omega⟩⟩
        · contradiction
    · constructor
      · rintro ⟨p,_,hq⟩
        obtain ⟨a,ha,_⟩ := (hwhole q).mp ⟨p,hb p q hq,hq⟩
        simp [PyRange.toList,hlen] at ha
      · rintro ⟨a,ha,_⟩
        obtain ⟨k,hk,h⟩ := List.mem_filterMap.mp ha
        have h0 := hks k hk
        simp [hlen,not_lt.mpr h0] at h
  · intro ha
    have hc : out.anyRead = true := by
      exact (show out.anyRead = true ∧ (!(norm (pickListed r must)).isEmpty) = true from
        by simpa only [Bool.and_eq_true] using ha).1
    exact posPull_nonempty (hout.nonempty hc hu) fun p hp => hrel p (hout.upper _ hp).1

private theorem slice_whole_unknown_picks (C : Cmp Id) (extent : Span)
    {out : Flat} {r : PyRange} {ps : Set Nat} {R : Nat → Nat → Prop} {n nOut : Nat}
    (hout : PosCovers out nOut ps) (hm : out.must = none) (hmis : out.missing = [])
    (hb : ∀ p q, R p q → p < nOut ∧ q < n)
    (himg : ∀ q, (∃ p < nOut, R p q) ↔ anchoredRange r n q)
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int)) :
    let some_ : Bool := exists_ C (if r.len == 0 then [] else [r.get 0, r.get (r.len - 1)]) extent
    PosCovers (if r.len > maxListed.toNat then if some_ then SOME else TOP
      else ⟨some (norm r.toList), some (norm r.toList), some_, [], []⟩ : Flat) n (posPull R ps) := by
  dsimp only
  have hall := slice_whole_anchors hout hm hmis (fun p q h => (hb p q h).1) himg
  have ex (h : exists_ C (if r.len == 0 then [] else [r.get 0, r.get (r.len - 1)]) extent = true) :
      (posPull R ps).Nonempty := by
    obtain ⟨a,ha,q,_,hq⟩ := exists_has_anchor C extent _ hCmp h
    by_cases hz : r.len = 0
    · simp [hz] at ha
    · simp only [beq_iff_eq,hz,ite_false,List.mem_cons,List.not_mem_nil,or_false] at ha
      refine ⟨q,(hall q).mpr ⟨a,toList_has_index.mpr ?_,hq⟩⟩
      rcases ha with rfl | rfl
      · exact ⟨0,by omega,rfl⟩
      · exact ⟨r.len-1,by omega,rfl⟩
  split
  · by_cases hs : exists_ C (if r.len == 0 then [] else [r.get 0, r.get (r.len - 1)]) extent = true
    · simpa only [hs, ite_true] using posCovers_some
        (posPull_bounded (ps := ps) fun p q h => (hb p q h).2) (ex hs)
    · simpa only [hs, Bool.false_eq_true, ite_false] using posCovers_top (posPull_bounded (ps := ps) fun p q h => (hb p q h).2)
  · exact anchored_pos_record hall ex

/-- All selected-range and conservative branches of the slice transfer. -/
theorem sliced_picks_positions (C : Cmp Id) (a b c : Bound) (extent : Span)
    {out : Flat} {ps : Set Nat} {R : Nat → Nat → Prop} {ns : List Nat} {n nOut : Nat}
    (hout : PosCovers out nOut ps) (hu : out.unread = false)
    (hR : Rel.Pos (.slice a b c) ns n nOut R)
    (hb : ∀ p q, R p q → p < nOut ∧ q < n)
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int))
    (hEx : ∀ v, extent.exact = some v → v = (n : Int)) :
    PosCovers (sliced.picks C a b c out extent) n (posPull R ps) := by
  have htotal := slice_rel_total hR
  have hfall := posCovers_fallback hout hu htotal (fun p q h => (hb p q h).2)
  cases hs : selected a b c with
  | none => simpa only [sliced.picks, hs, pure] using hfall
  | some r =>
    by_cases hex : out.exact = true
    · simp only [sliced.picks, hs, hex, Bool.not_true, Bool.false_eq_true, ite_false]
      have ⟨hmay,hmis⟩ : out.must = out.may ∧ out.missing = [] := by simpa [Flat.exact, List.isEmpty_iff] using hex
      obtain ⟨hwhole,hmap⟩ := selected_relation hs hR
      have hr := selected_range hs
      cases hm : out.must with
      | none =>
        cases hE : extent.exact with
        | none =>
          simp only [bind,pure]
          exact slice_whole_unknown_picks C extent hout hm hmis hb hwhole hCmp
        | some ex =>
          rw [hEx ex hE]
          simpa only [rangeClipped, Int.toNat_natCast, beq_iff_eq, Int.ofNat_eq_zero, ge_iff_le, pure] using
            slice_whole_fixed_picks hout hm hmis (fun p q h => (hb p q h).1) hwhole
              (hr.elim (fun h => Or.inl ⟨h.1,h.2.2⟩) Or.inr)
      | some must =>
        change PosCovers (if (must.any (· < 0)) || r.len > 0 && r.start < 0 then
            (if out.anyRead then SOME else TOP)
          else ⟨some (norm (pickListed r must)), some (norm (pickListed r must)),
            out.anyRead && !(norm (pickListed r must)).isEmpty, [], []⟩) n (posPull R ps)
        split
        · exact hfall
        · rename_i h
          have hh : ¬ (∃ k ∈ must, k < 0) ∧ ¬ (0 < r.len ∧ r.start < 0) := by
            simpa only [Bool.or_eq_true, Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq, not_or] using h
          have hks : ∀ k ∈ must, 0 ≤ k := fun k hk => le_of_not_gt (fun h => hh.1 ⟨k,hk,h⟩)
          have hstart : 0 ≤ r.start ∨ r.len = 0 := by
            by_contra! h
            exact hh.2 ⟨by omega,h.1⟩
          exact listed_picks_positions hout hu hm (hmay.symm.trans hm) hks hstart htotal
            (fun p q h => (hb p q h).1) hwhole hmap
    · simpa only [sliced.picks, hs, Bool.eq_false_iff.mpr hex, Bool.not_false, ite_true, pure] using hfall

deriving instance ReflBEq, LawfulBEq for Bound

private theorem suffix_indices (n k : Nat) (a c : Option Int) (ha : a.getD 0 = (k : Int))
    (hc : c.getD 1 = 1) : indices n a none c = (min (k : Int) n, (n : Int), 1) := by
  have hn : (0 : Int) ≤ n := by omega
  have h : sliceStride c = 1 := (sliceStride_of_pos (by rw [hc]; decide)).trans hc
  unfold indices
  change (if sliceStride c > 0 then _ else _) = _
  rw [h, ite_eq_left (by decide : (0 : Int) < 1), max_eq_left hn]
  cases a with
  | none =>
    have hh : (0 : Int) = (k : Int) := ha
    have hk : k = 0 := by omega
    subst k
    simp
    exact h
  | some a =>
    have hka : a = (k : Int) := ha
    subst a
    simp
    exact h

private theorem suffix_relation {n nOut k : Nat} {a c : Option Int} {R : Nat → Nat → Prop}
    (ha : a.getD 0 = (k : Int)) (hc : c.getD 1 = 1)
    (hR : (nOut : Int) = sliceLen n a none c ∧
      ∀ p < nOut, ∀ q, R p q ↔ (q : Int) = (indices n a none c).1 + (p : Int) * (indices n a none c).2.2) :
    nOut = n - k ∧ ∀ p < nOut, ∀ q, R p q ↔ sliceShiftRel k p q := by
  have hi := suffix_indices n k a c ha hc
  have hl := hR.1
  rw [sliceLen, hi] at hl
  simp at hl
  have hlen : nOut = n - k := by omega
  refine ⟨hlen, fun p hp q => ?_⟩
  have hh : k ≤ n := by omega
  have hr := hR.2 p hp q
  rw [hi] at hr
  have hhi : min (k : Int) (n : Int) = (k : Int) := min_eq_left (by omega)
  simp only [hhi, mul_one] at hr
  unfold sliceShiftRel
  exact hr.trans ⟨by omega, by omega⟩

private theorem suffix_case {R : Nat → Nat → Prop} {ns : List Nat} {n nOut k : Nat}
    {a c : Bound} {start step : Option Int}
    (ha : a.lit? = some start) (hc : c.lit? = some step)
    (hstart : start.getD 0 = (k : Int)) (hstep : step.getD 1 = 1)
    (hR : Rel.Pos (.slice a .none c) ns n nOut R) :
    nOut = n - k ∧ ∀ p < nOut, ∀ q, R p q ↔ sliceShiftRel k p q := by
  apply suffix_relation hstart hstep
  simpa only [Rel.Pos, ha, hc, show Bound.lit? .none = some none from rfl] using hR

private theorem sliceIdentity_positions {R : Nat → Nat → Prop} {ns : List Nat} {n nOut : Nat}
    {a : Bound} {start : Option Int} {out : Flat} {ps : Set Nat}
    (ha : a.lit? = some start) (hstart : start.getD 0 = 0)
    (hR : Rel.Pos (.slice a .none .none) ns n nOut R)
    (hout : PosCovers out nOut ps) : PosCovers out n (posPull R ps) := by
  obtain ⟨he,hr⟩ := suffix_case (k := 0) ha (rfl : Bound.lit? .none = some none) hstart rfl hR
  simp only [Nat.sub_zero] at he
  subst nOut
  have hr' : ∀ p < n, ∀ q, R p q ↔ q = p := by simpa [sliceShiftRel] using hr
  rw [posPull_eq_on_positions (fun p hp => (hout.upper p hp).1) hr', diagonal_pull]
  exact hout

/-- Literal fast-path slices and selected-range slices together cover every
    slice case, including nonliteral bounds. -/
theorem sliced_positions (C : Cmp Id) (a b c : Bound) (extent : Span)
    {out : Flat} {ps : Set Nat} {R : Nat → Nat → Prop} {ns : List Nat} {n nOut : Nat}
    (hout : PosCovers out nOut ps) (hu : out.unread = false)
    (hR : Rel.Pos (.slice a b c) ns n nOut R)
    (hb : ∀ p q, R p q → p < nOut ∧ q < n)
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int))
    (hEx : ∀ v, extent.exact = some v → v = (n : Int)) :
    PosCovers (sliced C a b c out extent) n (posPull R ps) := by
  have hfast (k : Nat) {c : Bound} {step : Option Int}
      (hc : c.lit? = some step) (hs : step.getD 1 = 1) (hs' : c = .none ∨ c = .lit 1)
      (hk : 0 < k) (hm : (k : Int) ≤ maxListed)
      (hR : Rel.Pos (.slice (.lit (k : Int)) .none c) ns n nOut R) :
      PosCovers (sliced C (.lit (k : Int)) .none c out extent) n (posPull R ps) := by
    obtain ⟨hl, hr⟩ := suffix_case
      (rfl : Bound.lit? (.lit (k : Int)) = some (some (k : Int))) hc rfl hs hR
    rw [posPull_eq_on_positions (fun p hp => (hout.upper p hp).1) hr]
    exact sliced_from_positions C extent hk hm hs' (hl ▸ hout) hu hCmp hEx
  by_cases h1 : ∃ k, a = .lit k ∧ b = .none ∧ c = .none
  · obtain ⟨k,rfl,rfl,rfl⟩ := h1
    by_cases hz : k = 0
    · subst k
      have hh : (sliced C (.lit 0) .none .none out extent : Flat) = out := rfl
      rw [hh]
      exact sliceIdentity_positions (rfl : Bound.lit? (.lit 0) = some (some 0)) rfl hR hout
    · by_cases hf : 0 < k ∧ k ≤ maxListed
      · have hk : (k.toNat : Int) = k := Int.toNat_of_nonneg hf.1.le
        exact hk ▸ hfast k.toNat (rfl : Bound.lit? .none = some none) rfl (Or.inl rfl)
          (by omega) (by omega) (hk.symm ▸ hR)
      · rw [sliced.eq_1]
        simpa [beq_iff_eq, hz, hf] using sliced_picks_positions C (.lit k) .none .none extent hout hu hR hb hCmp hEx
  · by_cases h2 : ∃ k, a = .lit k ∧ b = .none ∧ c = .lit 1
    · obtain ⟨k,rfl,rfl,rfl⟩ := h2
      by_cases hf : 0 < k ∧ k ≤ maxListed
      · have hk : (k.toNat : Int) = k := Int.toNat_of_nonneg hf.1.le
        exact hk ▸ hfast k.toNat (rfl : Bound.lit? (.lit 1) = some (some 1)) rfl (Or.inr rfl)
          (by omega) (by omega) (hk.symm ▸ hR)
      · rw [sliced.eq_2]
        simpa [beq_iff_eq, hf] using sliced_picks_positions C (.lit k) .none (.lit 1) extent hout hu hR hb hCmp hEx
    · rw [sliced.eq_3 _ _ _ _ _ _ (fun k h1' h2' h3' => h1 ⟨k,h1',h2',h3'⟩)
        (fun k h1' h2' h3' => h2 ⟨k,h1',h2',h3'⟩)]
      split
      · rename_i h
        have hcases : ((a = .none ∨ a = .lit 0) ∧ b = .none) ∧ c = .none := by
          simpa only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] using h
        obtain ⟨⟨ha,hb⟩,hc⟩ := hcases
        subst b
        subst c
        rcases ha with rfl | rfl
        · exact sliceIdentity_positions (rfl : Bound.lit? .none = some none) rfl hR hout
        · exact sliceIdentity_positions (rfl : Bound.lit? (.lit 0) = some (some 0)) rfl hR hout
      · exact sliced_picks_positions C a b c extent hout hu hR hb hCmp hEx

deriving instance ReflBEq, LawfulBEq for Rel

private theorem top_ready {R : Nat → Nat → Prop} {n : Nat} {ps : Set Nat}
    (hb : ∀ p q, R p q → q < n) : PosReady TOP n (posPull R ps) :=
  (posCovers_top (posPull_bounded hb)).ready

private theorem positions_empty_ready {r : Flat} {ps : Set Nat}
    (hp : ps = ∅) (hr : r.must.isSome → r.anyRead = false) : PosReady r 0 ps := by
  refine ⟨?_, ?_, ?_⟩
  · simp [hp]
  · intro p h
    have := h.1
    omega
  · intro hs ha _
    rw [hr hs] at ha
    contradiction

private theorem broadcast_record {ps : Set Nat} {R : Nat → Nat → Prop} {out : Flat} {n nOut : Nat}
    (hout : PosCovers out nOut ps) (hu : out.unread = false) (hb : Broadcast n nOut R) (hn : ∀ p q, R p q → q < n) :
    PosReady (if out.anyRead then ALL else TOP) n (posPull R ps) := by
  obtain ⟨rfl,hR⟩ := hb
  by_cases hf : out.anyRead = true
  · simp only [hf, ite_true]
    apply PosCovers.ready
    refine posCovers_all (fun q => ?_) (by decide)
    constructor
    · rintro ⟨p,hp,h⟩
      have := (hR p (hout.upper p hp).1 q).mp h
      omega
    · intro h
      obtain ⟨p,hp⟩ := hout.nonempty hf hu
      exact ⟨p,hp,(hR p (hout.upper p hp).1 q).mpr (by omega)⟩
  · simpa only [hf, Bool.false_eq_true, ite_false] using
      (top_ready (ps := ps) hn)

private theorem positions_gather_family (C : Cmp Id) (mp : Map) (out : Flat)
    (extent outExtent : Span) (parts : List Span) (alone : Bool)
    {ps : Set Nat} {R : Nat → Nat → Prop} {n nOut : Nat}
    (hr : mp.rel = .gather ∨ mp.rel = .block ∨ mp.rel = .permute ∨ mp.rel = .regroup ∨ ∃ b, mp.rel = .window b)
    (hfree : (extent == .free) = false) (hd : mp.detached = false) (hu : out.unread = false)
    (hout : PosCovers out nOut ps) (htotal : ∀ p < nOut, ∃ q, R p q)
    (hb : ∀ p q, R p q → p < nOut ∧ q < n)
    (honto : (mp.rel = .permute ∨ mp.rel = .regroup ∨ mp.rel = .window true) → Onto n nOut R) :
    PosReady (positions C mp out extent outExtent parts alone) n (posPull R ps) := by
  have fall := (posCovers_fallback hout hu htotal (fun p q h => (hb p q h).2)).ready
  have hfull (ho : mp.rel = .permute ∨ mp.rel = .regroup ∨ mp.rel = .window true) :
      PosReady (positions C mp out extent outExtent parts alone) n (posPull R ps) := by
    by_cases hw : out.must = none ∧ out.missing = []
    · by_cases hn : 0 < n
      · exact (positions_onto C extent outExtent parts alone ho hfree hd hu hw.1 hw.2 hn hout
          (honto ho) (fun p q h => (hb p q h).2)).ready
      · have : n = 0 := by omega
        subst n
        have hempty : posPull R ps = ∅ := by
          apply Set.eq_empty_iff_forall_notMem.mpr
          rintro q ⟨p,_,hq⟩
          have := (hb p q hq).2
          omega
        have hwrite : positions C mp out extent outExtent parts alone = ALL := by
          rcases ho with h | h | h <;> simp [positions, h, hfree, hd, hu, hw.1, hw.2, pure]
        rw [hwrite]
        exact positions_empty_ready hempty (by simp [ALL])
    · have hwrite : positions C mp out extent outExtent parts alone = if out.anyRead then SOME else TOP := by
        rcases ho with h | h | h <;> simp [positions,h,hfree,hd,hu,hw,pure,List.isEmpty_iff]
      exact hwrite ▸ fall
  rcases hr with h | h | h | h | ⟨b,h⟩
  · exact (positions_gather_block C extent outExtent parts alone (Or.inl h) hfree hd hu hout htotal
      (fun p q h => (hb p q h).2)).ready
  · exact (positions_gather_block C extent outExtent parts alone (Or.inr h) hfree hd hu hout htotal
      (fun p q h => (hb p q h).2)).ready
  · exact hfull (Or.inl h)
  · exact hfull (Or.inr (Or.inl h))
  · cases b
    · simpa [positions,h,hfree,hd,hu,pure] using fall
    · exact hfull (Or.inr (Or.inr h))

private theorem positions_reduce_family (C : Cmp Id) (mp : Map) (out : Flat)
    (extent outExtent : Span) (parts : List Span) (alone : Bool)
    {ps : Set Nat} {R : Nat → Nat → Prop} {n nOut : Nat}
    (hr : mp.rel = .across ∨ mp.rel = .reduce) (hd : mp.detached = false) (hu : out.unread = false)
    (hout : PosCovers out nOut ps)
    (hR : ∀ p < nOut, ∀ q < n, R p q)
    (hb : ∀ p q, R p q → p < nOut ∧ q < n) :
    PosReady (positions C mp out extent outExtent parts alone) n (posPull R ps) := by
  by_cases hn : 0 < n
  · exact (positions_all_across_reduce C extent outExtent parts alone (Or.inr hr) hd hu hn hout
      hR (fun p q h => (hb p q h).2)).ready
  · have : n = 0 := by omega
    subst n
    have hempty : posPull R ps = ∅ := by
      apply Set.eq_empty_iff_forall_notMem.mpr
      rintro q ⟨p,_,hq⟩
      have := (hb p q hq).2
      omega
    apply positions_empty_ready hempty
    rcases hr with h | h <;> cases ha : out.anyRead <;> simp [positions,h,hd,hu,ha,ALL,TOP,pure]
private theorem positions_ready_dispatch {C : Cmp Id} {mp : Map} {out : Flat} {extent outExtent : Span}
    {parts : List Span} {alone : Bool} {ps : Set Nat} {R : Nat → Nat → Prop} {ns : List Nat} {n nOut : Nat}
    (hd : mp.detached = false) (hu : out.unread = false) (hout : PosCovers out nOut ps)
    (hb : ∀ p q, R p q → p < nOut ∧ q < n)
    (hFam : if (extent == .free && mp.rel != .top) = true then Broadcast n nOut R else mp.rel.Pos ns n nOut R)
    (hCmp : ∀ c, C.atLeast extent.bound c = true → c ≤ (n : Int))
    (hEx : ∀ v, extent.exact = some v → v = (n : Int))
    (hmatch : (extent == .free) = false → (mp.rel = .identity ∨ mp.rel = .pfx) →
      matchingSpans C extent outExtent alone = true → n = nOut)
    (hpart : ∀ i, Rel.Pos (.part i) ns n nOut R → PosReady (part C i out parts) n (posPull R ps)) :
    PosReady (positions C mp out extent outExtent parts alone) n (posPull R ps) := by
  have hn := fun p q h => (hb p q h).2
  have htop : PosReady TOP n (posPull R ps) := top_ready hn
  have whole (hr : mp.rel = .all ∨ mp.rel = .across ∨ mp.rel = .reduce) (h0 : 0 < n)
      (hf : ∀ p < nOut, ∀ q < n, R p q) :=
    (positions_all_across_reduce C extent outExtent parts alone hr hd hu h0 hout hf hn).ready
  by_cases hfree : (extent == .free) = true
  · by_cases ht : mp.rel = .top
    · simpa [positions, ht, hd, hu, pure] using htop
    · have hB : Broadcast n nOut R := by simpa [hfree, beq_iff_eq, ht] using hFam
      by_cases hw : mp.rel = .all ∨ mp.rel = .across ∨ mp.rel = .reduce
      · exact whole hw (by have := hB.1; omega) (fun p hp q hq =>
          (hB.2 p hp q).mpr (by have := hB.1; omega))
      · have hcompute : positions C mp out extent outExtent parts alone = if out.anyRead then ALL else TOP := by
          cases hrel : mp.rel <;> simp [hrel] at hw ht <;>
            simp [positions, hd, hu, hrel, hfree, pure]
        rw [hcompute]
        exact broadcast_record hout hu hB hn
  · have hf : (extent == .free) = false := Bool.eq_false_iff.mpr hfree
    have hr : mp.rel.Pos ns n nOut R := by
      simpa only [hf, Bool.false_and, Bool.false_eq_true, ite_false] using hFam
    have hcausal (he : mp.rel = .identity ∨ mp.rel = .pfx)
        (hp : (n = nOut ∧ ∀ p < nOut, ∀ q, R p q ↔ if mp.rel == .identity then q = p else q ≤ p)
          ∨ Broadcast n nOut R) :
        PosReady (positions C mp out extent outExtent parts alone) n (posPull R ps) := by
      by_cases hs : (extent == .free || extent.one && !outExtent.one) = true
      · have hone : extent.one = true := by
          have hh : extent.one = true ∧ (!outExtent.one) = true := by
            simpa only [hf, Bool.false_or, Bool.and_eq_true] using hs
          exact hh.1
        have hn1 : n = 1 := by
          have hh : extent.exact = some 1 := by simpa [Span.one] using hone
          have := hEx 1 hh
          omega
        have hbcast : Broadcast n nOut R := by
          rcases hp with ⟨hEq,hp⟩ | hB
          · refine ⟨hn1, ?_⟩
            intro p hp' q
            rw [hp p hp' q]
            have : p = 0 := by omega
            subst p
            split <;> omega
          · exact hB
        have hcompute : positions C mp out extent outExtent parts alone = if out.anyRead then ALL else TOP := by
          rcases he with he | he <;> simp [positions, he, hd, hu, hs, pure]
        exact hcompute ▸ broadcast_record hout hu hbcast hn
      · exact (positions_causal he (Bool.eq_false_iff.mpr hs) hd hu hout hCmp (hmatch hf he) hp).ready
    cases he : mp.rel <;> rw [he] at hr
    case identity =>
      apply hcausal (Or.inl he)
      simpa only [he, Rel.Pos, beq_self_eq_true, ite_true] using hr
    case pfx =>
      apply hcausal (Or.inr he)
      simpa [he, Rel.Pos, beq_iff_eq] using hr
    case across =>
      exact positions_reduce_family C mp out extent outExtent parts alone (Or.inl he) hd hu hout (hr) hb
    case reduce =>
      exact positions_reduce_family C mp out extent outExtent parts alone (Or.inr he) hd hu hout (hr) hb
    case all =>
      have hh : 0 < n ∧ ∀ p < nOut, ∀ q < n, R p q := hr
      exact whole (Or.inl he) hh.1 hh.2
    case permute =>
      obtain ⟨_,hFunc,hOnto⟩ := (show Rel.Pos .permute ns n nOut R from hr)
      exact positions_gather_family C mp out extent outExtent parts alone
        (Or.inr (Or.inr (Or.inl he))) hf hd hu hout
        (fun p hp => let ⟨q,hq,_⟩ := hFunc p hp; ⟨q,hq⟩) hb (fun _ => hOnto)
    case regroup =>
      obtain ⟨hFunc,hOnto⟩ := (show Rel.Pos .regroup ns n nOut R from hr)
      exact positions_gather_family C mp out extent outExtent parts alone
        (Or.inr (Or.inr (Or.inr (Or.inl he)))) hf hd hu hout
        (fun p hp => let ⟨q,hq,_⟩ := hFunc p hp; ⟨q,hq⟩) hb (fun _ => hOnto)
    case gather =>
      have hFunc : Functional nOut R := hr
      exact positions_gather_family C mp out extent outExtent parts alone
        (Or.inl he) hf hd hu hout
        (fun p hp => let ⟨q,hq,_⟩ := hFunc p hp; ⟨q,hq⟩) hb
        (fun h => by simp [he] at h)
    case block =>
      exact positions_gather_family C mp out extent outExtent parts alone
        (Or.inr (Or.inl he)) hf hd hu hout (hr) hb (fun h => by simp [he] at h)
    case window cover =>
      have hh : (∀ p < nOut, ∃ q, R p q) ∧ (cover = true → Onto n nOut R) := hr
      exact positions_gather_family C mp out extent outExtent parts alone
        (Or.inr (Or.inr (Or.inr (Or.inr ⟨cover,he⟩)))) hf hd hu hout hh.1 hb
        (fun h => hh.2 (by simpa [he] using h))
    case top => simpa [positions, he, hd, hu, pure] using htop
    case table support =>
      obtain ⟨rfl,h⟩ := (show Rel.Pos (.table support) ns n nOut R from hr)
      simpa [positions, he, hf, hd, hu, pure, beq_iff_eq] using
        (tabled_positions hout h hn).ready
    case pick k =>
      obtain ⟨rfl,q,hq,hR⟩ := (show Rel.Pos (.pick k) ns n nOut R from hr)
      exact (positions_pick C extent outExtent parts alone he hf hd hu hout hq hR).ready
    case slice a b c =>
      simpa [positions, he, hf, hd, hu, pure, beq_iff_eq] using
        (sliced_positions C a b c extent hout hu (hr) hb hCmp hEx).ready
    case part i =>
      simpa [positions, he, hf, hd, hu, pure, beq_iff_eq] using hpart i (hr)

private theorem span_eq_true (hEq : ∀ a b : CExpr, (a == b) = true → a = b)
    {a b : Span} (h : (a == b) = true) : a = b := by
  cases a <;> cases b <;> simp only [BEq.beq, Span.beq, Bool.false_eq_true] at h
  · rfl
  · rfl
  · congr 1
    exact hEq _ _ h

private theorem matchingSpans_sound {ev : Bool} {fl : Floors} {sh : Shape} {ins : List Input}
    {outSpan : Span} {ns : List Nat} {nOut : Nat} {R : Nat → Nat → Prop}
    (hEq : ∀ a b : CExpr, (a == b) = true → a = b)
    (hF : AtLeast fl sh.ρ) (hx : Extents sh ins outSpan ns nOut)
    {j : Nat} (hj : j < ins.length) :
    let x := ins[j]
    let n := ns[j]'(by rw [hx.length]; exact hj)
    let alone := (ins.filter (·.span != .free)).length == 1
    (x.span == .free) = false → (x.map.rel = .identity ∨ x.map.rel = .pfx) →
      x.map.rel.Pos ns n nOut R → matchingSpans (floorCmp ev fl) x.span outSpan alone = true →
      n = nOut := by
  dsimp only
  intro hf hr hR hm
  by_cases ha : ((ins.filter (·.span != .free)).length == 1) = true
  · apply hx.alone (beq_iff_eq.mp ha) j hj _ hr
    intro he
    rw [he] at hf
    contradiction
  · by_cases hnone : (ins[j].span == .none) = true
    · simp [matchingSpans, ha, hnone] at hm
    · by_cases he : (ins[j].span == outSpan) = true
      · have hspan := span_eq_true hEq he
        have hn := (hx.span j hj).1
        rw [hspan] at hn
        cases outSpan with
        | free =>
          change ns[j]'_ = 1 at hn
          exact hn.trans hx.out.1.symm
        | none =>
          have hn' : (ins[j].span == .none) = true := by rw [hspan]; rfl
          exact (hnone hn').elim
        | expr e =>
          have hOut : (nOut : Int) = sh.E e := hx.out.1
          change (ns[j]'_ : Int) = sh.E e at hn
          omega
      · have hcomp : (floorCmp ev fl).atLeast ins[j].span.bound 2 = true := by
          simpa [matchingSpans, ha, hnone, he] using hm
        have hb := span_cmp hF (hx.span j hj).1 (hx.span j hj).2 hcomp
        rcases hr with h | h <;> rw [h] at hR
        all_goals
          rcases hR with ⟨hl,_⟩ | bcast
          · exact hl
          · have := bcast.1
            omega

private theorem floor_input_cmp {ev : Bool} {fl : Floors} {sh : Shape} {ins : List Input}
    {outSpan : Span} {ns : List Nat} {nOut : Nat}
    (hF : AtLeast fl sh.ρ) (hx : Extents sh ins outSpan ns nOut) {j : Nat} (hj : j < ins.length) :
    ∀ c, (floorCmp ev fl).atLeast (ins[j].floor.getD (.const 1)) c = true →
      c ≤ (ns[j]'(by rw [hx.length]; exact hj) : Int) := by
  intro c hc
  have hh := hx.floor j hj
  cases hf : ins[j].floor with
  | none =>
    have hs : ins[j].span = .free := by simpa [Floored,hf] using hh
    have hn := (hx.span j hj).1
    rw [hs] at hn
    have h := floorCmp_atLeast hc hF
    have hh : c ≤ 1 := by simpa [hf,lower,bound,CExpr.inClass,CExpr.valueWith] using h
    change ns[j]'_ = 1 at hn
    omega
  | some l =>
    have hBound : (lower l).valueWith sh.ρ ≤ (ns[j]'(by rw [hx.length]; exact hj) : Int) := by simpa [Floored,hf] using hh
    exact (floorCmp_atLeast (by simpa only [hf,Option.getD_some] using hc) hF).trans hBound

private def stripUncertainty (r : Flat) : Flat :=
  ⟨some [], r.may, false, [], []⟩

private def pullOneFlat (C : Cmp Id) (x : Input) (outSpan : Span) (yd : List String)
    (out : Flat) (parts : List Span) (alone : Bool) : Flat := Id.run do
  let mp := x.map
  let mut reads ← lagged C (← positions C mp out x.span outSpan parts alone) mp.lag x.span
  if mp.unsure && !reads.unread then reads := ⟨some [], reads.may, false, [], []⟩
  let rotated := rotatedMay out
  if !reads.unread && mp.rotateLags out x.dims yd && rotated then
    let l ← lagged C reads 1 x.span
    reads := { reads with must := l.must, anyRead := l.anyRead, missing := l.missing }
  reads ← proven C reads x.floor
  let crossed := crossedMap mp x.dims yd
  if crossed && !reads.unread then reads := clearPositions reads
  return if reads.unread then reads else { reads with features := features mp out x.dims yd }

/-- Indexing the unguarded flat transfer amounts to running the single-input
    lag, uncertainty, rotation, existence and feature steps. -/
theorem pullFlat_getD_one (C : Cmp Id) (ins : List Input) (outSpan : Span) (yd : List String) (out : Flat)
    (hn : out.repeats = false) (hv : out.void = false) (j : Nat) (hj : j < ins.length) :
    (pullFlat C ins outSpan yd out).getD j NONE =
      pullOneFlat C ins[j] outSpan yd out (ins.map (·.span)) ((ins.filter (·.span != .free)).length == 1) := by
  let f (x : Input) := pullOneFlat C x outSpan yd out (ins.map (·.span)) ((ins.filter (·.span != .free)).length == 1)
  have he : pullFlat C ins outSpan yd out = (ins.map f : List Flat) := by
    simp only [pullFlat, hn, hv, Bool.false_eq_true, ite_false, id_mapM_eq_map, bind, pure]
    rfl
  rw [he]
  change (ins.map f).getD j NONE = _
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hj]
  rfl

private theorem beqList_eq_of {as bs : List CExpr}
    (h : CExpr.beqList as bs = true)
    (ih : ∀ a ∈ as, ∀ b, a.beq b = true → a = b) : as = bs := by
  induction as generalizing bs with
  | nil => cases bs <;> simp [CExpr.beqList] at h ⊢
  | cons a as iha =>
    cases bs with
    | nil => simp [CExpr.beqList] at h
    | cons b bs =>
      have hh : a.beq b = true ∧ CExpr.beqList as bs = true := by
        simpa [CExpr.beqList] using h
      rw [ih a List.mem_cons_self b hh.1, iha hh.2 (fun x hx y h => ih x (List.mem_cons_of_mem _ hx) y h)]

theorem CExpr.beq_eq (a b : CExpr) (h : a.beq b = true) : a = b := by
  induction a using (measure (fun a : CExpr => sizeOf a)).wf.induction generalizing b with
  | h a ih =>
    cases a <;> cases b <;> simp [CExpr.beq, Bool.and_eq_true] at h ⊢
    all_goals try exact h
    all_goals try
      apply beqList_eq_of h
      intro a ha b hb
      exact ih a (by have := List.sizeOf_lt_of_mem ha; simp_wf; omega) b hb
    · exact ⟨ih _ (by simp_wf; omega) _ h.1, ih _ (by simp_wf) _ h.2⟩
    · exact ⟨ih _ (by simp_wf; omega) _ h.1.1.1, h.1.1.2, h.1.2, h.2⟩
    · refine ⟨h.1.1, h.1.2, beqList_eq_of h.2 ?_⟩
      intro a ha b hb
      exact ih a (by have := List.sizeOf_lt_of_mem ha; simp_wf; omega) b hb

private def partSizes (ns : List Nat) (i : Nat) : Nat := ns.getD i 0

private theorem length_partSizes {ns : List Nat} {i : Nat} (hi : i ≤ ns.length) :
    partLength (partSizes ns) (List.range i) = (ns.take i).sum := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [partLength_range_succ, ih (by omega), List.take_add_one, List.sum_append,
      List.getElem?_eq_getElem (by omega : i < ns.length)]
    simp [partSizes, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega : i < ns.length)]

private def spanExpr : Span → Option CExpr
  | .expr e => some e
  | _ => none

private theorem span_prefix_pair {sh : Shape} {as : List Span} {ns : List Nat}
    (h : List.Forall₂ sh.Has as ns) (i : Nat) : List.Forall₂ sh.Has (as.take i) (ns.take i) := by
  induction h generalizing i with
  | nil => simp
  | cons h ht ih =>
    cases i
    · exact List.Forall₂.nil
    · exact List.Forall₂.cons h (ih _)

private theorem known_span_values {sh : Shape} {spans : List Span} {ns : List Nat}
    (h : List.Forall₂ sh.Has spans ns)
    (hlen : (spans.filterMap spanExpr).length = spans.length)
    (hc : ∀ e ∈ spans.filterMap spanExpr, e.inClass = true) :
    ((spans.filterMap spanExpr).map (CExpr.valueWith sh.ρ)).sum = (ns.sum : Int) := by
  induction h with
  | nil => rfl
  | @cons s n ss ns h ht ih =>
    cases s with
    | free =>
      simp only [List.filterMap_cons, spanExpr, List.length_cons] at hlen
      have := List.length_filterMap_le spanExpr ss
      omega
    | none =>
      simp only [List.filterMap_cons, spanExpr, List.length_cons] at hlen
      have := List.length_filterMap_le spanExpr ss
      omega
    | expr e =>
      simp only [List.filterMap_cons, spanExpr, List.length_cons] at hlen hc ⊢
      have hf := hc e List.mem_cons_self
      have hs := sh.agrees e _ (eval_of_inClass hf sh.ρ)
      have hh : (n : Int) = sh.E e := h
      rw [List.map_cons, List.sum_cons, List.sum_cons, Nat.cast_add]
      congr 1
      · exact hs.symm.trans hh.symm
      · apply ih (by omega)
        intro x hx
        exact hc x (List.mem_cons_of_mem _ hx)

private theorem floorCmp_values_inClass {ev : Bool} {fl : Floors} {e : CExpr} {b : Int} {vs : List Int}
    (h : (floorCmp ev fl).values e b = some vs) : e.inClass = true := by
  cases he : e.inClass
  · simp [floorCmp, he] at h
  · rfl

private theorem certified_concat_offsets {ev : Bool} {fl : Floors} {sh : Shape} {spans : List Span}
    {ns : List Nat} (hF : AtLeast fl sh.ρ) (hs : List.Forall₂ sh.Has spans ns)
    {i : Nat} {b : Int} {vs : List Int}
    (hlen : ((spans.take i).filterMap spanExpr).length = (spans.take i).length)
    (hval : (floorCmp ev fl).values (.add (.const 0 :: (spans.take i).filterMap spanExpr)) b = some vs)
    (hb : (ns.take i).sum ≤ b) : ((ns.take i).sum : Int) ∈ vs := by
  have hins := floorCmp_values_inClass hval
  have hci : ∀ e ∈ (spans.take i).filterMap spanExpr, e.inClass = true := by
    intro e he
    let es := (spans.take i).filterMap spanExpr
    have hh : ((es.map CExpr.inClass).all id) = true := by
      have h0 : (((CExpr.const 0 :: es).map CExpr.inClass).all id) = true := by
        rw [CExpr.inClass] at hins
        exact hins
      have h := List.all_eq_true.mp h0
      exact List.all_eq_true.mpr (fun x hx => h x (List.mem_cons_of_mem _ hx))
    exact List.all_eq_true.mp hh _ (List.mem_map.mpr ⟨e,he,rfl⟩)
  have hs' := known_span_values (span_prefix_pair hs i) hlen hci
  have heq : (CExpr.add (.const 0 :: (spans.take i).filterMap spanExpr)).valueWith sh.ρ =
      ((ns.take i).sum : Int) := by
    simpa [CExpr.valueWith] using hs'
  have hv := floorCmp_values hval hF (heq ▸ hb)
  simpa only [heq] using hv

private theorem span_pairs_of_extents {sh : Shape} {ins : List Input} {outSpan : Span} {ns : List Nat} {nOut : Nat}
    (hx : Extents sh ins outSpan ns nOut) : List.Forall₂ sh.Has (ins.map (·.span)) ns := by
  apply List.forall₂_iff_get.mpr
  refine ⟨by simpa using hx.length.symm, ?_⟩
  intro i h₁ h₂
  have hi : i < ins.length := by simpa using h₁
  simpa using (hx.span i hi).1

private theorem concat_ready_of_extents {ev : Bool} {fl : Floors} {sh : Shape} {ins : List Input}
    {outSpan : Span} {ns : List Nat} {n nOut : Nat} {R : Nat → Nat → Prop} {out : Flat} {ps : Set Nat}
    {i : Nat} (hF : AtLeast fl sh.ρ) (hx : Extents sh ins outSpan ns nOut)
    (hR : Rel.Pos (.part i) ns n nOut R) (hout : PosCovers out nOut ps) :
    PosReady (part (floorCmp ev fl) i out (ins.map (·.span))) n (posPull R ps) := by
  obtain ⟨hi,hOut,hR⟩ := hR
  let spans := ins.map (·.span)
  have hl : spans.length = ns.length := by simp [spans,hx.length]
  have hi' : i < ns.length := (List.getElem?_eq_some_iff.mp hi).choose
  have hi'' : i < spans.length := by rwa [hl]
  let sizes := partSizes ns
  have hn : sizes i = n := by simp [sizes,partSizes,List.getD_eq_getElem?_getD,hi]
  have htot : partLength sizes (List.range spans.length) = nOut := by
    rw [hl, length_partSizes le_rfl]
    simpa using hOut.symm
  have hoff : partLength sizes (List.range i) = (ns.take i).sum := length_partSizes hi'.le
  have hlocal (j : Nat) (hj : j < ns.length) :
      spans.getD j .none = (ins[j]'(by rw [← hx.length]; exact hj)).span ∧
        sizes j = ns[j] := by
    have hJ : j < ins.length := by rwa [← hx.length]
    exact ⟨by simp [spans,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hJ],
      by simp [sizes,partSizes,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hj]⟩
  have houtside (j : Nat) (hj : ns.length ≤ j) :
      spans.getD j .none = .none ∧ sizes j = 0 := by
    exact ⟨by simp [List.getD_eq_getElem?_getD,List.getElem?_eq_none (show spans.length ≤ j by rwa [hl])],
      by simp [sizes,partSizes,List.getD_eq_getElem?_getD,List.getElem?_eq_none hj]⟩
  have hc : ∀ j c, (floorCmp ev fl).atLeast (spans.getD j .none).bound c = true → c ≤ (sizes j : Int) := by
    intro j c hc
    by_cases hj : j < ns.length
    · have hJ : j < ins.length := by rwa [← hx.length]
      obtain ⟨hs,hn⟩ := hlocal j hj
      rw [hs] at hc
      rw [hn]
      exact span_cmp hF (hx.span j hJ).1 (hx.span j hJ).2 hc
    · obtain ⟨hs,hn⟩ := houtside j (Nat.le_of_not_gt hj)
      rw [hs] at hc
      rw [hn]
      exact span_cmp (s := .none) (n := 0) hF trivial trivial hc
  have he : ∀ j e, (spans.getD j .none).exact = some e → e = (sizes j : Int) := by
    intro j e he
    by_cases hj : j < ns.length
    · have hJ : j < ins.length := by rwa [← hx.length]
      obtain ⟨hs,hn⟩ := hlocal j hj
      rw [hs] at he
      rw [hn]
      exact span_exact (hx.span j hJ).1 he
    · have hh := (houtside j (Nat.le_of_not_gt hj)).1
      rw [hh] at he
      simp [Span.exact] at he
  have heq : posPull R ps = posPull (concatPartRel sizes i) ps :=
    posPull_eq_on_positions (fun p hp => (hout.upper p hp).1) (by simpa [concatPartRel,hn,hoff] using hR)
  rw [← hn,heq]
  change PosReady (part (floorCmp ev fl) i out spans) (sizes i) (posPull (concatPartRel sizes i) ps)
  have hout' : PosCovers out (partLength sizes (List.range spans.length)) ps := htot.symm ▸ hout
  by_cases hlen : ((spans.take i).filterMap spanExpr).length = (spans.take i).length
  · apply part_positions _ spans sizes i hi'' hout' hc he
    intro b vs hv hOff
    rw [hoff] at hOff ⊢
    exact certified_concat_offsets hF (span_pairs_of_extents hx) hlen hv hOff
  · cases hm : out.must with
    | some ks =>
      by_cases hex : out.exact = true
      · have hmay : out.may = some ks := by
          have hh : out.must = out.may ∧ out.missing = [] := by simpa [Flat.exact, List.isEmpty_iff] using hex
          exact hh.1.symm.trans hm
        exact (part_listed_positions _ spans sizes i hm hmay hex hout' hc he).ready
      · have htop : PosReady TOP (sizes i) (posPull (concatPartRel sizes i) ps) :=
          top_ready (fun p q h => h.1)
        simpa [part, hm, Bool.eq_false_iff.mpr hex, pure] using htop
    | none =>
      have hlim : partLength sizes (List.range i) + sizes i ≤ partLength sizes (List.range spans.length) := by
        rw [← partLength_range_succ]
        exact partLength_mono _ (Nat.succ_le_of_lt hi'')
      simp only [part,hm]
      by_cases hnone : out.missing = []
      · have hh : PosReady (partWhole (floorCmp ev fl) i out.missing spans) (sizes i)
            (posPull (concatPartRel sizes i) ps) := by
          rw [show partWhole (floorCmp ev fl) i out.missing spans = ALL by simp [partWhole,hnone,pure]]
          refine ⟨?_, ?_, by simp [ALL]⟩
          · rintro q ⟨p,hp,hR⟩
            exact ⟨hR.1,by simp [ALL]⟩
          · intro q hq
            let p := partLength sizes (List.range i) + q
            have hh := hq.1
            refine ⟨p,hout'.lower _ ⟨by dsimp [p]; omega, ?_⟩,hq.1,rfl⟩
            simp [hm,hnone]
        exact hh
      · have htop : PosReady TOP (sizes i) (posPull (concatPartRel sizes i) ps) :=
          top_ready (fun p q h => h.1)
        have hbad : (((spans.take i).filterMap (fun | .expr e => some e | _ => none)).length ==
            (spans.take i).length) = false :=
          Bool.eq_false_iff.mpr (fun h => hlen (beq_iff_eq.mp h))
        have hnone' : out.missing.isEmpty = false := by simpa [List.isEmpty_iff] using hnone
        simp only [partWhole, hnone', Bool.false_eq_true, ite_false, pure, bind]
        split
        · rename_i h
          exact (Bool.eq_false_iff.mp hbad h).elim
        · exact htop

private theorem exactly_features (ks : Option (List Int)) : (exactly ks).features = [] := by
  cases ks with
  | none => rfl
  | some ks => cases ks <;> rfl

private theorem caused_features (C : Cmp Id) (out : Flat) (extent : Span) :
    (caused C out extent).features = [] := by
  unfold caused
  split <;> rfl

private theorem partWhole_features (C : Cmp Id) (i : Nat) (ks : List Nat) (parts : List Span) :
    (partWhole C i ks parts).features = [] := by
  unfold partWhole
  split
  · rfl
  · simp only [bind,pure]
    split <;> try rfl
    split <;> rfl

private theorem part_go_features (C : Cmp Id) (i : Nat) (parts : List Span)
    (ks found : List Int) (flag : Bool) :
    (part.go C i parts ks found flag).features = [] := by
  induction ks generalizing found flag with
  | nil => rw [part.go.eq_1]; split <;> rfl
  | cons k ks ih =>
    rw [part.go.eq_2]
    simp only [bind]
    split
    · rfl
    · split <;> exact ih _ _

private theorem part_features (C : Cmp Id) (i : Nat) (out : Flat) (parts : List Span) :
    (part C i out parts).features = [] := by
  unfold part
  split
  · exact partWhole_features _ _ _ _
  · split
    · rfl
    · exact part_go_features _ _ _ _ _ _

private theorem tabled_features (supports : List (List Int)) (out : Flat) :
    (tabled supports out).features = [] := by
  unfold tabled
  dsimp only
  split <;> rfl

private theorem picks_features (C : Cmp Id) (a b c : Bound) (out : Flat) (extent : Span) :
    (sliced.picks C a b c out extent).features = [] := by
  unfold sliced.picks
  simp only [bind,pure]
  repeat first | rfl | exact exactly_features _ | split

private theorem sliced_features (C : Cmp Id) (a b c : Bound) (out : Flat) (extent : Span) :
    (sliced C a b c out extent).features ⊆ out.features := by
  unfold sliced
  split
  · exact List.Subset.refl _
  · split
    all_goals
      first
      | rw [picks_features]; exact List.nil_subset _
      | (split
         · split
           · exact List.Subset.refl _
           · split
             · split
               · exact List.nil_subset _
               · split <;> exact List.Subset.refl _
             · exact List.Subset.refl _
         · rw [picks_features]; exact List.nil_subset _)

set_option maxHeartbeats 1500000 in
private theorem positions_features_subset (C : Cmp Id) (mp : Map) (out : Flat) (extent outExtent : Span)
    (parts : List Span) (alone : Bool) :
    (positions C mp out extent outExtent parts alone).features ⊆ out.features := by
  intro dp hd
  cases hr : mp.rel <;> simp [positions, hr, bind,pure,beq_iff_eq] at hd
  all_goals
    repeat first
      | exact hd
      | exact sliced_features _ _ _ _ _ _ hd
      | contradiction
      | (simp only [caused_features,part_features,tabled_features,List.not_mem_nil] at hd)
      | split at hd
private theorem not_unread_features {r out : Flat} (hf : r.features ⊆ out.features)
    (hu : out.unread = false) :
    r.unread = true ↔ r.may = some [] := by
  have hn : r.features.any (·.2.isEmpty) = false := by
    apply Bool.eq_false_iff.mpr
    intro h
    obtain ⟨p,hp,he⟩ := List.any_eq_true.mp h
    have hh : out.unread = true := by
      exact (Bool.or_eq_true _ _).mpr (Or.inr (List.any_eq_true.mpr ⟨p,hf hp,he⟩))
    simp [hu] at hh
  simp [Flat.unread,hn]

private theorem lagged_features_subset (C : Cmp Id) (r : Flat) (lag : Nat) (extent : Span) :
    (lagged C r lag extent).features ⊆ r.features := by
  have hh : (lagged C r lag extent).features = r.features ∨ (lagged C r lag extent).features = [] := by
    unfold lagged
    simp only [bind,pure]
    repeat first | exact Or.inl rfl | exact Or.inr rfl | split
  rcases hh with h | h
  · rw [h]
  · rw [h]; exact List.nil_subset _

private theorem proven_unread (C : Cmp Id) (r : Flat) (least : Option CExpr) :
    (proven C r least).unread = r.unread := by
  unfold proven
  simp only [bind,pure]
  repeat first | rfl | split

private theorem noClaims_lagged {C : Cmp Id} {r : Flat} {extent : Span} {lag : Nat}
    (hm : r.must = some []) (ha : r.anyRead = false) :
    (lagged C r lag extent).must = some [] ∧ (lagged C r lag extent).anyRead = false := by
  unfold lagged
  simp only [hm,ha,bind,pure]
  split <;> try exact ⟨hm,ha⟩
  simp only [id_filterM_eq_filter,List.filter_nil,Bool.false_and,Bool.false_eq_true,ite_false,exists_]
  split <;> exact ⟨rfl,rfl⟩

private theorem noClaims_proven {C : Cmp Id} {r : Flat} {least : Option CExpr}
    (hm : r.must = some []) (ha : r.anyRead = false) :
    (proven C r least).must = some [] ∧ (proven C r least).anyRead = false := by
  simp only [proven,hm,ha,pure, and_self]

private theorem noClaims_after_rotation {C : Cmp Id} {r : Flat} {extent : Span} {least : Option CExpr}
    {flag : Bool} (hm : r.must = some []) (ha : r.anyRead = false) :
    (proven C (rotateWrite C extent flag r) least).must = some [] ∧
    (proven C (rotateWrite C extent flag r) least).anyRead = false := by
  cases flag with
  | false => exact noClaims_proven hm ha
  | true =>
    have h := noClaims_lagged (C := C) (lag := 1) (extent := extent) hm ha
    exact noClaims_proven h.1 h.2

private theorem rotation_proven_unread {C : Cmp Id} {extent : Span} {least : Option CExpr}
    {r : Flat} {flag : Bool} :
    (proven C (rotateWrite C extent flag r) least).unread = r.unread := by
  rw [proven_unread]
  cases flag <;> rfl

private theorem raw_unread_cover {out r : Flat} {xd yd : List String} {R : Nat → Nat → Prop}
    {D : Dep} {n nOut : Nat} {E : Set Entry} (hout : out.Covers yd nOut E)
    (hm : r.may = some []) (hkeys : (out.features.map (·.1)).Nodup) (hv : out.void = false)
    (hD : ∀ p x q y, D (p,x) (q,y) → R p q)
    (hpos : ∀ x, out.InBox yd x → PosReady r n (posPull R (readSection yd E x))) :
    r.Covers xd n (pullSet D E) := by
  classical
  have hempty (x : String → Rat) (hx : out.InBox yd x) (q : Nat)
      (hq : q ∈ posPull R (readSection yd E x)) : False := by
    obtain ⟨k,hk,_⟩ := ((hpos x hx).upper q hq).2 [] hm
    simp at hk
  let x (d : String) := (outParts_exists hv d).choose
  have hx : out.InBox yd x := box_of_outParts hkeys (fun d => (outParts_exists hv d).choose_spec)
  refine ⟨?_, ?_, ?_⟩
  · intro e he
    obtain ⟨⟨p,x⟩,hp,hd⟩ := he
    exact (hempty x (hout.1 _ hp).2 e.1 ⟨p,⟨x,fun _ _ => rfl,hp⟩,hD _ _ _ _ hd⟩).elim
  · intro q hq _ _
    exact (hempty x hx q ((hpos x hx).lower _ hq)).elim
  · simp [Flat.unread, hm]

private def finishLagFlat (C : Cmp Id) (x : Input) (yd : List String) (out lag : Flat) : Flat := Id.run do
  let mp := x.map
  let mut reads := lag
  if mp.unsure && !reads.unread then reads := stripUncertainty reads
  if !reads.unread && mp.rotateLags out x.dims yd && rotatedMay out then
    let l ← lagged C reads 1 x.span
    reads := { reads with must := l.must, anyRead := l.anyRead, missing := l.missing }
  reads ← proven C reads x.floor
  if crossedMap mp x.dims yd && !reads.unread then reads := clearPositions reads
  return if reads.unread then reads else { reads with features := features mp out x.dims yd }

private def finishKnownLag (C : Cmp Id) (x : Input) (yd : List String) (out lag : Flat) : Flat := Id.run do
  let mp := x.map
  let mut reads := lag
  if !reads.unread && mp.rotateLags out x.dims yd && rotatedMay out then
    let l ← lagged C reads 1 x.span
    reads := { reads with must := l.must, anyRead := l.anyRead, missing := l.missing }
  reads ← proven C reads x.floor
  if crossedMap mp x.dims yd && !reads.unread then reads := clearPositions reads
  return if reads.unread then reads else { reads with features := features mp out x.dims yd }

private theorem finishLagFlat_unread (C : Cmp Id) (x : Input) (yd : List String) (out lag : Flat)
    (hu : lag.unread = true) : finishLagFlat C x yd out lag = proven C lag x.floor := by
  simp [finishLagFlat,hu,proven_unread,bind,pure,Id.run]

private theorem finishLagFlat_cover {C : Cmp Id} {x : Input} {out lag : Flat} {yd : List String}
    {R : Nat → Nat → Prop} {D : Dep} {n nOut : Nat} {E : Set Entry}
    (hout : out.Covers yd nOut E) (hw : x.map.WF)
    (hkeys : (out.features.map (·.1)).Nodup) (hv : out.void = false) (hu : lag.unread = false)
    (hdu : ∀ p y q z, D (p,y) (q,z) → lagRel x.map R p q ∧
      (∀ d ∈ x.dims, 0 ≤ z d ∧ z d < 1) ∧ x.map.Feat x.dims yd p y z)
    (hdL : x.map.rel ≠ .top → x.map.unsure = false → ∀ p y q, R p q → x.map.lag ≤ q →
      ∀ z, (∀ d ∈ x.dims, 0 ≤ z d ∧ z d < 1) → x.map.Feat x.dims yd p y z →
        ∃ z', (∀ d ∈ x.dims, z' d = z d) ∧ D (p,y) (q,z'))
    (hlag : ∀ y, out.InBox yd y → PosReady lag n (posPull (lagRel x.map R) (readSection yd E y)))
    (hcp : ∀ c, C.atLeast x.span.bound c = true → c ≤ (n : Int))
    (hcf : ∀ c, C.atLeast (x.floor.getD (.const 1)) c = true → c ≤ (n : Int))
    (htop : x.map.rel = .top → lag.must = some [] ∧ lag.anyRead = false)
    (hrot : x.map.features.any (·.kind == "rotate") = true →
      ∀ p < nOut, ∀ q, R p q → 1 ≤ q → p ≠ 0) :
    (finishLagFlat C x yd out lag).Covers x.dims n (pullSet D E) := by
  let un := if x.map.unsure then stripUncertainty lag else lag
  let flag := x.map.rotateLags out x.dims yd && rotatedMay out
  let pr := proven C (rotateWrite C x.span flag un) x.floor
  let cr := if crossedMap x.map x.dims yd then clearPositions pr else pr
  have hun : un.unread = false := by
    have hm : (lag.may == some []) = false := by
      have hh := hu
      unfold Flat.unread at hh
      cases ha : (lag.may == some []) <;> simp_all
    cases ha : x.map.unsure with
    | false => simpa only [un,ha,Bool.false_eq_true,ite_false] using hu
    | true => simp only [un,ha,ite_true,stripUncertainty,Flat.unread,hm,List.any_nil,Bool.or_false]
  have hpr : pr.unread = false := by rw [show pr.unread = un.unread from rotation_proven_unread, hun]
  have hcr : cr.unread = false := by
    unfold cr
    split <;> simpa [clearPositions,Flat.unread] using hpr
  have hwrite : finishLagFlat C x yd out lag = {cr with features := features x.map out x.dims yd} := by
    have hh : finishLagFlat C x yd out lag = finishKnownLag C x yd out un := by
      cases ha : x.map.unsure <;>
        simp only [finishLagFlat,finishKnownLag,un,ha,hu,Bool.not_false,Bool.and_true,Bool.false_eq_true,
          ite_true,ite_false,Id.run]
    rw [hh]
    have hflag : (!un.unread && x.map.rotateLags out x.dims yd && rotatedMay out) = flag := by
      simp only [hun,Bool.not_false,Bool.true_and,flag]
    unfold finishKnownLag
    simp only [Id.run,hflag,bind,pure]
    by_cases hr : flag = true
    · have hp : pr = proven C {un with must := (lagged C un 1 x.span).must, anyRead := (lagged C un 1 x.span).anyRead, missing := (lagged C un 1 x.span).missing} x.floor := by
        simp only [pr,rotateWrite,hr,ite_true]
      simp only [hr,ite_true,← hp,hpr,Bool.not_false,Bool.and_true]
      change (if crossedMap x.map x.dims yd then
          if (clearPositions pr).unread then clearPositions pr
          else {clearPositions pr with features := features x.map out x.dims yd}
        else {pr with features := features x.map out x.dims yd}) = _
      have hclear : (clearPositions pr).unread = false := hpr
      by_cases hc : crossedMap x.map x.dims yd = true
      · simp only [cr,hc,hclear,ite_true,Bool.false_eq_true,ite_false]
      · simp only [cr,hc,Bool.false_eq_true,ite_false]
    · have hp : pr = proven C un x.floor := by simp only [pr,rotateWrite,hr,Bool.false_eq_true,ite_false]
      simp only [hr,Bool.false_eq_true,ite_false,← hp,hpr,Bool.not_false,Bool.and_true]
      change (if crossedMap x.map x.dims yd then
          if (clearPositions pr).unread then clearPositions pr
          else {clearPositions pr with features := features x.map out x.dims yd}
        else {pr with features := features x.map out x.dims yd}) = _
      have hclear : (clearPositions pr).unread = false := hpr
      by_cases hc : crossedMap x.map x.dims yd = true
      · simp only [cr,hc,hclear,ite_true,Bool.false_eq_true,ite_false]
      · simp only [cr,hc,Bool.false_eq_true,ite_false]
  rw [hwrite]
  let r := {cr with features := features x.map out x.dims yd}
  change r.Covers x.dims n (pullSet D E)
  have sec (y : String → Rat) (hy : out.InBox yd y) :
      let s := posPull (lagRel x.map R) (readSection yd E y)
      (∀ q ∈ s, pr.Possible n q) ∧ PosCovers pr n {q | q ∈ s ∧ (flag = true → 1 ≤ q)} := by
    let s := posPull (lagRel x.map R) (readSection yd E y)
    have hready : PosReady un n s := by
      unfold un
      split
      · exact ⟨(hlag y hy).upper, by simp [stripUncertainty,Flat.Certain], by simp [stripUncertainty]⟩
      · exact hlag y hy
    exact rotation_proven_positions hready hun hcp hcf
  have hUpper : ∀ y, out.InBox yd y → ∀ q ∈ posPull (lagRel x.map R) (readSection yd E y),
      r.Possible n q := by
    intro y hy q hq
    have hh := (sec y hy).1 q hq
    unfold r cr
    split <;> exact hh
  have safe (y : String → Rat) (hy : out.InBox yd y) (q : Nat)
      (hq : q ∈ posPull (lagRel x.map R) (readSection yd E y) ∧ (flag = true → 1 ≤ q)) :
      q ∈ posPull (safeRotationRel out x.map x.dims yd R) (readSection yd E y) := by
    obtain ⟨⟨p,hp,hR,hl⟩,hpos⟩ := hq
    refine ⟨p,hp,⟨hR,hl⟩,?_⟩
    intro hm hr
    obtain ⟨_,_,he⟩ := hp
    obtain ⟨f,hf,hk⟩ := List.any_eq_true.mp hr
    have hany : x.map.features.any (·.kind == "rotate") = true :=
      List.any_eq_true.mpr ⟨f, (active_counts hf).1, ((Bool.and_eq_true _ _).mp hk).1⟩
    exact hrot hany p (hout.1 _ he).1.1 q hR (hpos (by simp [flag,hm,hr]))
  apply flat_covers_of_sections hout hw hkeys hv rfl hdu hUpper
  by_cases hc : crossedMap x.map x.dims yd = true
  · exact Or.inl (by simp [r,cr,hc,clearPositions])
  · have hno (hh : un.must = some [] ∧ un.anyRead = false) : r.must = some [] ∧ r.anyRead = false := by
      have h := noClaims_after_rotation (C := C) (least := x.floor) (extent := x.span) (flag := flag) hh.1 hh.2
      simpa only [r,cr,hc,Bool.false_eq_true,ite_false,pr] using h
    by_cases hus : x.map.unsure = true
    · exact Or.inl (hno (by simp [un,hus,stripUncertainty]))
    · by_cases ht : x.map.rel = .top
      · exact Or.inl (hno (by simpa [un,hus] using htop ht))
      · refine Or.inr ⟨no_crossedMap (Bool.eq_false_iff.mpr hc), hdL ht (Bool.eq_false_iff.mpr hus), ?_⟩
        intro y hy
        have h := (sec y hy).2
        constructor
        · intro q hq
          apply safe y hy q
          apply h.lower
          simpa only [r,cr,hc,Bool.false_eq_true,ite_false,Flat.Certain] using hq
        · intro ha _
          have hap : pr.anyRead = true := by simpa only [r,cr,hc,Bool.false_eq_true,ite_false] using ha
          obtain ⟨q,hq⟩ := h.nonempty hap hpr
          exact ⟨q,safe y hy q hq⟩
private theorem pullOneFlat_cover {C : Cmp Id} {x : Input} {out : Flat} {yd : List String}
    {outSpan : Span} {parts : List Span} {alone : Bool} {R : Nat → Nat → Prop} {D : Dep}
    {n nOut : Nat} {E : Set Entry} (hout : out.Covers yd nOut E) (hw : x.map.WF)
    (hkeys : (out.features.map (·.1)).Nodup) (hv : out.void = false) (hdet : x.map.detached = false)
    (hdu : ∀ p y q z, D (p,y) (q,z) → lagRel x.map R p q ∧
      (∀ d ∈ x.dims, 0 ≤ z d ∧ z d < 1) ∧ x.map.Feat x.dims yd p y z)
    (hdL : x.map.rel ≠ .top → x.map.unsure = false → ∀ p y q, R p q → x.map.lag ≤ q →
      ∀ z, (∀ d ∈ x.dims, 0 ≤ z d ∧ z d < 1) → x.map.Feat x.dims yd p y z →
        ∃ z', (∀ d ∈ x.dims, z' d = z d) ∧ D (p,y) (q,z'))
    (hraw : ∀ y, out.InBox yd y →
      PosReady (positions C x.map out x.span outSpan parts alone) n (posPull R (readSection yd E y)))
    (hcp : ∀ c, C.atLeast x.span.bound c = true → c ≤ (n : Int))
    (hcf : ∀ c, C.atLeast (x.floor.getD (.const 1)) c = true → c ≤ (n : Int))
    (hrot : x.map.features.any (·.kind == "rotate") = true →
      ∀ p < nOut, ∀ q, R p q → 1 ≤ q → p ≠ 0) :
    (pullOneFlat C x outSpan yd out parts alone).Covers x.dims n (pullSet D E) := by
  let raw := positions C x.map out x.span outSpan parts alone
  let lag := lagged C raw x.map.lag x.span
  change (finishLagFlat C x yd out lag).Covers x.dims n (pullSet D E)
  have hOut : out.unread = false := by
    cases hh : out.unread <;> simp [Flat.void,hh] at hv ⊢
  have hsub : raw.features ⊆ out.features := positions_features_subset _ _ _ _ _ _ _
  by_cases hu : raw.unread = true
  · have hl : lag = raw := by simp [lag,lagged,hu,pure]
    rw [hl,finishLagFlat_unread _ _ _ _ _ hu]
    apply proven_covers
    exact raw_unread_cover hout ((not_unread_features hsub hOut).mp hu) hkeys hv
      (fun p y q z h => (hdu p y q z h).1.1) hraw
  · have hr' : raw.unread = false := Bool.eq_false_iff.mpr hu
    have hlag y hy := lagged_section_ready (mp := x.map) (hraw y hy) hr' hcp
    by_cases hlagu : lag.unread = true
    · have hfl : lag.features ⊆ out.features := List.Subset.trans (lagged_features_subset _ _ _ _) hsub
      rw [finishLagFlat_unread _ _ _ _ _ hlagu]
      apply proven_covers
      exact raw_unread_cover hout ((not_unread_features hfl hOut).mp hlagu) hkeys hv
        (fun p y q z h => (hdu p y q z h).1) hlag
    · apply finishLagFlat_cover hout hw hkeys hv (Bool.eq_false_iff.mpr hlagu) hdu hdL hlag hcp hcf _ hrot
      intro ht
      have hh : raw = TOP := by simp [raw,positions,hOut,hdet,ht,pure]
      exact noClaims_lagged (show raw.must = some [] by rw [hh]; rfl)
        (show raw.anyRead = false by rw [hh]; rfl)

private theorem ofFlat_covers_iff (r : Flat) (dims : List String) (n : Nat) (E : Set Entry) :
    (Reads.ofFlat r).Covers dims n E ↔ r.Covers dims n E := Iff.rfl

set_option maxHeartbeats 1500000 in
private theorem pullFlat_sound_input {ev : Bool} {fl : Floors} {ins : List Input}
    {outSpan : Span} {yd : List String} {out : Flat} {sh : Shape} {ns : List Nat} {nOut : Nat}
    (hF : AtLeast fl sh.ρ) (hx : Extents sh ins outSpan ns nOut)
    {E : Set Entry} (hE : out.Covers yd nOut E) (j : Nat) (hj : j < ins.length) {D : Dep}
    (hD : Allowed ins ns nOut yd j D) :
    (Reads.ofFlat ((pullFlat (floorCmp ev fl) ins outSpan yd out).getD j NONE)).Covers
      ins[j].dims (ns[j]'(by rw [hx.length]; exact hj)) (pullSet D E) := by
  let x := ins[j]
  have hnidx : j < ns.length := by rwa [hx.length]
  let n := ns[j]
  let C := floorCmp ev fl
  have ha := hD x (List.getElem?_eq_getElem hj) n (List.getElem?_eq_getElem hnidx)
  have he (hd : x.map.detached = true) : pullSet D E = ∅ := by
    have hh : ∀ o e, ¬ D o e := by simpa only [hd,ite_true] using ha
    apply Set.eq_empty_iff_forall_notMem.mpr
    rintro e ⟨o,_,hd⟩
    exact hh o e hd
  cases hrep : out.repeats with
  | true =>
    apply pullFlat_repeats hrep hj
    intro e he'
    by_cases hdet : x.map.detached = true
    · rw [he hdet] at he'; exact he'.elim
    · obtain ⟨R,hb,_,hdu,_⟩ := by simpa only [hdet,ite_false] using ha
      obtain ⟨⟨p,y⟩,_,hdep⟩ := he'
      have h := hdu p y e.1 e.2 hdep
      exact ⟨(hb _ _ h.1).2,h.2.2.1⟩
  | false =>
    cases hvoid : out.void with
    | true => exact pullFlat_void hE.1 hrep hvoid hj
    | false =>
      rw [pullFlat_getD_one C ins outSpan yd out hrep hvoid j hj, ofFlat_covers_iff]
      by_cases hdet : x.map.detached = true
      · rw [he hdet]
        have hnone : pullOneFlat C x outSpan yd out (ins.map (·.span)) ((ins.filter (·.span != .free)).length == 1) = NONE := by
          simp [pullOneFlat,positions,hdet,lagged,NONE,Flat.unread,proven,bind,pure,Id.run]
        rw [hnone]
        exact (show (Reads.ofFlat NONE).Covers x.dims n ∅ from covers_none_pull)
      · obtain ⟨R,hb,hFam,hdu,hdl⟩ := by simpa only [hdet,ite_false] using ha
        have hkeys : (out.features.map (·.1)).Nodup := by simpa [Flat.repeats] using hrep
        have hoU : out.unread = false := by cases h : out.unread <;> simp [Flat.void,h] at hvoid ⊢
        have hxspan := hx.span j hj
        have hw := hx.wf j hj
        have hCmp (c : Int) (h : C.atLeast x.span.bound c = true) : c ≤ (n : Int) :=
          span_cmp hF hxspan.1 hxspan.2 h
        have hEx (v : Int) (h : x.span.exact = some v) : v = (n : Int) :=
          span_exact hxspan.1 h
        have hrot (hr : x.map.features.any (·.kind == "rotate") = true) {p q : Nat}
            (hp : p < nOut) (hq : 1 ≤ q) (h : R p q) : p ≠ 0 := by
          obtain ⟨f,hf,hr⟩ := List.any_eq_true.mp hr
          have he : x.map.rel = .identity := hw.2.2.2 f hf (beq_iff_eq.mp hr)
          have hh : Rel.Pos .identity ns n nOut R := by
            by_cases hfree : (x.span == .free) = true
            · have hh : Broadcast n nOut R := by simpa [he,hfree,beq_iff_eq] using hFam
              exact Or.inr hh
            · simpa [he,hfree,beq_iff_eq] using hFam
          exact rotation_positive_output hh hp hq h
        refine pullOneFlat_cover (C := C) (x := x) (R := R) (n := n) hE hw hkeys hvoid
          (Bool.eq_false_iff.mpr hdet) (fun p y q z h => ?_) hdl ?_ hCmp (floor_input_cmp hF hx hj)
          (fun hr p hp q hrpq hq => hrot hr (p := p) (q := q) hp hq hrpq)
        · have hh := hdu p y q z h
          exact ⟨⟨hh.1, hh.2.1⟩, hh.2.2⟩
        · intro y hy
          refine positions_ready_dispatch (Bool.eq_false_iff.mpr hdet) hoU (flat_section_positions hE hy) hb
            hFam hCmp hEx ?_ (fun i h => concat_ready_of_extents hF hx h (flat_section_positions hE hy))
          intro hf hr hm
          apply matchingSpans_sound (ev := ev) (R := R) (fun a b h => CExpr.beq_eq a b h) hF hx hj hf hr _ hm
          simpa only [hf, Bool.false_and, Bool.false_eq_true, ite_false] using hFam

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
  apply pullAt_sound_of_flat hE j h
  intro f E hf
  exact pullFlat_sound_input hF hx hf j h (hD j h)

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
  exact pullEventually_sound_of_rerun j h (pullAt_sound hF hx hDs hD hE j h)

theorem seedEventually_sound {least : Option CExpr} {sh : Shape} (hF : AtLeast (floorsOf (seedEventually least).2) sh.ρ)
    {dims : List String} {n : Nat} (hl : match least with | some l => (lower l).valueWith sh.ρ ≤ n | none => n = 1) :
    (Reads.ofFlat (seedEventually least).1).Covers dims n {e | e.1 < n ∧ ∀ d ∈ dims, 0 ≤ e.2 d ∧ e.2 d < 1} := by
  exact seedEventually_sound_of_seedAt hF hl

end TensorEngine.Core.Reads
