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
