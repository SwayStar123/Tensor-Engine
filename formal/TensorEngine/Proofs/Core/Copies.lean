/- `Core/Copies.lean`'s counts. The output entries that copy one entry of an operand agree along every output label
   but those it is copied along and range freely along these, so there are as many as the product of their sizes
   (`copies_card`); they are its copy dims (`copyDims`). A cut decided absent (`inputs_false`, `own_false`) has no
   copy dim where the copies are read coherent, so each operand entry has one copy there (`single_copy`) and its
   gradient's coherent reading bounds nothing; elsewhere its rule reads them under its claim's premises. -/
import Mathlib.Data.Fintype.BigOperators
import TensorEngine.Core.Copies

namespace TensorEngine.Core.Copies

/-- The output coordinates (labels `ι`, sizes `n`) that agree with `v` off the labels an operand is copied along (`S`
    holds the others): the product of the copy labels' sizes. -/
theorem copies_card {ι : Type*} [Fintype ι] [DecidableEq ι] (S : ι → Prop) [DecidablePred S] (n : ι → ℕ)
    (v : (k : ι) → Fin (n k)) :
    Fintype.card {u : (k : ι) → Fin (n k) // ∀ k, S k → u k = v k} = ∏ k ∈ Finset.univ.filter (¬ S ·), n k := by
  let e : {u : (k : ι) → Fin (n k) // ∀ k, S k → u k = v k} ≃ ((k : {k : ι // ¬ S k}) → Fin (n k)) :=
    { toFun := fun u k => u.1 k
      invFun := fun w => ⟨fun k => if h : S k then v k else w ⟨k, h⟩, fun k hk => by simp [hk]⟩
      left_inv := fun u => Subtype.ext (funext fun k => by
        by_cases h : S k
        · simp [h, u.2 k h]
        · simp [h])
      right_inv := fun w => funext fun k => by simp [k.2] }
  rw [Fintype.card_congr e, Fintype.card_pi]
  simp only [Fintype.card_fin]
  exact (Finset.prod_subtype _ (fun k => by simp) _).symm

variable {f : Facts}

private theorem bounded_false {ds : List String} (h : bounded f ds = false) (hc : f.coherent = true) : ds = [] := by
  simpa [bounded, hc, List.isEmpty_iff] using h

/-- No input's gradient is cut: no grouped members, a term showing each input's copy dims, none where read coherent. -/
theorem inputs_false (h : inputs f = false) :
    f.grouped = false ∧ ∃ ins own, f.sums = some (ins, own) ∧ ∀ ds ∈ ins, f.coherent = true → ds = [] := by
  unfold inputs at h
  cases hs : f.sums with
  | none => simp [hs] at h
  | some s =>
    obtain ⟨ins, own⟩ := s
    rw [hs, Bool.or_eq_false_iff] at h
    exact ⟨h.1, ins, own, rfl, fun ds hds => bounded_false (Bool.eq_false_iff.mpr (List.any_eq_false.mp h.2 ds hds))⟩

/-- The parameter's own gradient is not cut: not shared by a stream's layers, a term showing its copy dims, none where
    read coherent. -/
theorem own_false (h : own f = false) (hp : f.param = true) :
    f.shared = false ∧ ∃ ins ds, f.sums = some (ins, ds) ∧ (f.coherent = true → ds = []) := by
  unfold own at h
  rw [hp, Bool.true_and, Bool.or_eq_false_iff] at h
  refine ⟨h.1, ?_⟩
  have h2 := h.2
  cases hs : f.sums with
  | none => simp [hs] at h2
  | some s =>
    obtain ⟨ins, ds⟩ := s
    rw [hs] at h2
    exact ⟨ins, ds, rfl, bounded_false h2⟩

/-- Copy dims `copyDims s y` none: each operand entry is copied to one output entry (`copies_card` over the labels
    `s` leaves out of `y`'s), so a coherent reading of its copies sums one term. -/
theorem single_copy {s : List Nat} {y : Term.Dims} (h : copyDims s y = []) (n : Fin y.length → ℕ)
    (v : (k : Fin y.length) → Fin (n k)) :
    Fintype.card {u : (k : Fin y.length) → Fin (n k) // ∀ k, (y.get k).2 ∉ s → u k = v k} = 1 := by
  have none : ∀ k : Fin y.length, (y.get k).2 ∉ s := fun k hk => by
    have : (y.get k).1 ∈ copyDims s y :=
      List.mem_map.mpr ⟨y.get k, List.mem_filter.mpr ⟨by simp, by simpa using hk⟩, rfl⟩
    simp [h] at this
  calc _ = ∏ k ∈ Finset.univ.filter (fun k : Fin y.length => ¬ (y.get k).2 ∉ s), n k := by
        convert copies_card (fun k : Fin y.length => (y.get k).2 ∉ s) n v
    _ = 1 := Finset.prod_eq_one fun k hk => (none k (by simpa using hk)).elim

end TensorEngine.Core.Copies
