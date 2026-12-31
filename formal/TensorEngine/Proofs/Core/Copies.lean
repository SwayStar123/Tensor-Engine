/- `Core/Copies.lean`'s counts. The output entries reading one entry of an operand agree with it along the output
   labels the operand fixes and range freely along the rest, so there are as many as the product of the rest's sizes
   (`copies_card`); the rest are the operand's copy dims (`copyDims`). A cut decided absent (`inputs_false`,
   `own_false`) has every copy dim of fixed size (`copy_labels_fixed`) and none read coherent: each operand entry's
   gradient sums a fixed count of copies, read as its rule reads them. -/
import Mathlib.Data.Fintype.BigOperators
import TensorEngine.Core.Copies

namespace TensorEngine.Core.Copies

/-- The output coordinates (labels `ι`, sizes `n`) that read operand coordinate `v` along the labels `S` the operand
    fixes: the product of the other labels' sizes. -/
theorem copies_card {ι : Type*} [Fintype ι] [DecidableEq ι] (S : ι → Prop) [DecidablePred S] (n : ι → ℕ)
    (v : (k : ι) → Fin (n k)) :
    Fintype.card {u : (k : ι) → Fin (n k) // ∀ k, S k → u k = v k} = ∏ k ∈ Finset.univ.filter (¬ S ·), n k := by
  let e : {u : (k : ι) → Fin (n k) // ∀ k, S k → u k = v k} ≃ ((k : {k : ι // ¬ S k}) → Fin (n k)) :=
    { toFun := fun u k => u.1 k
      invFun := fun w => ⟨fun k => if h : S k then v k else w ⟨k, h⟩, fun k hk => dif_pos hk⟩
      left_inv := fun u => Subtype.ext (funext fun k => by
        by_cases h : S k
        · exact (dif_pos h).trans (u.2 k h).symm
        · exact dif_neg h)
      right_inv := fun w => funext fun k => dif_neg k.2 }
  rw [Fintype.card_congr e, Fintype.card_pi]
  simp only [Fintype.card_fin]
  exact (Finset.prod_subtype _ (fun k => by simp) _).symm

variable {f : Facts} {fixed : String → Bool}

private theorem bounded_false {ds : List String} (h : bounded f fixed ds = false) :
    (∀ d ∈ ds, fixed d = true) ∧ (f.coherent = true → ds = []) := by
  unfold bounded at h
  rw [Bool.or_eq_false_iff] at h
  refine ⟨fun d hd => by simpa using List.any_eq_false.mp h.1 d hd, fun hc => ?_⟩
  have h2 := h.2
  rw [hc] at h2
  simpa [List.isEmpty_iff] using h2

/-- No input's gradient is cut: no grouped members, a term showing each input's copy dims, all of fixed size and none
    read coherent. -/
theorem inputs_false (h : inputs f fixed = false) :
    f.grouped = false ∧ ∃ ins own, f.sums = some (ins, own) ∧
      ∀ ds ∈ ins, (∀ d ∈ ds, fixed d = true) ∧ (f.coherent = true → ds = []) := by
  unfold inputs at h
  cases hs : f.sums with
  | none => simp [hs] at h
  | some s =>
    obtain ⟨ins, own⟩ := s
    rw [hs, Bool.or_eq_false_iff] at h
    exact ⟨h.1, ins, own, rfl, fun ds hds => bounded_false (Bool.eq_false_iff.mpr (List.any_eq_false.mp h.2 ds hds))⟩

/-- The parameter's own gradient is not cut: not shared by a stream's layers, a term showing its copy dims, all of
    fixed size and none read coherent. -/
theorem own_false (h : own f fixed = false) (hp : f.param = true) :
    f.shared = false ∧ ∃ ins ds, f.sums = some (ins, ds) ∧ (∀ d ∈ ds, fixed d = true) ∧
      (f.coherent = true → ds = []) := by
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

/-- Each label `copies_card` multiplies over (an output dim of `y` whose label `s` leaves out), of copy dims
    `copyDims s y` the decision reads, has a dim of fixed size. -/
theorem copy_labels_fixed {s : List Nat} {y : Term.Dims} (h : ∀ d ∈ copyDims s y, fixed d = true)
    (k : Fin y.length) (hk : (y.get k).2 ∉ s) : fixed (y.get k).1 = true :=
  h _ (List.mem_map.mpr ⟨y.get k, List.mem_filter.mpr ⟨by simp, by simpa using hk⟩, rfl⟩)

end TensorEngine.Core.Copies
