/- `Core/Copies.lean`'s counts. The output entries reading one entry of an operand agree with it along the output
   labels the operand fixes and range freely along the rest, so there are as many as the product of the rest's sizes
   (`copies_card`); the rest are the operand's copy dims (`copyDims`). A cut decided absent (`inputs_false`,
   `own_false`) has every copy dim of fixed size (`copy_labels_fixed`) and none read coherent: each operand entry's
   gradient sums a fixed count of copies, read as its rule reads them. -/
import Mathlib.Data.Fintype.BigOperators
import TensorEngine.Core.Copies

namespace TensorEngine.Core.Copies

/-- The output coordinates that read operand coordinate `v` along the labels `fixed` holds: the product of the other
    labels' sizes. -/
theorem copies_card (y : Term.Dims) (fixed : List Nat) (n : Fin y.length → ℕ) (v : (k : Fin y.length) → Fin (n k)) :
    Fintype.card {u : (k : Fin y.length) → Fin (n k) // ∀ k, y[k].2 ∈ fixed → u k = v k} =
      ∏ k ∈ Finset.univ.filter (fun k : Fin y.length => y[k].2 ∉ fixed), n k := by
  classical
  let e : {u : (k : Fin y.length) → Fin (n k) // ∀ k, y[k].2 ∈ fixed → u k = v k} ≃
      ((k : {k : Fin y.length // y[k].2 ∉ fixed}) → Fin (n k)) :=
    { toFun := fun u k => u.1 k
      invFun := fun w => ⟨fun k => if h : y[k].2 ∈ fixed then v k else w ⟨k, h⟩, fun k hk => by simp [hk]⟩
      left_inv := fun u => Subtype.ext (funext fun k => by
        by_cases h : y[k].2 ∈ fixed
        · simp [h, u.2 k h]
        · simp [h])
      right_inv := fun w => funext fun k => by simp [k.2] }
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

/-- Each label `copies_card` multiplies over, of copy dims `copyDims s y` the decision reads, has a dim of fixed size. -/
theorem copy_labels_fixed {s : List Nat} {y : Term.Dims} (h : ∀ d ∈ copyDims s y, fixed d = true)
    (k : Fin y.length) (hk : y[k].2 ∉ s) : fixed y[k].1 = true :=
  h _ (List.mem_map.mpr ⟨y[k], List.mem_filter.mpr ⟨List.getElem_mem _, by simpa using hk⟩, rfl⟩)

end TensorEngine.Core.Copies
