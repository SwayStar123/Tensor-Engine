/- Arithmetic and structural lemmas about `Core/Copies.lean`; they do not prove that `copied` finds the copy labels
   (trusted, as its header says). `fibre_card`: the coordinates agreeing off a label set number the product of its
   sizes; `fibre_card_nil`: with no copy dims, one. `inputs_false_gate`, `own_false_gate`: what a 0 decision reads. -/
import Mathlib.Data.Fintype.BigOperators
import TensorEngine.Core.Copies

namespace TensorEngine.Core.Copies

/-- The coordinates (labels `ι`, sizes `n`) agreeing with `v` where `S` holds number the product of the other labels'
    sizes. -/
theorem fibre_card {ι : Type*} [Fintype ι] [DecidableEq ι] (S : ι → Prop) [DecidablePred S] (n : ι → ℕ)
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

/-- A 0 `csum`: no grouped members, a term's copy dims per input, none where read coherent. -/
theorem inputs_false_gate (h : inputs f = false) :
    f.grouped = false ∧ ∃ ins own, f.sums = some (ins, own) ∧ ∀ ds ∈ ins, f.coherent = true → ds = [] := by
  unfold inputs at h
  cases hs : f.sums with
  | none => simp [hs] at h
  | some s =>
    obtain ⟨ins, own⟩ := s
    rw [hs, Bool.or_eq_false_iff] at h
    exact ⟨h.1, ins, own, rfl, fun ds hds => bounded_false (Bool.eq_false_iff.mpr (List.any_eq_false.mp h.2 ds hds))⟩

/-- A 0 `osum` of a parameter use: not shared by a stream's layers, a term's copy dims, none where read coherent. -/
theorem own_false_gate (h : own f = false) (hp : f.param = true) :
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

/-- No copy dims `copyDims s y`: one coordinate of `y`'s labels agrees with `v` off `s` (`fibre_card`). -/
theorem fibre_card_nil {s : List Nat} {y : Term.Dims} (h : copyDims s y = []) (n : Fin y.length → ℕ)
    (v : (k : Fin y.length) → Fin (n k)) :
    Fintype.card {u : (k : Fin y.length) → Fin (n k) // ∀ k, (y.get k).2 ∉ s → u k = v k} = 1 := by
  have none : ∀ k : Fin y.length, (y.get k).2 ∉ s := fun k hk => by
    have : (y.get k).1 ∈ copyDims s y :=
      List.mem_map.mpr ⟨y.get k, List.mem_filter.mpr ⟨by simp, by simpa using hk⟩, rfl⟩
    simp [h] at this
  calc _ = ∏ k ∈ Finset.univ.filter (fun k : Fin y.length => ¬ (y.get k).2 ∉ s), n k := by
        convert fibre_card (fun k : Fin y.length => (y.get k).2 ∉ s) n v
    _ = 1 := Finset.prod_eq_one fun k hk => (none k (by simpa using hk)).elim

end TensorEngine.Core.Copies
