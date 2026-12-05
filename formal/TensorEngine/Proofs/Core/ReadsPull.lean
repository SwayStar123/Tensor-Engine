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
  simp [pullFlat, id_mapM_eq_map]

theorem pullAt_length (ev : Bool) (fl : Floors) (ins : List Input) (outSpan : Span) (yDims : List String)
    (out : Reads) : (pullAt ev fl ins outSpan yDims out).length = ins.length := by
  unfold pullAt pull
  split
  · simp [Id.run, bind, pure, pullFlat_length]
  · simp [Id.run, bind, pure]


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
  sorry

end TensorEngine.Core.Reads
