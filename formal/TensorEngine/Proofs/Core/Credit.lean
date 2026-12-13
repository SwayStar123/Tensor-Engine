/- Soundness of the credit decision (`Core/Credit.lean`): in the strict check, a row `uncredited` passes reads only
   claims the credit table credits for its side, each of their own conditions met by a premise of the row. -/
import TensorEngine.Core.Credit

namespace TensorEngine.Core.Cert

open TensorEngine.Generated

/-- Every claim a row passing `uncredited` reads (a rule reading no claim carries aside) has a credit table entry,
    exact or of the row's side, whose own conditions are premises of the row. -/
theorem uncredited_sound {c : Cert} (h : c.whatIf = []) {w : Why} {read : Read} (hu : uncredited c w read = none)
    {name : String} (hn : name ∈ read.1) (hr : !readingsAt.any (·.1 == name)) :
    ∃ cr ∈ credits, cr.claim = name ∧ (cr.side = .exact ∨ cr.side = rowSide c w) ∧
      ∀ cond ∈ cr.conditions, ∃ p ∈ read.2.1, meets cond p := by
  have hf := List.findSome?_eq_none_iff.mp hu name hn
  have ha : c.accepts s!"credit {name}" = false := by simp [Cert.accepts, h]
  simp only [Bool.not_eq_true'] at hr
  simp only [hr, ha, Bool.or_false, Bool.false_eq_true, ite_false, Option.map_eq_none_iff] at hf
  unfold creditFault at hf
  split at hf
  · simp at hf
  · rename_i cr hcr
    by_cases hs : (cr.side != .exact && cr.side != rowSide c w) = true
    · simp [hs] at hf
    · simp only [hs, Bool.false_eq_true, ite_false, Option.map_eq_none_iff, List.find?_eq_none] at hf
      refine ⟨cr, List.mem_of_find?_eq_some hcr, by simpa using List.find?_some hcr, ?_, fun cond hc => ?_⟩
      · simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, not_and, Decidable.not_not] at hs
        exact if he : cr.side = .exact then .inl he else .inr (hs he)
      · simpa using hf cond hc

end TensorEngine.Core.Cert
