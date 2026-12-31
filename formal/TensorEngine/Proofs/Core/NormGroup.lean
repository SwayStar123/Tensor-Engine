/- `normRoom` (`Core/NormGroup.lean`) grants a norm statistic room for a tangential gradient only on a growing group,
   or on a fixed group with enough entries (`NormStatistic.entries_sound`), or with none decided and a fixed dim
   without a traced size (`NormStatistic.undeclared_sound`) on the stated, undecided `fixed norm group entries`, which
   it then names. -/
import TensorEngine.Core.NormGroup
import TensorEngine.Proofs.Core.Premises

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

theorem normRoom_sound {c : Cert} {g : GOp} {centred : Bool} {ps : List String}
    (h : normRoom c g centred = some ps) :
    (∃ e, g.group = some e ∧ Gradient.grows e = true ∧ ps = []) ∨
    (g.group = some [] ∧ 1 + (if centred then 1 else 0) < g.entries ∧ ps = []) ∨
    (g.group = some [] ∧ ps = [fixedGroupPremise] ∧ g.entries = 0 ∧ g.undeclared = true ∧
      c.statedFor g.out fixedGroupPremise = true ∧ (c.decided.lookup fixedGroupPremise).isNone = true) := by
  unfold normRoom at h
  dsimp only at h
  split_ifs at h with hg hfixed hplain hassumed
  · cases hgr : g.group with
    | none => simp [hgr] at hg
    | some e => exact .inl ⟨e, rfl, by simpa [hgr] using hg, (Option.some.inj h).symm⟩
  · have hgroup : g.group = some [] := by simpa using hfixed
    have hroom := Premises.room_sound hplain
    simp only [ne_eq, not_true_eq_false, false_and, true_and, false_or, Bool.false_eq_true] at hroom
    exact .inr (.inl ⟨hgroup, hroom, (Option.some.inj h).symm⟩)
  · have hgroup : g.group = some [] := by simpa using hfixed
    have hroom := Premises.room_sound hassumed
    simp only [ne_eq, not_true_eq_false, false_and, true_and, false_or] at hroom
    rcases hroom with hset | hentries
    · simp only [Bool.and_eq_true, beq_iff_eq] at hset
      exact .inr (.inr ⟨hgroup, (Option.some.inj h).symm, hset.1.1.1, hset.1.1.2, hset.1.2, hset.2⟩)
    · exact absurd (by unfold Premises.room; cases centred <;> simp at hentries ⊢ <;> omega) hplain

end TensorEngine.Core.Cert
